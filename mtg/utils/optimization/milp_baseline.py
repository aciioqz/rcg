"""Continuous/integer MILP repair baselines (Global-MILP & Closure-MILP) via HiGHS (scipy.optimize.milp).

Formulates the linear l0 + l1 repair problem over continuous/integer cell domains:
    min sum_x w_x * (alpha * z_x + beta * d_x / scale_x)
    s.t. d_x >= x - v0_x, d_x >= v0_x - x, d_x <= M_x * z_x, z_x in {0, 1},
         exact binary indicator encoding for discrete enum domains,
         integer grid encoding for step domains (x = lo + step * k),
         plus all linear domain/order/equality/group-SUM/COUNT constraints.

Explicitly rejects nonlinear multiplication constraints, nonlinear density penalties
(gamma > 0), and non-numeric/categorical violated constraints; and runs independent
post-solve verification over the original rules and configured domains before
reporting feasible=True.
"""
from __future__ import annotations

import copy
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from ..core import PipelineError, require
from ..dependency import col_ref, expression_columns
from ..exact_values import NUMERIC_SCALE, original_value, runtime_value
from ..repair_config import normalize_domain_spec
from ..validation import Validator, evaluate_runtime_predicate
from .candidates import atoms, strict_delta
from .objective import _column_cost, _distance, _parameters
from .stages import cells_sorted, current_value


@dataclass(frozen=True)
class MilpBaselineResult:
    mode: str
    status: str
    feasible: bool
    repaired_db: object
    edits: tuple
    objective_value: Fraction
    edit_count: int
    variable_count: int
    constraint_count: int
    solve_seconds: float
    unsupported_constraints: tuple


def _has_mul(node):
    if not isinstance(node, Mapping):
        return False
    if node.get("op") == "mul":
        return True
    return any(_has_mul(node.get(k)) for k in ("left", "right"))


def _domain_spec_for_cell(context, cell, bounds_log=None):
    """Intersect declared grids, enumerations and bounds in exact runtime units."""
    table, _, col = cell
    meta = context.metadata["tables"][table]["columns"][col]
    dtype = meta["sdtype"]
    name = f"{table}.{col}"
    configured = context.config["repair"]["domains"].get(name)
    lo, hi = None, None
    enum_set = None
    step_rt = None
    step_origin = None
    for raw in (meta.get("domain"), configured):
        if raw is None:
            continue
        spec = normalize_domain_spec(raw, dtype, name)
        if "values" in spec:
            vals = set(spec["values"])
            enum_set = vals if enum_set is None else (enum_set & vals)
            if vals:
                lo = min(vals) if lo is None else max(lo, min(vals))
                hi = max(vals) if hi is None else min(hi, max(vals))
        else:
            lo = spec["lower"] if lo is None else max(lo, spec["lower"])
            hi = spec["upper"] if hi is None else min(hi, spec["upper"])
            if step_rt is None:
                step_rt, step_origin = spec["step"], spec["lower"]
            else:
                # Solve both step congruences once, then model a single bounded grid.
                other = spec["step"]
                common = math.gcd(step_rt, other)
                delta = spec["lower"] - step_origin
                if delta % common:
                    return None, None, (), None, None
                modulus = other // common
                offset = (delta // common * pow(step_rt // common, -1, modulus)) % modulus
                step_origin += offset * step_rt
                step_rt *= modulus
    for rule in context.accepted_constraints:
        if rule["type"] != "domain_bound" or rule["anchor_column"] != name:
            continue
        for atom in atoms(rule["expression"]):
            op = atom["op"]
            if op == "in":
                vals = {runtime_value(v, dtype) for v in atom["values"]}
                enum_set = vals if enum_set is None else (enum_set & vals)
                if vals:
                    lo = min(vals) if lo is None else max(lo, min(vals))
                    hi = max(vals) if hi is None else min(hi, max(vals))
            elif "lit" in atom["left"]:
                v = runtime_value(atom["left"]["lit"], dtype)
                if op in {"le", "lt"}:
                    v += strict_delta(dtype) if op == "lt" else 0
                    lo = v if lo is None else max(lo, v)
                elif op in {"ge", "gt"}:
                    v -= strict_delta(dtype) if op == "gt" else 0
                    hi = v if hi is None else min(hi, v)
                elif op == "eq":
                    lo = v if lo is None else max(lo, v)
                    hi = v if hi is None else min(hi, v)
    if enum_set is not None:
        filtered = sorted(v for v in enum_set
                          if (lo is None or v >= lo) and (hi is None or v <= hi)
                          and (step_rt is None or (v - step_origin) % step_rt == 0))
        if not filtered:
            return None, None, (), None, None
        return filtered[0], filtered[-1], tuple(filtered), None, None
    v0 = context.cell_registry[cell].runtime_value
    v0_int = v0 if isinstance(v0, int) else 0
    anchor_mag = max(abs(v0_int), abs(lo) if lo is not None else 0, abs(hi) if hi is not None else 0, 1000 * NUMERIC_SCALE)
    margin = 100 * anchor_mag
    synthetic_lower, synthetic_upper = lo is None, hi is None
    if synthetic_lower:
        lo = min(v0_int, hi if hi is not None else v0_int) - margin
    if synthetic_upper:
        hi = max(v0_int, lo if lo is not None else v0_int) + margin
    if bounds_log is not None and (synthetic_lower or synthetic_upper):
        record = bounds_log.setdefault(name, dict(cells=0, lower_synthetic=synthetic_lower,
                                                  upper_synthetic=synthetic_upper, min_lower=lo, max_upper=hi))
        record["cells"] += 1
        record["min_lower"] = min(record["min_lower"], lo)
        record["max_upper"] = max(record["max_upper"], hi)
    if lo > hi:
        return None, None, (), None, None
    return int(lo), int(hi), None, step_rt, step_origin


def _verify_repaired_db(context, repaired_db, target_cells):
    """Independently verify all accepted business constraints and configured domains on repaired_db."""
    # 1. Verify configured/metadata domains on all target cells.
    for cell in target_cells:
        table, pk, col = cell
        meta = context.metadata["tables"][table]["columns"][col]
        dtype = meta["sdtype"]
        name = f"{table}.{col}"
        raw_val = repaired_db[table][context.pk_index[table][pk]][col]
        rt_val = runtime_value(raw_val, dtype)
        configured = context.config["repair"]["domains"].get(name)
        for raw_spec in (meta.get("domain"), configured):
            if raw_spec is None:
                continue
            spec = normalize_domain_spec(raw_spec, dtype, name)
            if "values" in spec:
                if rt_val not in spec["values"]:
                    return False
            else:
                if rt_val is None or rt_val < spec["lower"] or rt_val > spec["upper"]:
                    return False
                if spec.get("step") is not None:
                    if (rt_val - spec["lower"]) % spec["step"] != 0:
                        return False
    # 2. Verify all accepted business constraints via independent Validator.
    validator = Validator(repaired_db, context.metadata, context.config["validation"])
    try:
        for rule in context.accepted_constraints:
            res = validator.validate_constraint(rule)
            if res.get("status") != "ok":
                return False
            viol = res.get("violated_instances")
            if viol is None:
                viol = len(res.get("violated_row_ids") or ())
            if viol > 0:
                return False
    finally:
        validator.close()
    return True


def solve_continuous_milp(context, detection, *, components=None, scope="closure",
                          timeout_seconds=60.0, on_model=None) -> MilpBaselineResult:
    """Solve linear l0 + l1 repair over continuous/integer domains using HiGHS MILP.

    An O3 fixed conflict terminates either scope before O4 or solver setup.

    Args:
        scope: "closure" (Closure-MILP on O4 closure cells) or "global" (Global-MILP on all mutable cells).
        on_model: Optional recorder called before HiGHS, including for jobs interrupted in search.
    """
    started = time.monotonic()
    if scope not in {"closure", "global"}:
        raise PipelineError("blocked_input", "milp_baseline_scope", f"Unknown scope: {scope}")

    def fixed_conflict():
        return MilpBaselineResult(
            mode=f"{scope}_milp", status="fixed_conflict", feasible=False, repaired_db=None,
            edits=(), objective_value=Fraction(0), edit_count=0, variable_count=0,
            constraint_count=0, solve_seconds=time.monotonic() - started, unsupported_constraints=(),
        )

    if detection.fixed_boundary_conflicts:
        return fixed_conflict()

    try:
        import numpy as np
        from scipy import sparse
        from scipy.optimize import Bounds, LinearConstraint, milp
    except ImportError as exc:
        raise PipelineError("blocked_input", "milp_baseline_dependency",
                            "scipy and numpy are required for the MILP baseline") from exc

    params = _parameters(context.config["repair"])
    require(params["gamma"] == 0, "milp_nonlinear_objective",
            "Continuous linear MILP baseline cannot directly encode nonlinear density penalty (gamma > 0)",
            "unsupported")

    rules = {r["id"]: r for r in context.accepted_constraints}
    if scope == "closure":
        require(components is not None, "milp_baseline_input", "Closure-MILP requires O4 components")
        target_cells = list(cells_sorted(components.closure_cells))
        instances = [detection.instances.get(iid) for iid in components.instance_ids]
    else:
        target_cells = list(cells_sorted(context.mutable_cells))
        instances = list(detection.instances.iter_all())

    unsupported_nonlinear = []
    unsupported_nonnumeric = []
    for inst in instances:
        rule = rules[inst.constraint_id]
        if _has_mul(rule["expression"]):
            unsupported_nonlinear.append(rule["id"])
        # Any violated or active instance referencing non-numeric/non-datetime cells cannot be linearly encoded.
        for cell in inst.business_cells:
            dtype = context.cell_registry[cell].dtype
            if dtype not in {"integer", "numerical", "datetime"}:
                unsupported_nonnumeric.append(rule["id"])
                break
    if unsupported_nonlinear:
        return MilpBaselineResult(
            mode=f"{scope}_milp", status="unsupported_nonlinear", feasible=False,
            repaired_db=None, edits=(), objective_value=Fraction(0), edit_count=0,
            variable_count=0, constraint_count=0, solve_seconds=time.monotonic() - started,
            unsupported_constraints=tuple(sorted(set(unsupported_nonlinear))),
        )
    if unsupported_nonnumeric:
        return MilpBaselineResult(
            mode=f"{scope}_milp", status="unsupported_nonnumeric", feasible=False,
            repaired_db=None, edits=(), objective_value=Fraction(0), edit_count=0,
            variable_count=0, constraint_count=0, solve_seconds=time.monotonic() - started,
            unsupported_constraints=tuple(sorted(set(unsupported_nonnumeric))),
        )

    cell_idx = {}
    x_vars, d_vars, z_vars = {}, {}, {}
    enum_vars = {}   # cell -> [(val_rt, var_idx), ...]
    step_vars = {}   # cell -> (origin_rt, step_rt, k_var_idx)
    lb, ub, c_vec, integrality = [], [], [], []
    cell_scale = {}
    bounds_log = {}

    for cell in target_cells:
        dtype = context.cell_registry[cell].dtype
        if dtype not in {"integer", "numerical", "datetime"}:
            continue
        v0 = context.cell_registry[cell].runtime_value
        if v0 is None:
            continue
        lo_rt, hi_rt, enum_vals, step_rt, step_origin = _domain_spec_for_cell(context, cell, bounds_log)
        if lo_rt is None:
            return MilpBaselineResult(
                mode=f"{scope}_milp", status="infeasible", feasible=False,
                repaired_db=None, edits=(), objective_value=Fraction(0), edit_count=0,
                variable_count=0, constraint_count=0, solve_seconds=time.monotonic() - started,
                unsupported_constraints=(),
            )
        scale_unit = float(NUMERIC_SCALE) if dtype in {"integer", "numerical"} else 1e6
        cell_scale[cell] = scale_unit
        lo_s, hi_s, v0_s = float(lo_rt) / scale_unit, float(hi_rt) / scale_unit, float(v0) / scale_unit
        weight, r_scale = _column_cost(params, cell, dtype)
        alpha_f = float(weight * params["alpha"])
        beta_f = float(weight * params["beta"] * Fraction(int(scale_unit)) / r_scale)

        ix = len(lb)
        x_vars[cell] = ix
        lb.append(lo_s)
        ub.append(hi_s)
        c_vec.append(0.0)
        integrality.append(1 if dtype == "integer" and enum_vals is None and step_rt is None else 0)

        id_ = len(lb)
        d_vars[cell] = id_
        max_dev = max(abs(hi_s - v0_s), abs(v0_s - lo_s), 1.0)
        lb.append(0.0)
        ub.append(max_dev)
        c_vec.append(beta_f)
        integrality.append(0)

        iz = len(lb)
        z_vars[cell] = iz
        lb.append(0.0)
        ub.append(1.0)
        c_vec.append(alpha_f)
        integrality.append(1)

        if enum_vals is not None:
            b_list = []
            for val_rt in enum_vals:
                ib = len(lb)
                lb.append(0.0)
                ub.append(1.0)
                c_vec.append(0.0)
                integrality.append(1)
                b_list.append((val_rt, ib))
            enum_vars[cell] = b_list
        elif step_rt is not None and step_rt > 0:
            origin = step_origin if step_origin is not None else lo_rt
            k_min = -((origin - lo_rt) // step_rt)
            k_max = (hi_rt - origin) // step_rt
            if k_min > k_max:
                return MilpBaselineResult(
                    mode=f"{scope}_milp", status="infeasible", feasible=False,
                    repaired_db=None, edits=(), objective_value=Fraction(0), edit_count=0,
                    variable_count=0, constraint_count=0, solve_seconds=time.monotonic() - started,
                    unsupported_constraints=(),
                )
            ik = len(lb)
            lb.append(float(k_min))
            ub.append(float(k_max))
            c_vec.append(0.0)
            integrality.append(1)
            step_vars[cell] = (origin, step_rt, ik)

        cell_idx[cell] = (v0_s, max_dev)

    rows_i, rows_j, rows_v, c_lb, c_ub = [], [], [], [], []

    def add_row(cols, vals, lo_r, hi_r):
        r = len(c_lb)
        for col_i, val in zip(cols, vals):
            if val != 0.0:
                rows_i.append(r)
                rows_j.append(col_i)
                rows_v.append(float(val))
        c_lb.append(float(lo_r))
        c_ub.append(float(hi_r))

    # Linearize |x - v0| <= d, d <= M * z, plus exact enum/step domain encodings.
    for cell, (v0_s, max_dev) in cell_idx.items():
        ix, id_, iz = x_vars[cell], d_vars[cell], z_vars[cell]
        add_row([ix, id_], [1.0, -1.0], -float("inf"), v0_s)
        add_row([ix, id_], [-1.0, -1.0], -float("inf"), -v0_s)
        add_row([id_, iz], [1.0, -max_dev], -float("inf"), 0.0)
        if cell in enum_vars:
            b_list = enum_vars[cell]
            add_row([ib for _, ib in b_list], [1.0] * len(b_list), 1.0, 1.0)
            s = cell_scale[cell]
            add_row([ix] + [ib for _, ib in b_list],
                    [1.0] + [-(float(val_rt) / s) for val_rt, _ in b_list], 0.0, 0.0)
        elif cell in step_vars:
            origin, step_rt, ik = step_vars[cell]
            s = cell_scale[cell]
            add_row([ix, ik], [1.0, -(float(step_rt) / s)], float(origin) / s, float(origin) / s)

    # Encode all linear business constraint instances.
    inf = float("inf")
    for inst in instances:
        rule = rules[inst.constraint_id]
        # If none of its business cells changes, a violated binding stays violated.
        # This valid inequality tightens the otherwise weak big-M relaxation.
        if not inst.satisfied:
            indicators = sorted(z_vars[cell] for cell in inst.business_cells if cell in z_vars)
            if indicators:
                add_row(indicators, [1.0] * len(indicators), 1.0, inf)
        # O3 evaluated full groups and domain bounds in exact runtime units.
        if (rule.get("group") or rule["type"] == "domain_bound") and x_vars.keys().isdisjoint(inst.business_cells):
            if not inst.satisfied:
                return fixed_conflict()
            continue
        if rule["type"] == "domain_bound":
            continue
        roles = {b.alias: b for b in inst.bindings}

        def cell_term(ref, rmap):
            alias, col = ref.split(".")
            b = rmap[alias]
            cell = (b.table, b.primary_key, col)
            if cell in x_vars:
                return x_vars[cell], cell_scale[cell], None
            dtype = context.cell_registry[cell].dtype
            val = runtime_value(current_value(context, cell), dtype)
            s = float(NUMERIC_SCALE) if dtype in {"integer", "numerical"} else 1e6
            return None, s, None if val is None else float(val) / s

        group = rule.get("group")
        expr = rule["expression"]
        if group:
            op = group.get("op", "ge")
            if group.get("kind") == "cross_sibling":
                l_alias, r_alias = group["left_alias"], group["right_alias"]
                l_ref = col_ref(expr["left"]["arg"])
                r_ref = col_ref(expr["right"]["arg"])
                terms = ([(cell_term(l_ref, {**roles, m.alias: m}), 1.0) for m in inst.members if m.alias == l_alias]
                         + [(cell_term(r_ref, {**roles, m.alias: m}), -1.0) for m in inst.members if m.alias == r_alias])
            elif group.get("agg", "sum") == "count":
                p_ref = col_ref(expr["left"])
                var_i, _, const_v = cell_term(p_ref, roles)
                cnt = float(len(inst.members))
                if var_i is not None:
                    if op == "eq":
                        add_row([var_i], [1.0], cnt, cnt)
                    elif op in {"ge", "gt"}:
                        add_row([var_i], [1.0], cnt + (1.0 if op == "gt" else 0.0), inf)
                    else:
                        add_row([var_i], [1.0], -inf, cnt - (1.0 if op == "lt" else 0.0))
                continue
            else:
                p_ref = col_ref(expr["left"])
                m_ref = col_ref(expr["right"]["arg"])
                terms = [(cell_term(p_ref, roles), 1.0)] + [
                    (cell_term(m_ref, {**roles, m.alias: m}), -1.0) for m in inst.members
                ]
            cols, vals, rhs = [], [], 0.0
            for (var_i, _, const_v), sign in terms:
                if var_i is not None:
                    cols.append(var_i)
                    vals.append(sign)
                elif const_v is not None:
                    rhs -= sign * const_v
            eps = 1e-6
            if op == "ge":
                add_row(cols, vals, rhs, inf)
            elif op == "gt":
                add_row(cols, vals, rhs + eps, inf)
            elif op == "le":
                add_row(cols, vals, -inf, rhs)
            elif op == "lt":
                add_row(cols, vals, -inf, rhs - eps)
            else:
                add_row(cols, vals, rhs, rhs)
            continue

        op = expr["op"]
        if op not in {"eq", "le", "lt", "ge", "gt"}:
            continue

        def flatten_linear(node, sign):
            ref = col_ref(node)
            if ref is not None:
                return [(cell_term(ref, roles), sign)]
            if isinstance(node, Mapping) and set(node) == {"lit"}:
                return [((None, 1.0, float(node["lit"])), sign)]
            if isinstance(node, Mapping) and node.get("op") == "add":
                return flatten_linear(node["left"], sign) + flatten_linear(node["right"], sign)
            if isinstance(node, Mapping) and node.get("op") == "sub":
                return flatten_linear(node["left"], sign) + flatten_linear(node["right"], -sign)
            return []

        terms = flatten_linear(expr["left"], 1.0) + flatten_linear(expr["right"], -1.0)
        cols, vals, rhs = [], [], 0.0
        for (var_i, _, const_v), sign in terms:
            if var_i is not None:
                cols.append(var_i)
                vals.append(sign)
            elif const_v is not None:
                rhs -= sign * const_v
        if not cols:
            # Re-evaluate the original expression. A rounded float RHS can change
            # equality and strict comparisons at the smallest representable unit.
            values, dtypes = {}, {}
            for ref in expression_columns(expr):
                alias, col = ref.split(".")
                binding = roles[alias]
                cell = (binding.table, binding.primary_key, col)
                dtypes[ref] = context.cell_registry[cell].dtype
                values[ref] = runtime_value(current_value(context, cell), dtypes[ref])
            if not evaluate_runtime_predicate(expr, values, dtypes):
                return fixed_conflict()
            continue
        eps = 1e-6
        if op == "ge":
            add_row(cols, vals, rhs, inf)
        elif op == "gt":
            add_row(cols, vals, rhs + eps, inf)
        elif op == "le":
            add_row(cols, vals, -inf, rhs)
        elif op == "lt":
            add_row(cols, vals, -inf, rhs - eps)
        else:
            add_row(cols, vals, rhs, rhs)

    n_vars, n_cons = len(lb), len(c_lb)
    if on_model is not None:
        on_model(dict(variable_count=n_vars, constraint_count=n_cons, model_cells=len(x_vars),
                      synthetic_bounds_runtime=bounds_log, build_seconds=time.monotonic() - started))
    if n_vars == 0:
        repaired_unchanged = copy.deepcopy(context.candidate_db)
        verified = _verify_repaired_db(context, repaired_unchanged, context.mutable_cells)
        return MilpBaselineResult(
            mode=f"{scope}_milp", status="sat" if verified else "infeasible",
            feasible=verified, repaired_db=repaired_unchanged if verified else None, edits=(),
            objective_value=Fraction(0), edit_count=0,
            variable_count=0, constraint_count=0, solve_seconds=time.monotonic() - started,
            unsupported_constraints=(),
        )

    A = sparse.csc_matrix((rows_v, (rows_i, rows_j)), shape=(n_cons, n_vars), dtype=float)
    res = milp(
        c=np.array(c_vec, dtype=float),
        integrality=np.array(integrality, dtype=int),
        bounds=Bounds(np.array(lb, dtype=float), np.array(ub, dtype=float)),
        constraints=LinearConstraint(A, np.array(c_lb, dtype=float), np.array(c_ub, dtype=float)),
        options={"time_limit": max(0.001, timeout_seconds - (time.monotonic() - started)), "mip_rel_gap": 1e-9},
    )
    elapsed = time.monotonic() - started
    if res.x is None or res.status == 2:
        return MilpBaselineResult(
            mode=f"{scope}_milp", status={1: "timeout", 2: "infeasible"}.get(res.status, "solver_error"),
            feasible=False, repaired_db=None, edits=(), objective_value=Fraction(0),
            edit_count=0, variable_count=n_vars, constraint_count=n_cons,
            solve_seconds=elapsed, unsupported_constraints=(),
        )

    repaired = copy.deepcopy(context.candidate_db)
    edits = []
    exact_cost = Fraction(0)
    for cell, ix in x_vars.items():
        dtype = context.cell_registry[cell].dtype
        v0 = context.cell_registry[cell].runtime_value
        if cell in enum_vars:
            b_list = enum_vars[cell]
            new_rt = max(b_list, key=lambda pair: float(res.x[pair[1]]))[0]
        elif cell in step_vars:
            origin, step_rt, ik = step_vars[cell]
            new_rt = int(origin + step_rt * int(round(res.x[ik])))
        elif dtype == "integer":
            new_rt = int(round(res.x[ix])) * NUMERIC_SCALE
        else:
            new_rt = int(round(res.x[ix] * cell_scale[cell]))
        if new_rt != v0:
            raw_new = original_value(new_rt, dtype)
            table, pk, col = cell
            repaired[table][context.pk_index[table][pk]][col] = raw_new
            edits.append({"table": table, "id": list(pk), "column": col,
                          "old_value": context.cell_registry[cell].original_value, "new_value": raw_new})
        weight, r_scale = _column_cost(params, cell, dtype)
        exact_cost += weight * (params["alpha"] * int(new_rt != v0)
                                + params["beta"] * _distance(new_rt, v0, dtype, r_scale))

    verified = _verify_repaired_db(context, repaired, context.mutable_cells)
    if not verified:
        return MilpBaselineResult(
            mode=f"{scope}_milp", status="verification_failed", feasible=False,
            repaired_db=None, edits=tuple(edits), objective_value=exact_cost,
            edit_count=len(edits), variable_count=n_vars, constraint_count=n_cons,
            solve_seconds=elapsed, unsupported_constraints=(),
        )
    return MilpBaselineResult(
        mode=f"{scope}_milp", status="sat" if res.status == 0 else "feasible",
        feasible=True, repaired_db=repaired, edits=tuple(edits),
        objective_value=exact_cost, edit_count=len(edits),
        variable_count=n_vars, constraint_count=n_cons,
        solve_seconds=elapsed, unsupported_constraints=(),
    )
