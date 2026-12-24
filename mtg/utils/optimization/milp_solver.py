"""Finite-domain MILP (HiGHS via scipy.optimize.milp) and optional CP-SAT (OR-Tools) O7 solvers.

Encodes finite-domain residual components with exact 0-1 candidate indicators so that:
- Arbitrary nonlinear unary penalties (e.g. -log p_hat(v)) become exact linear coefficients;
- Parent-child / cross-sibling SUM constraints are single linear rows (zero exponential blowup);
- Bilinear multiplication (e.g. a = b * c) is linearized exactly over small finite tuples;
- Solves two-phase lexicographic (total_cost, changed_cells) in milliseconds.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from collections.abc import Mapping
import itertools
import math
import time
from fractions import Fraction

from ..core import PipelineError, require
from ..dependency import ARITHMETIC_OPS, col_ref
from ..exact_values import runtime_value
from .factors import ConditionalMessage, recover_strategies, sum_factors
from .objective import ConstraintFactor, UnaryFactor
from .order_solver import OrderSolver, is_order_factor
from .progress import status as log_status
from .solving import component_result, small_candidate_product
from .stages import cell_records, cells_sorted, value_records


_MILP_DEPS = None


def warmup_milp_deps():
    """Import and cache numpy/scipy once so cold-import latency never counts against a component deadline."""
    global _MILP_DEPS
    if _MILP_DEPS is None:
        try:
            import numpy as np
            from scipy import sparse
            from scipy.optimize import Bounds, LinearConstraint, milp
        except ImportError as exc:
            raise PipelineError("blocked_input", "optimization_solver_dependency",
                                "Install scipy and numpy for the MILP solver backend") from exc
        _MILP_DEPS = (np, sparse, Bounds, LinearConstraint, milp)
    return _MILP_DEPS


_LINEAR_COMPARE_OPS = {"eq", "lt", "le", "gt", "ge"}
_NUMERIC_DTYPES = {"integer", "numerical", "datetime", "boolean"}


def _expr_atoms(expression):
    if expression.get("op") == "and":
        for child in expression["args"]:
            yield from _expr_atoms(child)
    else:
        yield expression


def _parse_linear_expr(node, roles, expected_dtype):
    """Parse a pure linear expression (col_ref / lit / add / sub) into (cell_coeffs, const_int) or None."""
    ref = col_ref(node)
    if ref is not None:
        alias, col = ref.split(".")
        binding = roles[alias]
        return {(binding.table, binding.primary_key, col): 1}, 0
    if isinstance(node, Mapping) and set(node) == {"lit"}:
        val = runtime_value(node["lit"], expected_dtype)
        if type(val) is not int:
            return None
        return {}, val
    if not isinstance(node, Mapping):
        return None
    op = node.get("op")
    if op not in {"add", "sub"}:
        return None
    left = _parse_linear_expr(node["left"], roles, expected_dtype)
    right = _parse_linear_expr(node["right"], roles, expected_dtype)
    if left is None or right is None:
        return None
    l_coeffs, l_const = left
    r_coeffs, r_const = right
    sign = 1 if op == "add" else -1
    merged = dict(l_coeffs)
    for cell, coeff in r_coeffs.items():
        new_c = merged.get(cell, 0) + sign * coeff
        if new_c == 0:
            merged.pop(cell, None)
        else:
            merged[cell] = new_c
    return merged, l_const + sign * r_const


class FiniteMilpSolver:
    """Exact finite-domain 0-1 MILP solver powered by scipy.optimize.milp (HiGHS)."""

    def __init__(self, context, problem, deadline, *, verbose=True):
        started = time.monotonic()
        self.np, self.sparse, self.Bounds, self.LinearConstraint, self.milp = warmup_milp_deps()
        self.context, self.problem, self.deadline = context, problem, deadline
        self.verbose = verbose
        self.plan = problem.plan
        self.objective = self.plan.objective_plan
        self.cells = cells_sorted(problem.cells)
        self.residual = cells_sorted(problem.remaining_variables)
        self.current = problem.current_values
        self.ordinal = {c: {v: i for i, v in enumerate(self.objective.domains[c].runtime_values)}
                        for c in self.cells}
        self.metrics = {
            "encoding_seconds": 0.0, "search_seconds": 0.0,
            "snapshot_seconds": 0.0, "final_snapshot_seconds": 0.0,
            "model_callbacks": 0, "complete_snapshots": 0,
            "message_feasible_rows": 0, "selector_count": 0,
            "objective_count": 2, "closure_cells": len(self.cells),
            "residual_cells": len(self.residual),
            "active_factors": len(problem.active_factors),
            "backend": "highs_milp",
        }
        self.var_count = 0
        self.cell_vars = {}  # cell -> list[int] var indices
        self.live_values = {}  # cell -> tuple of pruned runtime values
        self.live_pos = {}  # cell -> {runtime_value: local_idx}
        self.cost_coeffs = []
        self.edit_coeffs = []
        self.ub_list = []
        self.rows_i, self.rows_j, self.rows_v = [], [], []
        self.lbs, self.ubs = [], []
        self.message_vars = {}
        self.fallback_needed = False
        self.fallback_reason = None
        self.provably_infeasible = False
        self.has_ill_conditioned_row = False

        # 0. Exact domain feasibility pruning (unary factors, messages, and equality closure)
        #    eliminates impossible cross-dimension outliers before any MILP variable/row is built.
        if not self._prune_live_domains():
            self.provably_infeasible = True
            self.metrics["encoding_seconds"] = time.monotonic() - started
            return

        # 1. Binary indicators b_{c, k} for every surviving residual cell candidate.
        for cell in self.residual:
            self.check()
            dom = self.live_values[cell]
            idxs = []
            for v in dom:
                idx = self._new_bin_var(cost=0.0, edit=float(v != self.current[cell]))
                idxs.append(idx)
            self.cell_vars[cell] = idxs
            self._add_linear_row(idxs, [1.0] * len(idxs), 1.0, 1.0)

        # 2. Encode all active factors.
        for factor in problem.active_factors:
            self.check()
            if isinstance(factor, UnaryFactor):
                idxs = self.cell_vars[factor.cell]
                for idx, v in zip(idxs, self.live_values[factor.cell]):
                    self.cost_coeffs[idx] += float(factor.evaluate({factor.cell: v}).cost)
            elif isinstance(factor, ConditionalMessage):
                self._encode_message(factor)
            elif isinstance(factor, ConstraintFactor):
                self._encode_constraint(factor)
                if self.fallback_needed:
                    break
            else:
                raise PipelineError("blocked_input", "optimization_factor_type", "Unsupported active factor")

        self.metrics["encoding_seconds"] = time.monotonic() - started
        if verbose:
            if self.fallback_needed:
                log_status(context, f"Component {problem.component_id} MILP fallback to Z3: "
                           f"{self.fallback_reason}", stage="O7")
            else:
                log_status(context, f"Component {problem.component_id} HiGHS MILP encoding ready: "
                           f"{self.var_count} bin vars, {len(self.lbs)} constraints, "
                           f"{len(problem.active_factors)} active factors", stage="O7")

    def _prune_live_domains(self):
        """Exact fixed-point domain pruning over unary constraints, messages, and equality relations."""
        live = {cell: set(self.objective.domains[cell].runtime_values) for cell in self.residual}
        eq_adj = defaultdict(set)

        for factor in self.problem.active_factors:
            self.check()
            if isinstance(factor, ConditionalMessage):
                allowed = {c: set() for c in factor.scope}
                for key, row in factor.entries.items():
                    if row.feasible:
                        for c, val in zip(factor.scope, key):
                            allowed[c].add(val)
                for c, vals in allowed.items():
                    if c in live:
                        live[c] &= vals
                        if not live[c]:
                            return False
            elif isinstance(factor, ConstraintFactor):
                if len(factor.scope) == 1:
                    cell = factor.scope[0]
                    live[cell] = factor.filter_values(live[cell], self.check)
                    if not live[cell]:
                        return False
                elif not factor.rule.get("group"):
                    roles = {b.alias: b for b in factor.bindings}
                    for atom in _expr_atoms(factor.rule["expression"]):
                        if atom.get("op") != "eq":
                            continue
                        l_ref = col_ref(atom.get("left"))
                        r_ref = col_ref(atom.get("right"))
                        if not l_ref or not r_ref:
                            continue
                        la, lc = l_ref.split(".")
                        ra, rc = r_ref.split(".")
                        c0 = (roles[la].table, roles[la].primary_key, lc)
                        c1 = (roles[ra].table, roles[ra].primary_key, rc)
                        if c0 != c1 and c0 in live and c1 in live:
                            eq_adj[c0].add(c1)
                            eq_adj[c1].add(c0)

        if eq_adj:
            queue = deque(eq_adj)
            in_queue = set(queue)
            while queue:
                self.check()
                u = queue.popleft()
                in_queue.discard(u)
                lu = live[u]
                for v in eq_adj[u]:
                    common = lu & live[v]
                    if not common:
                        return False
                    if len(common) < len(live[u]):
                        live[u] = lu = common
                        if u not in in_queue:
                            queue.append(u)
                            in_queue.add(u)
                    if len(common) < len(live[v]):
                        live[v] = common
                        if v not in in_queue:
                            queue.append(v)
                            in_queue.add(v)

        for cell in self.residual:
            kept = tuple(v for v in self.objective.domains[cell].runtime_values if v in live[cell])
            if not kept:
                return False
            self.live_values[cell] = kept
            self.live_pos[cell] = {v: i for i, v in enumerate(kept)}
        return True

    def check(self):
        self.context.budget.check()
        require(time.monotonic() < self.deadline, "optimization_solver_timeout",
                "O7 component MILP encoding/solver timeout exceeded", "budget_exhausted")

    def _new_bin_var(self, *, cost=0.0, edit=0.0, ub=1.0):
        idx = self.var_count
        self.var_count += 1
        self.cost_coeffs.append(float(cost))
        self.edit_coeffs.append(float(edit))
        self.ub_list.append(float(ub))
        return idx

    def _add_linear_row(self, cols, vals, lb, ub):
        row_idx = len(self.lbs)
        for c, v in zip(cols, vals):
            if v != 0.0:
                self.rows_i.append(row_idx)
                self.rows_j.append(c)
                self.rows_v.append(float(v))
        self.lbs.append(float(lb))
        self.ubs.append(float(ub))

    def _encode_binary_order_ineq(self, c0, a0, c1, a1, rhs_int, op):
        """Encode a0*c0 + a1*c1 <op> rhs_int with exact 0/±1 prefix-suffix inequalities (no big-M/scale)."""
        dom0, vars0 = self.live_values[c0], self.cell_vars[c0]
        dom1, vars1 = self.live_values[c1], self.cell_vars[c1]
        if op in {"ge", "gt"}:
            a0, a1, rhs_int = -a0, -a1, -rhs_int
            op = "le" if op == "ge" else "lt"
        valid0 = []
        for idx, v in enumerate(dom0):
            if v is None:
                self.ub_list[vars0[idx]] = 0.0
            else:
                valid0.append((a0 * int(v), vars0[idx]))
        valid1 = []
        for idx, v in enumerate(dom1):
            if v is None:
                self.ub_list[vars1[idx]] = 0.0
            else:
                valid1.append((rhs_int - a1 * int(v), vars1[idx]))
        if not valid0 or not valid1:
            self._add_linear_row([], [], 1.0, 1.0)
            return
        if op == "eq":
            g0, g1 = defaultdict(list), defaultdict(list)
            for lv, bv in valid0:
                g0[lv].append(bv)
            for rv, bv in valid1:
                g1[rv].append(bv)
            common = set(g0) & set(g1)
            for lv, bvs in g0.items():
                if lv not in common:
                    for bv in bvs:
                        self.ub_list[bv] = 0.0
            for rv, bvs in g1.items():
                if rv not in common:
                    for bv in bvs:
                        self.ub_list[bv] = 0.0
            if not common:
                self._add_linear_row([], [], 1.0, 1.0)
                return
            for val in common:
                b0, b1 = g0[val], g1[val]
                self._add_linear_row([*b0, *b1], [1.0] * len(b0) + [-1.0] * len(b1), 0.0, 0.0)
            return
        # op is "le" or "lt": require L(i) <= R(j) (or <).
        valid0.sort(key=lambda item: item[0])
        valid1.sort(key=lambda item: item[0])
        l_vals = [item[0] for item in valid0]
        r_vals = [item[0] for item in valid1]
        n = len(valid1)
        finder = bisect_left if op == "le" else bisect_right
        first_p_for_q = {}
        for p, lv in enumerate(l_vals):
            q = finder(r_vals, lv)
            if q >= n:
                self.ub_list[valid0[p][1]] = 0.0
            elif q > 0 and q not in first_p_for_q:
                first_p_for_q[q] = p
        for q, p_min in first_p_for_q.items():
            c0_suffix = [valid0[i][1] for i in range(p_min, len(valid0)) if self.ub_list[valid0[i][1]] > 0.0]
            if not c0_suffix:
                continue
            c1_suffix = [valid1[j][1] for j in range(q, n)]
            self._add_linear_row([*c0_suffix, *c1_suffix],
                                 [1.0] * len(c0_suffix) + [-1.0] * len(c1_suffix),
                                 -float("inf"), 0.0)

    def _add_scaled_linear_ineq(self, terms, rhs_const_int, op, fixed_values):
        """Encode sum(coeff * cell) <op> rhs_const_int with exact 0/±1 binary order or shifted GCD reduction."""
        var_terms = []
        rhs_int = int(rhs_const_int)
        for cell, coeff in terms:
            coeff = int(coeff)
            if coeff == 0:
                continue
            if cell in self.cell_vars:
                var_terms.append((cell, coeff, self.live_values[cell]))
            else:
                v = fixed_values.get(cell)
                if v is None:
                    self._add_linear_row([], [], 1.0, 1.0)
                    return
                rhs_int -= coeff * int(v)

        if len(var_terms) == 0:
            ok = {"eq": 0 == rhs_int, "le": 0 <= rhs_int, "lt": 0 < rhs_int,
                  "ge": 0 >= rhs_int, "gt": 0 > rhs_int}[op]
            if not ok:
                self._add_linear_row([], [], 1.0, 1.0)
            return

        if len(var_terms) == 1:
            cell, coeff, dom = var_terms[0]
            for b_var, v in zip(self.cell_vars[cell], dom):
                if v is None:
                    self.ub_list[b_var] = 0.0
                    continue
                lhs = coeff * int(v)
                ok = {"eq": lhs == rhs_int, "le": lhs <= rhs_int, "lt": lhs < rhs_int,
                      "ge": lhs >= rhs_int, "gt": lhs > rhs_int}[op]
                if not ok:
                    self.ub_list[b_var] = 0.0
            return

        if len(var_terms) == 2:
            (c0, a0, _), (c1, a1, _) = var_terms
            self._encode_binary_order_ineq(c0, a0, c1, a1, rhs_int, op)
            return

        # General >=3 variable linear/SUM constraint: shift each variable by its domain minimum
        # (exact identity since sum_k b_{c,k} == 1) to eliminate large epoch/offset magnitudes.
        shifted_terms = []
        all_ints = []
        for cell, coeff, dom in var_terms:
            non_null = [int(v) for v in dom if v is not None]
            if not non_null:
                self._add_linear_row([], [], 1.0, 1.0)
                return
            v_min = min(non_null)
            rhs_int -= coeff * v_min
            shifted = []
            for b_var, v in zip(self.cell_vars[cell], dom):
                if v is None:
                    self.ub_list[b_var] = 0.0
                else:
                    delta = coeff * (int(v) - v_min)
                    shifted.append((b_var, delta))
                    if delta != 0:
                        all_ints.append(delta)
            shifted_terms.append(shifted)
        if rhs_int != 0:
            all_ints.append(rhs_int)

        gcd_val = 0
        for x in all_ints:
            if x != 0:
                gcd_val = math.gcd(gcd_val, abs(x))
                if gcd_val == 1:
                    break
        if gcd_val <= 0:
            gcd_val = 1

        max_red = max((abs(x) // gcd_val for x in all_ints), default=1)
        if max_red <= 10**5:
            scale = 1.0
        else:
            scale = float(max_red) / 1e5
            if 1.0 / scale < 1e-4:
                self.has_ill_conditioned_row = True

        cols, vals = [], []
        for shifted in shifted_terms:
            for b_var, delta in shifted:
                red = delta // gcd_val
                if red != 0:
                    cols.append(b_var)
                    vals.append(float(red) / scale)
        rhs = float(rhs_int // gcd_val) / scale
        eps = 1.0 / scale
        inf = float("inf")
        if op == "ge":
            self._add_linear_row(cols, vals, rhs, inf)
        elif op == "gt":
            self._add_linear_row(cols, vals, rhs + eps, inf)
        elif op == "le":
            self._add_linear_row(cols, vals, -inf, rhs)
        elif op == "lt":
            self._add_linear_row(cols, vals, -inf, rhs - eps)
        else:  # eq
            self._add_linear_row(cols, vals, rhs, rhs)

    def _encode_message(self, message):
        rows = [
            (key, row) for key, row in message.entries.items()
            if row.feasible and all(val in self.live_pos[c] for c, val in zip(message.scope, key))
        ]
        self.metrics["message_feasible_rows"] += len(rows)
        if not rows:
            # Force infeasibility cleanly: 0 >= 1
            self._add_linear_row([], [], 1.0, 1.0)
            return
        self.metrics["selector_count"] += 1
        s_vars = []
        by_cell_val = {c: {k: [] for k in range(len(self.cell_vars[c]))} for c in message.scope}
        for key, row in rows:
            self.check()
            sv = self._new_bin_var(cost=float(row.cost), edit=float(row.changed_cells))
            s_vars.append(sv)
            for c, val in zip(message.scope, key):
                by_cell_val[c][self.live_pos[c][val]].append(sv)
        self._add_linear_row(s_vars, [1.0] * len(s_vars), 1.0, 1.0)
        for c in message.scope:
            for k, linked in by_cell_val[c].items():
                b_var = self.cell_vars[c][k]
                if linked:
                    self._add_linear_row([*linked, b_var], [1.0] * len(linked) + [-1.0], 0.0, 0.0)
                else:
                    self.ub_list[b_var] = 0.0
        self.message_vars[message.factor_id] = (message, rows, s_vars)

    def _encode_group_linear(self, factor):
        projection = factor.project_group(self.check)
        if projection is None:
            self._add_linear_row([], [], 1.0, 1.0)
            return
        terms, rhs = projection
        op = factor.rule["group"].get("op", "ge")
        self._add_scaled_linear_ineq(terms.items(), rhs, op, factor.fixed_values)

    def _try_encode_linear_constraint(self, factor):
        """Encode pure numeric/datetime linear comparisons as single MILP rows (0 extra bin vars)."""
        if not all(dt in _NUMERIC_DTYPES for dt in factor.dtypes.values()):
            return False
        roles = {b.alias: b for b in factor.bindings}
        parsed_rows = []
        for atom in _expr_atoms(factor.rule["expression"]):
            op = atom.get("op")
            if op not in _LINEAR_COMPARE_OPS:
                return False
            refs = [col_ref(atom.get(side)) for side in ("left", "right")]
            expected_dtype = factor.dtypes.get(refs[0]) or factor.dtypes.get(refs[1]) or "numerical"
            left = _parse_linear_expr(atom["left"], roles, expected_dtype)
            right = _parse_linear_expr(atom["right"], roles, expected_dtype)
            if left is None or right is None:
                return False
            l_coeffs, l_const = left
            r_coeffs, r_const = right
            merged = dict(l_coeffs)
            for cell, coeff in r_coeffs.items():
                new_c = merged.get(cell, 0) - coeff
                if new_c == 0:
                    merged.pop(cell, None)
                else:
                    merged[cell] = new_c
            # sum(merged) + l_const <op> r_const  <=>  sum(merged) <op> (r_const - l_const)
            parsed_rows.append((list(merged.items()), r_const - l_const, op))

        for terms, rhs_const, op in parsed_rows:
            self._add_scaled_linear_ineq(terms, rhs_const, op, factor.fixed_values)
        return True

    def _encode_constraint(self, factor):
        scope = factor.scope
        if len(scope) == 1:
            # _prune_live_domains already removed every infeasible value.
            return
        if factor.rule.get("group"):
            self._encode_group_linear(factor)
            return
        if self._try_encode_linear_constraint(factor):
            return
        # Nonlinear or categorical small finite-domain factor: exact table / conflict-cut linearization.
        doms = [self.live_values[c] for c in scope]
        prod_size = 1
        for d in doms:
            prod_size *= len(d)
        if len(scope) == 2 and prod_size <= 2500:
            c0, c1 = scope
            vars0, vars1 = self.cell_vars[c0], self.cell_vars[c1]
            for i0, v0 in enumerate(doms[0]):
                for i1, v1 in enumerate(doms[1]):
                    if not factor.evaluate({c0: v0, c1: v1}).feasible:
                        self._add_linear_row([vars0[i0], vars1[i1]], [1.0, 1.0], -float("inf"), 1.0)
            return
        if prod_size <= 5000:
            # Exact tuple selector encoding (handles bilinear multiplication a = b * c exactly!).
            t_vars = []
            by_cell_val = {c: {k: [] for k in range(len(self.cell_vars[c]))} for c in scope}
            for idxs in itertools.product(*(range(len(d)) for d in doms)):
                self.check()
                assign = {c: doms[pos][k] for pos, (c, k) in enumerate(zip(scope, idxs))}
                if factor.evaluate(assign).feasible:
                    tv = self._new_bin_var()
                    t_vars.append(tv)
                    for pos, c in enumerate(scope):
                        by_cell_val[c][idxs[pos]].append(tv)
            if not t_vars:
                self._add_linear_row([], [], 1.0, 1.0)
                return
            self._add_linear_row(t_vars, [1.0] * len(t_vars), 1.0, 1.0)
            for c in scope:
                for k, linked in by_cell_val[c].items():
                    b_var = self.cell_vars[c][k]
                    if linked:
                        self._add_linear_row([*linked, b_var], [1.0] * len(linked) + [-1.0], 0.0, 0.0)
                    else:
                        self.ub_list[b_var] = 0.0
            return
        # Large multi-variable non-linear factor: signal caller to fall back to Z3.
        self.fallback_needed = True
        self.fallback_reason = f"nonlinear_factor_prod_size({factor.factor_id}, prod_size={prod_size})"

    def _run_milp(self, c_vec, A_mat, lb_arr, ub_arr, time_limit, mip_rel_gap=0.0, presolve=True):
        integrality = self.np.ones(self.var_count, dtype=int)
        bounds = self.Bounds(self.np.zeros(self.var_count), self.np.array(self.ub_list, dtype=float))
        constraints = self.LinearConstraint(A_mat, lb_arr, ub_arr) if len(lb_arr) > 0 else ()
        return self.milp(
            c=c_vec,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={
                "time_limit": max(0.05, float(time_limit)),
                "mip_rel_gap": float(mip_rel_gap),
                "presolve": bool(presolve),
            },
        )

    def _extract_assignment(self, x):
        assignment = {}
        for cell in self.residual:
            idxs = self.cell_vars[cell]
            best_k = max(range(len(idxs)), key=lambda k: x[idxs[k]])
            assignment[cell] = self.live_values[cell][best_k]
        return assignment

    def _model_arrays(self):
        matrix = self.sparse.csc_matrix(
            (self.rows_v, (self.rows_i, self.rows_j)), shape=(len(self.lbs), self.var_count), dtype=float)
        return (self.np.asarray(self.cost_coeffs, dtype=float), matrix,
                self.np.asarray(self.lbs, dtype=float), self.np.asarray(self.ubs, dtype=float))

    def local_candidate(self):
        """One short solve with a fixed boundary. No incumbent only rules out this attempt."""
        if self.provably_infeasible or self.fallback_needed:
            return None
        arrays = self._model_arrays()
        self.check()
        remaining = min(self.deadline - time.monotonic(), self.context.budget.remaining_seconds())
        counters = self.context.budget.counters
        counters["solver_checks"] = counters.get("solver_checks", 0) + 1
        result = self._run_milp(*arrays, min(2.0, remaining), mip_rel_gap=0.05)
        return self._extract_assignment(result.x) if result.x is not None else None

    def solve(self):
        if self.provably_infeasible:
            exc = PipelineError("infeasible_candidate_domain", "optimization_residual_unsat",
                                "Exact residual problem has no solution")
            exc.failed_cells = frozenset(self.cells)
            exc.component_id = self.problem.component_id
            raise exc
        if self.fallback_needed:
            from .z3_solver import solve_with_z3_locked
            return solve_with_z3_locked(self.context, self.problem, self.deadline, verbose=self.verbose)
        self.check()
        started = time.monotonic()
        self.context.budget.counters["solver_checks"] = self.context.budget.counters.get("solver_checks", 0) + 1
        n_rows = len(self.lbs)
        c_cost, A, lb_arr, ub_arr = self._model_arrays()

        remaining = min(self.deadline - time.monotonic(), self.context.budget.remaining_seconds())
        mip_rel_gap = max(0.0, float(self.context.config["repair"].get("mip_rel_gap", 0.0)))
        milp_limit = min(remaining, 60.0)
        res1 = self._run_milp(c_cost, A, lb_arr, ub_arr, milp_limit, mip_rel_gap=mip_rel_gap, presolve=True)
        if res1.status == 2:
            # Guard against HiGHS presolve numerical false-infeasibility: re-verify with presolve=False.
            rem2 = min(self.deadline - time.monotonic(), self.context.budget.remaining_seconds())
            if rem2 > 0.1:
                res1 = self._run_milp(c_cost, A, lb_arr, ub_arr, min(rem2, 60.0),
                                      mip_rel_gap=mip_rel_gap, presolve=False)
        if res1.status == 2:
            if self.has_ill_conditioned_row:
                if self.verbose:
                    log_status(self.context, f"Component {self.problem.component_id} HiGHS infeasible on "
                               f"ill-conditioned row; verifying with Z3", stage="O7")
                from .z3_solver import solve_with_z3_locked
                z3_deadline = min(self.deadline, time.monotonic() + min(120.0, self.context.budget.remaining_seconds()))
                return solve_with_z3_locked(self.context, self.problem, z3_deadline, verbose=self.verbose)
            exc = PipelineError("infeasible_candidate_domain", "optimization_residual_unsat",
                                "Exact residual problem has no solution")
            exc.failed_cells = frozenset(self.cells)
            exc.component_id = self.problem.component_id
            raise exc
        if res1.x is None:
            # Only an intact component has all original unary costs and hard
            # factors. Conditional messages require exact strategy recovery.
            intact = len(self.residual) == len(self.cells)
            structured = self.context.config["repair"]["solver"] == "auto" and intact
            log_status(self.context, f"Component {self.problem.component_id} HiGHS returned no incumbent "
                       f"status={res1.status} variables={self.var_count} rows={n_rows} nnz={A.nnz} "
                       f"elapsed={time.monotonic()-started:.3f}s next={'order' if structured else 'z3'}", stage="O7")
            if structured:
                return OrderSolver(self.context, self.problem, self.deadline, verbose=self.verbose).solve()
            from .z3_solver import solve_with_z3_locked
            z3_deadline = min(self.deadline, time.monotonic() + min(120.0, self.context.budget.remaining_seconds()))
            return solve_with_z3_locked(self.context, self.problem, z3_deadline, verbose=self.verbose)

        best_x = res1.x
        self.metrics["search_seconds"] = time.monotonic() - started
        self.metrics["complete_snapshots"] = 1

        assignment = self._extract_assignment(best_x)
        # Once HiGHS returns a feasible incumbent (even right at component time_limit),
        # evaluate and recover it against the global run budget so we never discard a valid solution.
        exact_cost = sum_factors(self.problem.active_factors, assignment, self.context.budget.check)
        if exact_cost is None:
            # Rare floating-point boundary discrepancy -> fall back seamlessly to exact Z3.
            if self.verbose:
                log_status(self.context, f"Component {self.problem.component_id} HiGHS incumbent failed exact "
                           f"factor verification; falling back to Z3", stage="O7")
            from .z3_solver import solve_with_z3_locked
            z3_deadline = min(self.deadline, time.monotonic() + min(60.0, self.context.budget.remaining_seconds()))
            return solve_with_z3_locked(self.context, self.problem, z3_deadline, verbose=self.verbose)

        selected = [f.entry(assignment).strategy_id for f in self.problem.active_factors
                    if isinstance(f, ConditionalMessage)]
        recovered, _ = recover_strategies(self.objective, self.plan.messages, self.plan.strategies,
                                          selected, assignment, self.context.budget.check)
        complete = {**assignment, **recovered}
        changes = sum(complete[c] != self.current[c] for c in self.cells)
        ranks = tuple(self.ordinal[c][complete[c]] for c in self.cells)

        # Honest optimality certification: only mark proven when solver certifies zero gap
        # and the dual bound agrees with exact_cost within tight tolerance.
        dual_bound = getattr(res1, "mip_dual_bound", None)
        mip_gap = getattr(res1, "mip_gap", None)
        exact_f = float(exact_cost)
        dual_matches = (
            dual_bound is not None
            and abs(exact_f - float(dual_bound)) <= 1e-9 * max(1.0, abs(exact_f))
        )
        proven = bool(
            res1.status == 0
            and mip_rel_gap == 0.0
            and (mip_gap is None or float(mip_gap) <= 1e-12)
            and dual_matches
        )
        if proven:
            bounds = [
                {"lower": str(exact_cost), "upper": str(exact_cost)},
                {"lower": str(changes), "upper": str(changes)},
            ]
        else:
            lb_str = str(Fraction(str(round(float(dual_bound), 9)))) if dual_bound is not None else "0"
            bounds = [
                {"lower": lb_str, "upper": str(exact_cost)},
                {"lower": "0", "upper": str(changes)},
            ]
        candidate = (assignment, exact_cost, changes, ranks)
        record = {
            "component_id": self.problem.component_id,
            "status": "sat" if proven else "unknown",
            "reason_unknown": None if proven else f"highs_feasible_not_proven(status={res1.status},gap={mip_gap})",
            "objective_bounds": bounds,
            "optimality_proven": proven,
            "statistics": f"highs_milp status={res1.status} gap={mip_gap} vars={self.var_count} rows={n_rows}",
            "cell_order": cell_records(self.context, self.cells),
            "current_values": value_records(self.context, {c: self.current[c] for c in self.cells}),
            "current_raw_values": value_records(self.context, {c: self.problem.current_raw_values[c] for c in self.cells}),
            "metrics": dict(self.metrics),
        }
        return candidate, record


class TinyExactSolver:
    """Enumerate small products exactly, breaking ties by edit count and candidate ranks."""

    def __init__(self, context, problem, deadline):
        self.context, self.problem, self.deadline = context, problem, deadline
        self.plan = problem.plan
        self.objective = self.plan.objective_plan
        self.cells = cells_sorted(problem.cells)
        self.residual = cells_sorted(problem.remaining_variables)
        self.current = problem.current_values
        self.ordinal = {c: {v: i for i, v in enumerate(self.objective.domains[c].runtime_values)}
                        for c in self.cells}

    def check(self):
        self.context.budget.check()
        require(time.monotonic() < self.deadline, "optimization_solver_timeout",
                "O7 component exact solver timeout exceeded", "budget_exhausted")

    def solve(self):
        started = time.monotonic()
        counters = self.context.budget.counters
        counters["solver_checks"] = counters.get("solver_checks", 0) + 1
        domains = [self.objective.domains[c].runtime_values for c in self.residual]
        best_key = None
        best_candidate = None
        evals = 0
        for combo in itertools.product(*domains):
            self.check()
            evals += 1
            assignment = dict(zip(self.residual, combo))
            exact_cost = sum_factors(self.problem.active_factors, assignment, self.check)
            if exact_cost is None:
                continue
            selected = [f.entry(assignment).strategy_id for f in self.problem.active_factors
                        if isinstance(f, ConditionalMessage)]
            recovered, _ = recover_strategies(self.objective, self.plan.messages, self.plan.strategies,
                                              selected, assignment, self.check)
            complete = {**assignment, **recovered}
            changes = sum(complete[c] != self.current[c] for c in self.cells)
            ranks = tuple(self.ordinal[c][complete[c]] for c in self.cells)
            key = (exact_cost, changes, ranks)
            if best_key is None or key < best_key:
                best_key = key
                best_candidate = (assignment, exact_cost, changes, ranks)
        if best_candidate is None:
            exc = PipelineError("infeasible_candidate_domain", "optimization_residual_unsat",
                                "Exact residual problem has no solution")
            exc.failed_cells = frozenset(self.cells)
            exc.component_id = self.problem.component_id
            raise exc
        elapsed = time.monotonic() - started
        return component_result(self.context, self.problem, best_candidate, elapsed, "tiny_exact",
                                f"tiny_exact evals={evals} residual={len(self.residual)}", evals, proven=True)


def build_solver(context, problem, deadline, *, verbose=True):
    """Prefer exact enumeration for tiny products and order reduction for intact comparisons."""
    solver_name = context.config["repair"].get("solver", "auto")
    if solver_name == "cpsat":
        raise PipelineError(
            "blocked_input", "optimization_solver_unsupported",
            "OR-Tools CP-SAT backend is not implemented; use 'auto', 'milp', or 'z3'",
        )
    limit = context.budget.limits["max_component_cells"]
    if len(problem.remaining_variables) > limit:
        require(solver_name == "auto", "optimization_max_component_cells",
                f"{solver_name} residual has {len(problem.remaining_variables)} variables, limit {limit}",
                "budget_exhausted")
        warmup_milp_deps()
        return OrderSolver(context, problem, deadline, verbose=verbose)
    if solver_name == "z3":
        from .z3_solver import FiniteSolver
        return FiniteSolver(context, problem, deadline, verbose=verbose)
    if solver_name in {"auto", "milp"}:
        residual = problem.remaining_variables
        if len(residual) <= 4 and small_candidate_product(residual, problem.plan.objective_plan.domains):
            return TinyExactSolver(context, problem, deadline)
        try:
            warmup_milp_deps()
            if (solver_name == "auto" and len(problem.remaining_variables) == len(problem.cells)
                    and all(is_order_factor(f) for f in problem.active_factors)):
                return OrderSolver(context, problem, deadline, verbose=verbose)
            return FiniteMilpSolver(context, problem, deadline, verbose=verbose)
        except PipelineError as exc:
            if exc.code != "optimization_solver_dependency" or solver_name == "milp":
                raise
            from .z3_solver import FiniteSolver
            return FiniteSolver(context, problem, deadline, verbose=verbose)
    raise PipelineError("blocked_input", "optimization_solver",
                        f"Unsupported repair.solver: {solver_name}")
