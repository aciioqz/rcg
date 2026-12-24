"""Per-cell finite candidates from physical constraint instances and legal anchors."""
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from ..core import PipelineError, require
from ..dependency import col_ref
from ..exact_values import NUMERIC_SCALE, original_value, runtime_value
from ..repair_config import default_domain_step, normalize_domain_spec, typed_runtime
from ..validation import evaluate_runtime_predicate
from .candidates import atoms, generate_anchors, strict_delta
from .initialization import _freeze
from .progress import Progress, status
from .stages import cell_id, cells_sorted, plain


@dataclass(frozen=True)
class CellDomain:
    cell: tuple
    dtype: str
    raw_values: tuple
    runtime_values: tuple
    step: object
    conditions: object
    search_scope: str
    _values: frozenset = field(repr=False)

    def contains(self, value):
        if self.dtype in {"integer", "numerical", "datetime", "boolean"}:
            return type(value) is int and value in self._values
        return isinstance(value, str) and value in self._values


def _column_plan(context, name, rules):
    table, column = name.split(".")
    metadata = context.metadata["tables"][table]["columns"][column]
    dtype = metadata["sdtype"]
    repair = context.config["repair"]
    configured = repair["domains"].get(name)
    observed = (context.column_thresholds["tables"][table]["columns"].get(column)
                if context.column_thresholds is not None and configured is None else None)
    declarations, seeds = [], []
    lower, upper = None, None
    for kind, raw in (("metadata_domain", metadata.get("domain")), ("configured_domain", configured)):
        if raw is None:
            continue
        spec = normalize_domain_spec(raw, dtype, name)
        declarations.append((kind, spec))
        if "values" in spec:
            seeds.append((spec["values"], {"kind": kind, "column": name}))
        else:
            lower = spec["lower"] if lower is None else max(lower, spec["lower"])
            upper = spec["upper"] if upper is None else min(upper, spec["upper"])
            if kind == "configured_domain":
                values = []
                total = (spec["upper"] - spec["lower"]) // spec["step"] + 1
                with Progress(f"Explicit domain {name}", total, "candidates") as progress:
                    for value in range(spec["lower"], spec["upper"] + 1, spec["step"]):
                        context.budget.check()
                        values.append(value)
                        progress.update()
                seeds.append((tuple(values), {"kind": kind, "column": name}))
            else:
                seeds.append(((spec["lower"], spec["upper"]), {"kind": kind, "column": name}))
    for rule in rules:
        for node in atoms(rule["expression"]):
            source = {"kind": "accepted_domain_rule", "constraint_id": rule["id"], "column": name, "operator": node["op"]}
            if node["op"] == "in":
                seeds.append((tuple(typed_runtime(v, dtype, rule["id"]) for v in node["values"]), source))
                continue
            require(col_ref(node["right"]) is not None and "lit" in node["left"],
                    "optimization_domain_shape", f"Invalid normalized domain rule {rule['id']}", "blocked_input")
            value = typed_runtime(node["left"]["lit"], dtype, rule["id"])
            op = node["op"]
            if op in {"lt", "le"}:
                value += strict_delta(dtype) if op == "lt" else 0
                lower = value if lower is None else max(lower, value)
            elif op in {"gt", "ge"}:
                value -= strict_delta(dtype) if op == "gt" else 0
                upper = value if upper is None else min(upper, value)
            seeds.append(((value,), source))
    if dtype == "boolean":
        seeds.append(((0, 1), {"kind": "boolean_values", "column": name}))
    if observed is not None and dtype in {"categorical", "boolean"}:
        seeds.append((tuple(typed_runtime(v, dtype, name) for v in observed["values"]),
                      {"kind": "train_observed_values", "column": name}))
    ranges = [spec for _, spec in declarations if "step" in spec]
    if ranges:
        grid = max(ranges, key=lambda spec: spec["step"])
        first = grid["lower"] + max(0, -(-(lower - grid["lower"]) // grid["step"])) * grid["step"]
        last = grid["lower"] + ((upper - grid["lower"]) // grid["step"]) * grid["step"]
        if first <= last:
            seeds.append(((first, last), {"kind": "legal_range_boundaries", "column": name}))
    step = (normalize_domain_spec(configured, dtype, name).get("step") if configured is not None else None)
    if step is None and dtype in {"integer", "numerical", "datetime"}:
        step = default_domain_step(dtype, repair)
    return {"dtype": dtype, "step": step, "rules": rules, "declarations": declarations, "seeds": seeds,
        "observed": observed, "conditions": {"metadata_domain": metadata.get("domain"), "configured_domain": configured,
            "train_threshold": observed, "accepted_domain_rules": [{"constraint_id": r["id"], "expression": r["expression"]} for r in rules]}}


def _rejection(value, plan):
    dtype = plan["dtype"]
    valid = (isinstance(value, str) if dtype == "categorical" else type(value) is int and
             (dtype != "integer" or value % NUMERIC_SCALE == 0) and (dtype != "boolean" or value in (0, 1)))
    if not valid:
        return "type_or_precision"
    try:
        if runtime_value(original_value(value, dtype), dtype) != value:
            return "type_or_precision"
    except (PipelineError, ValueError, TypeError, OverflowError):
        return "type_or_precision"
    for kind, spec in plan["declarations"]:
        allowed = value in spec["values"] if "values" in spec else (
            spec["lower"] <= value <= spec["upper"] and (value - spec["lower"]) % spec["step"] == 0)
        if not allowed:
            return kind
    for rule in plan["rules"]:
        ref = f"{rule['anchor_alias']}.{rule['anchor_column'].split('.')[1]}"
        if not evaluate_runtime_predicate(rule["expression"], {ref: value}, {ref: dtype}):
            return f"accepted_constraint:{rule['id']}"
    return None


def build_domains(context, components, *, densities=None, expansion_round=0,
                  expand_cells=None, previous_domains=None):
    """Generate independent candidate sets using the whole O4 instance closure."""
    context.budget.check()
    ordered = cells_sorted(components.closure_cells)
    names = sorted({f"{cell[0]}.{cell[2]}" for cell in ordered})
    rules = {name: [] for name in names}
    for rule in context.accepted_constraints:
        if rule["type"] == "domain_bound" and rule["anchor_column"] in rules:
            rules[rule["anchor_column"]].append(rule)
    status(context, f"Build constraint-derived domains: {len(ordered)} cells, {len(components.instance_ids)} instances")
    plans = {}
    with Progress("Compile column legal conditions", len(names), "columns") as progress:
        for name in names:
            context.budget.check()
            plans[name] = _column_plan(context, name, tuple(rules[name]))
            progress.update(detail=f"column={name}")
    pool = generate_anchors(context, components, plans, densities=densities,
                            expansion_round=expansion_round, expand_cells=expand_cells,
                            previous_domains=previous_domains)

    # Equalities often propagate the same candidates to thousands of cells.
    # Keep the caches local to this O5 invocation and share immutable values only.
    @lru_cache(maxsize=65536)
    def legal(name, value):
        return _rejection(value, plans[name]) is None

    @lru_cache(maxsize=256)
    def compact_values(name, values):
        plan = plans[name]
        kept = tuple(sorted(v for v in values if legal(name, v)))
        if not kept and plan["observed"] and plan["dtype"] in {"integer", "numerical", "datetime"}:
            endpoints = {typed_runtime(plan["observed"][k], plan["dtype"], k)
                         for k in ("lower", "upper") if plan["observed"][k] is not None}
            kept = tuple(sorted(v for v in endpoints if legal(name, v)))
        raw = tuple(original_value(v, plan["dtype"]) for v in kept)
        return raw, kept, frozenset(kept)

    conditions_by_column = {name: _freeze(plan["conditions"]) for name, plan in plans.items()}
    domains = {}
    first_empty = None
    expand_set = set(expand_cells) if expand_cells is not None else set()
    incremental = bool(expansion_round > 0 and previous_domains is not None and expand_cells is not None)
    with Progress("Filter and bind cell candidates", len(ordered), "cells") as progress:
        for cell in ordered:
            context.budget.check()
            if incremental and cell not in expand_set and cell in previous_domains:
                domains[cell] = previous_domains[cell]
                progress.update(detail=f"cell={cell_id(cell)} reused={len(domains[cell].runtime_values)}")
                continue
            name = f"{cell[0]}.{cell[2]}"
            plan = plans[name]
            if pool.compact:
                raw, kept, allowed = compact_values(name, frozenset(pool.values.pop(cell)))
                if not kept:
                    if first_empty is None:
                        first_empty = cell, ""
                    progress.update()
                    continue
                domains[cell] = CellDomain(cell, plan["dtype"], raw, kept, plan["step"],
                                           conditions_by_column[name], "candidate_domain", allowed)
                progress.update()
                continue
            candidates = pool.values[cell]
            # Numeric observations supply only fallback endpoints, never a hard range/grid.
            observed = plan["observed"]
            if observed is not None and plan["dtype"] in {"integer", "numerical", "datetime"} and not any(
                    _rejection(v, plan) is None for v in candidates):
                for key in ("lower", "upper"):
                    if observed[key] is not None:
                        pool.add(cell, typed_runtime(observed[key], plan["dtype"], key),
                                 {"kind": "train_reference_endpoint", "endpoint": key})
            kept, rejected, sources = [], [], []
            for value in sorted(candidates, key=lambda v: (isinstance(v, str), v)):
                context.budget.check()
                reason = _rejection(value, plan)
                origins = [candidates[value][sid] for sid in sorted(candidates[value])]
                record = {"runtime_value": value, "sources": origins}
                if reason is None:
                    kept.append(value)
                    sources.append(record)
                else:
                    rejected.append({**record, "reason": reason})
            if not kept:
                if first_empty is None:
                    first_empty = cell, (f" rejection_counts={dict(Counter(r['reason'] for r in rejected))}"
                                         f" constraint_ids={[r['id'] for r in plan['rules']]}")
                progress.update()
                continue
            raw = tuple(original_value(v, plan["dtype"]) for v in kept)
            conditions = {**plan["conditions"], "generation": {"mode": "constraint_anchors", "neighbor_offsets": [-1, 0, 1],
                "strict_delta": strict_delta(plan["dtype"]) if plan["dtype"] in {"integer", "numerical", "datetime"} else None},
                "candidate_sources": sources, "rejected_candidates": rejected}
            domains[cell] = CellDomain(cell, plan["dtype"], raw, tuple(kept), plan["step"], _freeze(conditions),
                                      "candidate_domain", frozenset(kept))
            progress.update(detail=f"cell={cell_id(cell)} accepted={len(kept)} rejected={len(rejected)}")
    if first_empty is not None:
        # Finish filtering so retries can reuse every complete independent component.
        cell, detail = first_empty
        error = PipelineError("infeasible_candidate_domain", "optimization_empty_domain",
                              f"No legal candidates for {cell_id(cell)}{detail}")
        error.cell = cell
        error.domains = domains
        raise error
    status(context, f"Per-cell candidates ready: {len(domains)} domains; complete business factors remain mandatory")
    return _freeze(domains)
