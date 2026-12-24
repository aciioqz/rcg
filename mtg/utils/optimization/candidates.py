"""Generate finite cell anchors from complete, physically bound IR instances."""
from collections import defaultdict, deque
from collections.abc import Mapping

from ..core import digest
from ..dependency import ARITHMETIC_OPS, col_ref
from ..exact_values import NUMERIC_SCALE, runtime_value
from ..validation import evaluate_runtime_expr
from .progress import Progress
from .stages import COMPACT_STAGE_CELL_LIMIT, cell_record, cells_sorted, current_value, plain


def atoms(expression):
    if expression["op"] == "and":
        for child in expression["args"]:
            yield from atoms(child)
    else:
        yield expression


def strict_delta(dtype):
    return NUMERIC_SCALE if dtype == "integer" else 1


class CandidateAnchors:
    """Keep finite seeds and their provenance; neighborhood values never reseed themselves."""

    def __init__(self, context, cells, *, compact=False):
        self.context = context
        self.compact = compact
        self.values = {cell: set() if compact else {} for cell in cells}

    def add_many(self, cell, values, source):
        if cell not in self.values:
            return
        if self.compact:
            self.values[cell].update(v for v in values if v is not None)
            return
        source = plain(source)
        identity = digest(source)
        for value in values:
            self.context.budget.check()
            if value is not None:
                self.values[cell].setdefault(value, {})[identity] = source

    def add(self, cell, value, source):
        self.add_many(cell, (value,), source)

    def merge_equalities(self, graph, edge_sources, *, final=False):
        seen = set()
        with Progress("Propagate equality anchors", len(graph), "cells") as progress:
            for first in cells_sorted(graph):
                if first in seen:
                    continue
                group, pending = set(), deque([first])
                while pending:
                    self.context.budget.check()
                    cell = pending.popleft()
                    if cell in group:
                        continue
                    group.add(cell)
                    pending.extend(graph[cell] - group)
                seen.update(group)
                if self.compact:
                    # O5 hashes the values only. Share the final union, never the
                    # mutable snapshot used to generate per-cell neighborhoods.
                    values = set()
                    for cell in group:
                        if cell in self.values:
                            values.update(self.values[cell])
                        else:
                            values.add(runtime_value(current_value(self.context, cell), self.context.cell_registry[cell].dtype))
                    values.discard(None)
                    merged = frozenset(values)
                    for cell in group:
                        if cell in self.values:
                            self.values[cell] = merged if final else set(merged)
                    progress.update(len(group))
                    continue
                sources = {}
                for cell in cells_sorted(group):
                    if cell in self.values:
                        for value, origins in self.values[cell].items():
                            sources.setdefault(value, {}).update(origins)
                    else:
                        value = runtime_value(current_value(self.context, cell), self.context.cell_registry[cell].dtype)
                        if value is not None:
                            source = {"kind": "readonly_value", "cell": cell_record(self.context, cell)}
                            sources.setdefault(value, {})[digest(source)] = source
                evidence = {"kind": "equality_propagation", "cells": [cell_record(self.context, c) for c in cells_sorted(group)],
                    "instances": sorted({(s["constraint_id"], s["instance_id"]) for c in group for s in edge_sources[c]})}
                evidence = {**evidence, "instances": [{"constraint_id": cid, "instance_id": iid} for cid, iid in evidence["instances"]]}
                for cell in cells_sorted(group):
                    if cell in self.values:
                        self.add_many(cell, sources, evidence)
                        for value, origins in sources.items():
                            self.values[cell][value].update(origins)
                    progress.update(detail=f"cell={cell_record(self.context, cell)}")


def _operand(context, node, bindings, dtype):
    ref = col_ref(node)
    if ref:
        alias, column = ref.split(".")
        binding = bindings[alias]
        cell = binding.table, binding.primary_key, column
        return cell, runtime_value(current_value(context, cell), context.cell_registry[cell].dtype)
    value = runtime_value(node["lit"], dtype)
    return None, int(value) if dtype == "boolean" else value


def generate_anchors(context, components, plans, *, densities=None, expansion_round=0,
                     expand_cells=None, previous_domains=None):
    all_cells = cells_sorted(components.closure_cells)
    repair = context.config["repair"]
    interior_k = int(repair.get("interior_candidates", 0))
    expand_set = set(expand_cells) if expand_cells is not None else set()
    incremental = bool(expansion_round > 0 and previous_domains is not None and expand_cells is not None)
    cells = [c for c in all_cells if c in expand_set or c not in previous_domains] if incremental else all_cells
    target_set = set(cells)
    pool = CandidateAnchors(context, cells, compact=len(all_cells) > COMPACT_STAGE_CELL_LIMIT)
    with Progress("Seed per-cell candidates", len(cells), "cells") as progress:
        for cell in cells:
            col_name = f"{cell[0]}.{cell[2]}"
            plan = plans[col_name]
            registered = context.cell_registry[cell]
            for kind, value in (("D0", registered.runtime_value), ("current", runtime_value(current_value(context, cell), plan["dtype"]))):
                pool.add(cell, value, {"kind": kind, "cell": cell_record(context, cell)})
            for values, source in plan["seeds"]:
                pool.add_many(cell, values, source)
            if densities and col_name in densities:
                k = interior_k + (expansion_round * 2 if cell in expand_set else 0)
                if k > 0:
                    interior = densities[col_name].interior_candidates(k, step=plan["step"])
                    if interior:
                        pool.add_many(cell, interior, {"kind": "empirical_interior", "column": col_name, "k": k})
            progress.update(detail=f"cell={cell_record(context, cell)} anchors={len(pool.values[cell])}")

    rules = {r["id"]: r for r in context.accepted_constraints}
    comparisons, groups, arithmetics = [], [], []
    equality = defaultdict(set)
    equality_sources = defaultdict(list)
    instance_ids = components.instance_ids
    with Progress("Read constraint-bound anchors", len(instance_ids), "instances") as progress:
        for iid in instance_ids:
            context.budget.check()
            instance = components.detection.instances.get(iid)
            if incremental and not (instance.business_cells & target_set):
                progress.update(detail=f"constraint={instance.constraint_id} instance={iid}")
                continue
            rule = rules[instance.constraint_id]
            bindings = {b.alias: b for b in instance.bindings}
            evidence = {"constraint_id": rule["id"], "instance_id": iid}
            if rule["group"]:
                groups.append((rule, instance, bindings, evidence))
            elif rule["type"] == "arithmetic":
                arithmetics.append((rule, instance, bindings, evidence))
            else:
                for node in atoms(rule["expression"]):
                    if node["op"] == "in":
                        continue
                    reference = col_ref(node["left"]) or col_ref(node["right"])
                    alias, column = reference.split(".")
                    dtype = context.metadata["tables"][bindings[alias].table]["columns"][column]["sdtype"]
                    left, right = [_operand(context, node[side], bindings, dtype) for side in ("left", "right")]
                    comparisons.append((node["op"], left, right, evidence))
                    if node["op"] == "eq" and left[0] is not None and right[0] is not None:
                        equality[left[0]].add(right[0])
                        equality[right[0]].add(left[0])
                        if not pool.compact:
                            equality_sources[left[0]].append(evidence)
                            equality_sources[right[0]].append(evidence)
                    elif node["op"] == "eq":
                        for target, other in ((left, right), (right, left)):
                            pool.add(target[0], other[1], {"kind": "equality_boundary", **evidence})
            progress.update(detail=f"constraint={rule['id']} instance={iid}")

    pool.merge_equalities(equality, equality_sources)
    # Use a fixed finite snapshot: local grid offsets do not cause recursive expansion.
    snapshot = {cell: tuple(values) for cell, values in pool.values.items()}
    with Progress("Generate comparison boundaries", len(comparisons), "comparisons") as progress:
        for op, left, right, evidence in comparisons:
            context.budget.check()
            if op != "eq":
                for side, (target, other) in enumerate(((left, right), (right, left))):
                    cell = target[0]
                    if cell not in pool.values:
                        continue
                    plan = plans[f"{cell[0]}.{cell[2]}"]
                    dtype, step = plan["dtype"], plan["step"]
                    # The counterparty may itself change; its equality anchors are relevant too.
                    other_values = snapshot.get(other[0], (other[1],))
                    direction = (-1 if op in {"lt", "le"} else 1) * (1 if side == 0 else -1)
                    for value in other_values:
                        if value is None:
                            continue
                        pool.add(cell, value, {"kind": "comparison_equality_boundary", "operator": op,
                            "counterparty": cell_record(context, other[0]) if other[0] else {"runtime_value": value}, **evidence})
                        if dtype in {"integer", "numerical", "datetime"}:
                            boundary = value + direction * strict_delta(dtype) if op in {"lt", "gt"} else value
                            pool.add(cell, boundary, {"kind": "strict_boundary" if op in {"lt", "gt"} else "comparison_boundary",
                                "operator": op, "anchor": value, **evidence})
                            for anchor in (target[1], boundary):
                                if anchor is None:
                                    continue
                                pool.add_many(cell, (anchor - step, anchor, anchor + step),
                                    {"kind": "local_neighborhood", "anchor": anchor, "step": step, "offsets": [-1, 0, 1], **evidence})
            progress.update(detail=f"constraint={evidence['constraint_id']} operator={op}")

    # Generate arithmetic anchors (supports arbitrary nested add/sub/mul with literals, e.g. a * b +- tol).
    def _eval_arith_rt(node, rmap):
        ref = col_ref(node)
        if ref is not None:
            _, val = _operand(context, ref, rmap, "numerical")
            return val
        if isinstance(node, Mapping) and set(node) == {"lit"}:
            return runtime_value(node["lit"], "numerical")
        if isinstance(node, Mapping) and node.get("op") in ARITHMETIC_OPS:
            lv = _eval_arith_rt(node["left"], rmap)
            rv = _eval_arith_rt(node["right"], rmap)
            if lv is None or rv is None:
                return None
            op_a = node["op"]
            if op_a == "add":
                return lv + rv
            if op_a == "sub":
                return lv - rv
            return (lv * rv) // NUMERIC_SCALE
        return None

    def _unwrap_const_offset(node):
        """Return (inner_node, signed_const_offset_rt) if node is inner +- lit."""
        if not isinstance(node, Mapping) or node.get("op") not in {"add", "sub"}:
            return node, 0
        l_n, r_n = node["left"], node["right"]
        if isinstance(r_n, Mapping) and set(r_n) == {"lit"}:
            off = runtime_value(r_n["lit"], "numerical")
            return l_n, (off if node["op"] == "add" else -off)
        if node["op"] == "add" and isinstance(l_n, Mapping) and set(l_n) == {"lit"}:
            return r_n, runtime_value(l_n["lit"], "numerical")
        return node, 0

    for rule, instance, bindings, evidence in arithmetics:
        context.budget.check()
        expr = rule["expression"]
        left_node, right_node = expr["left"], expr["right"]
        for target_side, other_side in ((right_node, left_node), (left_node, right_node)):
            t_ref = col_ref(target_side)
            if not t_ref:
                continue
            t_cell, t_val = _operand(context, t_ref, bindings, "numerical")
            eval_val = _eval_arith_rt(other_side, bindings)
            if eval_val is not None:
                pool.add(t_cell, eval_val, {"kind": "arithmetic_eval", **evidence})
            inner, offset = _unwrap_const_offset(other_side)
            if offset != 0:
                base_val = _eval_arith_rt(inner, bindings)
                if base_val is not None:
                    pool.add(t_cell, base_val, {"kind": "arithmetic_eval_base", **evidence})
            if isinstance(inner, Mapping) and inner.get("op") in ARITHMETIC_OPS:
                a_op = inner["op"]
                l1_ref, l2_ref = col_ref(inner["left"]), col_ref(inner["right"])
                if l1_ref and l2_ref:
                    c1, v1 = _operand(context, l1_ref, bindings, "numerical")
                    c2, v2 = _operand(context, l2_ref, bindings, "numerical")
                    adj_t = None if t_val is None else (t_val - offset)
                    if adj_t is not None and v2 is not None:
                        if a_op == "add":
                            pool.add(c1, adj_t - v2, {"kind": "arithmetic_invert", "op": a_op, **evidence})
                        elif a_op == "sub":
                            pool.add(c1, adj_t + v2, {"kind": "arithmetic_invert", "op": a_op, **evidence})
                        elif a_op == "mul" and v2 != 0:
                            pool.add(c1, (adj_t * NUMERIC_SCALE) // v2, {"kind": "arithmetic_invert", "op": a_op, **evidence})
                    if adj_t is not None and v1 is not None:
                        if a_op == "add":
                            pool.add(c2, adj_t - v1, {"kind": "arithmetic_invert", "op": a_op, **evidence})
                        elif a_op == "sub":
                            pool.add(c2, v1 - adj_t, {"kind": "arithmetic_invert", "op": a_op, **evidence})
                        elif a_op == "mul" and v1 != 0:
                            pool.add(c2, (adj_t * NUMERIC_SCALE) // v1, {"kind": "arithmetic_invert", "op": a_op, **evidence})

    with Progress("Generate complete SUM boundaries", len(groups), "groups") as progress:
        for rule, instance, bindings, evidence in groups:
            context.budget.check()
            group = rule["group"]
            if group.get("kind") == "cross_sibling":
                left_alias, right_alias = group["left_alias"], group["right_alias"]
                left_ref = col_ref(rule["expression"]["left"]["arg"])
                right_ref = col_ref(rule["expression"]["right"]["arg"])
                l_members = [_operand(context, left_ref, {**bindings, b.alias: b}, "numerical")
                             for b in instance.members if b.alias == left_alias]
                r_members = [_operand(context, right_ref, {**bindings, b.alias: b}, "numerical")
                             for b in instance.members if b.alias == right_alias]
                l_vals = [v for _, v in l_members]
                r_vals = [v for _, v in r_members]
                if all(v is not None for v in l_vals) and all(v is not None for v in r_vals):
                    l_sum, r_sum = sum(l_vals), sum(r_vals)
                    for i, (cell, val) in enumerate(l_members):
                        pool.add(cell, r_sum - (l_sum - val), {"kind": "sibling_sum_residual", **evidence})
                    for i, (cell, val) in enumerate(r_members):
                        pool.add(cell, l_sum - (r_sum - val), {"kind": "sibling_sum_residual", **evidence})
                    if expansion_round > 0:
                        diff = r_sum - l_sum
                        if l_members:
                            share = diff // len(l_members)
                            for cell, val in l_members:
                                if cell in expand_set:
                                    pool.add(cell, val + share, {"kind": "expansion_equal_split", "round": expansion_round, **evidence})
                        if r_members:
                            share = (-diff) // len(r_members)
                            for cell, val in r_members:
                                if cell in expand_set:
                                    pool.add(cell, val + share, {"kind": "expansion_equal_split", "round": expansion_round, **evidence})
                progress.update(detail=f"constraint={rule['id']} members={len(instance.members)}")
                continue

            agg = group.get("agg", "sum")
            parent_ref = col_ref(rule["expression"]["left"])
            parent, limit = _operand(context, parent_ref, bindings, "numerical")
            if agg == "count":
                cnt_val = len(instance.members) * NUMERIC_SCALE
                if parent in pool.values:
                    plan = plans[f"{parent[0]}.{parent[2]}"]
                    step = plan["step"]
                    pool.add(parent, cnt_val, {"kind": "complete_count", "anchor": cnt_val, **evidence})
                    pool.add_many(parent, (cnt_val - step, cnt_val, cnt_val + step),
                                  {"kind": "local_neighborhood", "anchor": cnt_val, "step": step, "offsets": [-1, 0, 1], **evidence})
                progress.update(detail=f"constraint={rule['id']} members={len(instance.members)}")
                continue

            member_ref = col_ref(rule["expression"]["right"]["arg"])
            members = [_operand(context, member_ref, {**bindings, b.alias: b}, "numerical") for b in instance.members]
            # One group total replaces a slice and full sum for every member.
            total = sum(v for _, v in members if v is not None)
            missing = sum(v is None for _, v in members)
            boundaries = []
            if not missing:
                boundaries.append((parent, total, "complete_sum"))
            if limit is not None:
                for cell, value in members:
                    if missing == int(value is None):
                        boundaries.append((cell, limit - total + (value or 0), "sum_residual"))
                # Expansion round: add equal-split and proportional-split member candidates to eliminate artificial infeasibility.
                if expansion_round > 0 and members and not missing:
                    g = len(members)
                    excess = total - limit
                    equal_delta = (excess + g - 1) // g if excess > 0 else excess // g
                    for cell, val in members:
                        if cell not in expand_set:
                            continue
                        plan = plans[f"{cell[0]}.{cell[2]}"]
                        step = plan["step"] or 1
                        snapped = ((val - equal_delta) // step) * step
                        boundaries.append((cell, snapped, "expansion_equal_split"))
                        if total > 0:
                            prop = int((val * limit) // total)
                            prop_snapped = (prop // step) * step
                            boundaries.append((cell, prop_snapped, "expansion_proportional_split"))
            for cell, value, kind in boundaries:
                if cell not in pool.values:
                    continue
                plan = plans[f"{cell[0]}.{cell[2]}"]
                # Residuals already identify the instance. Store its member list once on the parent.
                provenance = evidence
                if kind == "complete_sum" and not pool.compact:
                    provenance = {**evidence, "members": [cell_record(context, c) for c, _ in members]}
                pool.add(cell, value, {"kind": kind, "anchor": value, **provenance})
                step = plan["step"]
                pool.add_many(cell, (value - step, value, value + step),
                    {"kind": "local_neighborhood", "anchor": value, "step": step, "offsets": [-1, 0, 1], **evidence})
            progress.update(detail=f"constraint={rule['id']} members={len(members)}")

    # Guarantee monotonic expansion: retain previous-round candidates AFTER comparison boundary
    # generation so earlier neighborhoods never re-seed recursive ±step expansion.
    if previous_domains:
        for cell in cells:
            if cell in previous_domains:
                pool.add_many(cell, previous_domains[cell].runtime_values,
                              {"kind": "previous_round_retained", "round": expansion_round - 1})

    # Expansion round: bisect adjacent numeric/datetime candidates for expanded cells.
    if expansion_round > 0 and expand_set:
        for cell in cells_sorted(expand_set & set(pool.values)):
            plan = plans[f"{cell[0]}.{cell[2]}"]
            if plan["dtype"] not in {"integer", "numerical", "datetime"}:
                continue
            step = plan["step"] or 1
            existing = sorted(v for v in pool.values[cell] if isinstance(v, int))
            mids = []
            for a, b in zip(existing, existing[1:]):
                mid = ((a + b) // 2 // step) * step
                if a < mid < b:
                    mids.append(mid)
            if mids:
                pool.add_many(cell, mids, {"kind": "expansion_midpoint", "round": expansion_round})

    # Propagate newly derived finite boundaries through equality relations once.
    pool.merge_equalities(equality, equality_sources, final=True)
    return pool
