"""O6: bounded exact single-cell elimination with complete joint factors."""
from collections import defaultdict
import heapq
import time
from dataclasses import dataclass, replace
from itertools import product

from ..core import PipelineError, digest, require
from ..exact_values import runtime_value
from .factors import (ConditionalMessage, MessageEntry, RecoveryStrategy, check_coverage,
                      check_sources, eliminated, origins, recover_strategies, sum_factors, validate_artifact)
from .initialization import _freeze
from .order_solver import is_order_factor
from .prefix_sum import eliminate_prefix_sum_groups
from .progress import status
from .solving import small_candidate_product
from .stages import (COMPACT_STAGE_CELL_LIMIT, cell_id, cell_record, cell_records, cells_sorted,
                     current_value, plain, plain_equal, stream_digest, value_records, write_stage)


@dataclass(frozen=True)
class MessagePlan:
    objective_plan: object
    root_variables: frozenset
    tasks: tuple
    elimination_order: tuple
    messages: object
    strategies: object
    remaining_variables: frozenset
    active_factors: tuple
    consumption: tuple
    stop_reasons: tuple
    budget_usage: object
    exact: bool
    elimination_complete: bool
    input_versions: object
    upstream_digest: str
    output_digest: str
    stage_artifact: object


class _LocalStop(Exception):
    pass


def message_payload(context, plan):
    if len(plan.objective_plan.domains) > COMPACT_STAGE_CELL_LIMIT:
        message_digest = stream_digest((
            f"roots:{len(plan.root_variables)}",
            *(f"E|{cell_id(c)}" for c in plan.elimination_order),
            *(f"M|{m.factor_id}|{cell_id(m.cell)}|{len(m.scope)}|{len(m.entries)}" for m in plan.messages.values()),
            *(f"R|{cell_id(c)}" for c in cells_sorted(plan.remaining_variables)),
            *(f"A|{f.factor_id}|{len(f.scope)}" for f in plan.active_factors),
        ))
        return plain({
            "compact": True,
            "root_variable_count": len(plan.root_variables),
            "task_count": len(plan.tasks),
            "eliminated_count": len(plan.elimination_order),
            "message_count": len(plan.messages),
            "strategy_count": len(plan.strategies),
            "remaining_variable_count": len(plan.remaining_variables),
            "active_factor_count": len(plan.active_factors),
            "message_digest": message_digest,
            "consumption": plan.consumption,
            "stop_reasons": plan.stop_reasons,
            "budget_usage": plan.budget_usage,
            "exact": plan.exact,
            "elimination_complete": plan.elimination_complete,
        })
    return plain({"root_variables": cell_records(context, plan.root_variables), "tasks": plan.tasks,
        "elimination_order": [cell_record(context, cell) for cell in plan.elimination_order],
        "messages": [{"factor_id": m.factor_id, "cell": cell_record(context, m.cell),
            "scope": cell_records(context, m.scope), "original_factor_ids": sorted(m.original_factor_ids),
            "eliminated_cells": cell_records(context, m.eliminated_cells),
            "domain_version": m.domain_version, "objective_version": m.objective_version,
            "entries": [{"boundary_values": list(key), "state": "feasible" if row.feasible else "infeasible",
                "cost": row.cost, "changed_cells": row.changed_cells, "strategy_id": row.strategy_id}
                for key, row in m.entries.items()]} for m in plan.messages.values()],
        "strategies": [{"strategy_id": s.strategy_id, "message_id": s.message_id,
            "cell": cell_record(context, s.cell), "value": s.value, "boundary": value_records(context, s.boundary),
            "child_strategy_ids": s.child_strategy_ids, "domain_version": s.domain_version,
            "objective_version": s.objective_version} for s in plan.strategies.values()],
        "remaining_variables": cell_records(context, plan.remaining_variables),
        "active_factors": [{"factor_id": f.factor_id, "scope": cell_records(context, f.scope),
            "original_factor_ids": sorted(origins(f)), "eliminated_cells": cell_records(context, eliminated(f))}
            for f in plan.active_factors], "consumption": plan.consumption, "stop_reasons": plan.stop_reasons,
        "budget_usage": plan.budget_usage, "exact": plan.exact, "elimination_complete": plan.elimination_complete})


def validate_message_plan(context, plan):
    check_sources(context, plan.objective_plan)
    validate_message_evidence(context, plan)


def validate_message_evidence(context, plan):
    """Check exact messages and ownership without comparing the applied candidate."""
    validate_artifact(plan.stage_artifact, plan.output_digest, "O6")
    require(plan.exact and plan.upstream_digest == plan.objective_plan.output_digest and
            dict(plan.input_versions) == dict(plan.objective_plan.input_versions) and
            plain_equal(message_payload(context, plan), plan.stage_artifact["payload"]),
            "optimization_message_identity", "O6 object/artifact chain mismatch", "blocked_input")
    check_coverage(plan.objective_plan, plan.active_factors, plan.remaining_variables, plan.elimination_order)
    consumed = set()
    for record in plan.consumption:
        for fid in record["input_factor_ids"]:
            require(fid not in consumed, "optimization_factor_consumption", "Factor consumed more than once", "blocked_input")
            consumed.add(fid)
    for message in plan.messages.values():
        size = 1
        for cell in message.scope:
            size *= len(plan.objective_plan.domains[cell].runtime_values)
        require(len(message.entries) == size and message.domain_version == plan.objective_plan.domain_version and
                message.objective_version == plan.objective_plan.objective_version,
                "optimization_message_incomplete", "Incomplete/stale exact message", "blocked_input")
        for key, entry in message.entries.items():
            context.budget.check()
            require(len(key) == len(message.scope) and all(message.domains[c].contains(v) for c, v in zip(message.scope, key)),
                    "optimization_message_incomplete", "Invalid message boundary", "blocked_input")
            require((entry.feasible and entry.cost is not None and entry.cost >= 0 and entry.strategy_id in plan.strategies) or
                    (not entry.feasible and entry.cost is None and entry.strategy_id is None),
                    "optimization_message_state", "Invalid feasible/infeasible message state", "blocked_input")


def _deferred_cells(context, objective):
    """Keep order components intact so O7 can see the original inequalities."""
    if context.config["repair"]["solver"] != "auto":
        return set()
    limit = context.budget.limits["max_component_cells"]
    # O4 assigns every factor to one component. One cell marks the entire
    # component as mixed, without indexing all factor IDs a second time.
    mixed = {f.scope[0] for f in objective.constraint_factors if not is_order_factor(f)}
    deferred = set()
    for component in objective.components.components:
        cells = component.mutable_cells
        if len(cells) > limit or (cells.isdisjoint(mixed) and not small_candidate_product(cells, objective.domains)):
            deferred.update(cells)
    return deferred


def build_conditional_messages(context, objective_plan) -> MessagePlan:
    preparation_started = time.monotonic()
    inputs, upstream = objective_plan.input_versions, objective_plan.output_digest
    tasks, consumption, stops, order = [], [], [], []
    messages, strategies = {}, {}
    active = {f.factor_id: f for f in (*objective_plan.unary_factors, *objective_plan.constraint_factors)}
    remaining, roots = set(objective_plan.domains), frozenset()
    counters = context.budget.counters
    counters.setdefault("message_entries", 0)
    counters.setdefault("elimination_combinations", 0)

    def check():
        context.budget.check()
        if time.monotonic() >= deadline:
            raise _LocalStop()

    try:
        check_sources(context, objective_plan)
        edges = {(e.source, e.target) for e in objective_plan.components.cell_graph.edges
                 if e.source in remaining and e.target in remaining}
        root_set = set(remaining - {target for _, target in edges})
        # Ensure every component retains at least one root even if all its edges form a cycle.
        for component in objective_plan.components.components:
            if component.mutable_cells.isdisjoint(root_set):
                root_set.add(cells_sorted(component.mutable_cells)[0])
        roots = frozenset(root_set)
        deferred = _deferred_cells(context, objective_plan)
        retained = roots | deferred
        if deferred:
            stops.append({"reason": "structured_elimination", "cells": len(deferred)})
        # A component made entirely of retained cells needs no ranks, local
        # adjacency or factor index. Its complete factors remain in active.
        owner = {cell: component.component_id for component in objective_plan.components.components
                 if not component.mutable_cells <= retained for cell in component.mutable_cells}
        scheduled = owner.keys()
        current = {cell: runtime_value(current_value(context, cell), objective_plan.domains[cell].dtype) for cell in scheduled}
        ranks = {cell: {value: i for i, value in enumerate(objective_plan.domains[cell].runtime_values)}
                 for cell in scheduled}
        domain_sizes = {cell: len(objective_plan.domains[cell].runtime_values) for cell in scheduled}
        cell_ids = {cell: cell_id(cell) for cell in scheduled}
        check_coverage(objective_plan, tuple(active.values()), remaining, order)
        parents = defaultdict(set)
        out_degree = dict.fromkeys(scheduled, 0)
        for source, target in edges:
            if source not in scheduled:
                continue
            parents[target].add(source)
            out_degree[source] += 1
        cell_factors = {cell: {} for cell in scheduled}
        for factor in active.values():
            if factor.scope[0] not in scheduled:
                continue
            for scoped_cell in factor.scope:
                cell_factors[scoped_cell][factor.factor_id] = factor
        ready = {cell for cell in remaining - retained if out_degree[cell] == 0}
        max_entries = context.budget.limits["max_message_entries"]
        heap_cap = max_entries + 1
        heap_versions = defaultdict(int)
        ready_heap = []

        def estimate_cell(cell, limit):
            factors = tuple(cell_factors[cell].values())
            boundary_cells = set()
            for factor in factors:
                boundary_cells.update(factor.scope)
            boundary_cells.discard(cell)
            boundary = cells_sorted(boundary_cells)
            n = 1
            for other in boundary:
                n *= domain_sizes[other]
                if n > limit:
                    break
            return factors, boundary, n, n * domain_sizes[cell]

        def push_ready(cell):
            factors, boundary, n, work = estimate_cell(cell, heap_cap)
            heap_versions[cell] += 1
            heapq.heappush(ready_heap, (n, cell_ids[cell], heap_versions[cell], cell, boundary, factors, work))

        # Cache (recovered_dict, edits_count) per strategy_id to avoid recursive forest recovery in O6 inner loop.
        strategy_cache = {}
        timed_out = False
        prefix_stats = {"groups_eliminated": 0, "members_eliminated": 0,
                        "naive_entries_avoided": 0, "actual_entries": 0, "aborted": 0}
        # Validation and building indexes consume the run budget, not the
        # local budget for constructing exact messages.
        context.budget.check()
        started = time.monotonic()
        deadline = started + context.budget.limits["elimination_timeout_seconds"]
        try:
            # Phase 1: exact prefix-sum chain decomposition on eligible parent-child SUM factors.
            prefix_stats = eliminate_prefix_sum_groups(
                context, objective_plan, active, cell_factors, remaining, retained,
                parents, out_degree, ready, current, ranks, domain_sizes, cell_ids,
                owner, messages, strategies, order, tasks, consumption, counters,
                inputs, check, strategy_cache,
            )
            for idx, cell in enumerate(ready):
                if (idx & 63) == 0:
                    check()
                push_ready(cell)
        except _LocalStop:
            stops.append({"reason": "elimination_timeout"})
            timed_out = True

        while not timed_out and len(remaining) > len(retained):
            try:
                check()
            except _LocalStop:
                stops.append({"reason": "elimination_timeout"})
                break
            slots = max_entries - counters["message_entries"]
            work_left = context.budget.limits["max_elimination_combinations"] - counters["elimination_combinations"]
            # Cycle fallback: when no DAG leaf is ready, degrade to Min-Degree (smallest boundary) selection.
            if not ready:
                cyclic_candidates = cells_sorted(remaining - retained)
                for c in cyclic_candidates:
                    ready.add(c)
                    push_ready(c)
            chosen = None
            while ready_heap:
                n, cid, version, cell, boundary, factors, work = ready_heap[0]
                if cell not in ready or version != heap_versions[cell]:
                    heapq.heappop(ready_heap)
                    continue
                if n > slots:
                    break
                heapq.heappop(ready_heap)
                if work <= work_left:
                    record = {"cell": cell_record(context, cell), "component_id": owner[cell],
                              "estimated_entries": n, "estimated_combinations": work, "estimate_capped": False}
                    chosen = (n, cid, cell, boundary, factors, record)
                    break
            if chosen is None:
                oversized = []
                try:
                    for idx, cell in enumerate(cells_sorted(ready)):
                        if (idx & 63) == 0:
                            check()
                        _, _, est_n, est_work = estimate_cell(cell, slots)
                        rec = {"cell": cell_record(context, cell), "component_id": owner[cell],
                               "estimated_entries": est_n, "estimated_combinations": est_work,
                               "estimate_capped": est_n > slots}
                        oversized.append({**rec, "reason": "message_entries_limit" if est_n > slots else "elimination_work_limit"})
                except _LocalStop:
                    stops.append({"reason": "elimination_timeout"})
                    break
                stops.extend(oversized)
                break
            n, _, cell, boundary, factors, record = chosen
            identity = {"cell": cell_ids[cell], "boundary": [cell_ids[c] for c in boundary],
                "input_factor_ids": sorted(f.factor_id for f in factors), "objective_version": objective_plan.objective_version,
                "input_versions": dict(inputs)}
            mid = "M_" + digest(identity)
            task = {**record, "task_id": "T_" + digest(identity), "boundary": cell_records(context, boundary),
                    "input_factor_ids": identity["input_factor_ids"], "output_factor_id": mid}
            local_entries, local_strategies = {}, {}
            msg_factors = [f for f in factors if isinstance(f, ConditionalMessage)]
            try:
                for values in product(*(objective_plan.domains[c].runtime_values for c in boundary)):
                    assignment, best = dict(zip(boundary, values)), None
                    for value in objective_plan.domains[cell].runtime_values:
                        check()
                        counters["elimination_combinations"] += 1
                        assignment[cell] = value
                        cost = sum_factors(factors, assignment, check)
                        if cost is None:
                            continue
                        child_ids = tuple(f.entry(assignment).strategy_id for f in msg_factors)
                        recovered = {cell: value}
                        edits = int(value != current[cell])
                        for cid_s in child_ids:
                            cached_rec, cached_edits = strategy_cache[cid_s]
                            recovered.update(cached_rec)
                            edits += cached_edits
                        rank = (cost, edits, tuple(ranks[c][recovered[c]] for c in cells_sorted(recovered)))
                        if best is None or rank < best[0]:
                            best = (rank, value, child_ids, recovered)
                    assignment.pop(cell, None)
                    if best is None:
                        local_entries[values] = MessageEntry(False, None, 0, None)
                    else:
                        rank, value, child_ids, recovered = best
                        sid = "S_" + digest(plain({"message": mid, "boundary": list(values), "value": value, "children": child_ids}))
                        local_entries[values] = MessageEntry(True, rank[0], rank[1], sid)
                        local_strategies[sid] = RecoveryStrategy(sid, mid, cell, value, _freeze(dict(assignment)), child_ids,
                            objective_plan.domain_version, objective_plan.objective_version)
                        strategy_cache[sid] = (recovered, rank[1])
                check()
            except _LocalStop:
                tasks.append(_freeze({**task, "state": "interrupted", "reason": "elimination_timeout"}))
                stops.append({"reason": "elimination_timeout", "cell": cell_record(context, cell)})
                break
            except PipelineError as exc:
                tasks.append(_freeze({**task, "state": "interrupted", "reason": exc.code}))
                raise
            message = ConditionalMessage(mid, cell, boundary, _freeze(local_entries),
                frozenset().union(*(origins(f) for f in factors)),
                frozenset({cell}).union(*(eliminated(f) for f in factors)),
                _freeze({c: objective_plan.domains[c] for c in boundary}), objective_plan.domain_version, objective_plan.objective_version)
            for factor in factors:
                del active[factor.factor_id]
                for scoped_cell in factor.scope:
                    cell_factors[scoped_cell].pop(factor.factor_id, None)
            active[mid] = message
            for scoped_cell in message.scope:
                cell_factors[scoped_cell][mid] = message
            messages[mid] = message
            strategies.update(local_strategies)
            remaining.remove(cell)
            ready.discard(cell)
            to_update = {other for other in boundary if other in ready}
            for parent in parents[cell]:
                out_degree[parent] -= 1
                if parent in remaining and parent not in retained and out_degree[parent] == 0:
                    ready.add(parent)
                    to_update.add(parent)
            for other in to_update:
                push_ready(other)
            order.append(cell)
            counters["message_entries"] += n
            tasks.append(_freeze({**task, "state": "complete"}))
            consumption.append(_freeze({"input_factor_ids": identity["input_factor_ids"], "output_factor_id": mid,
                                        "original_factor_ids": sorted(message.original_factor_ids)}))
        elapsed = time.monotonic() - started
        check_coverage(objective_plan, tuple(active.values()), remaining, order)
        reasons = ",".join(sorted({record["reason"] for record in stops})) or "none"
        status(context, f"Eliminated {len(order)} cells, deferred={len(deferred)} residual={len(remaining)} "
               f"preparation={started-preparation_started:.3f}s elimination={elapsed:.3f}s stops={reasons}", stage="O6")
        usage = _freeze({
            **counters,
            "preparation_seconds": started - preparation_started,
            "elimination_seconds": elapsed,
            "prefix_sum_groups_eliminated": prefix_stats["groups_eliminated"],
            "prefix_sum_members_eliminated": prefix_stats["members_eliminated"],
            "prefix_sum_naive_entries_avoided": prefix_stats["naive_entries_avoided"],
            "prefix_sum_actual_entries": prefix_stats["actual_entries"],
        })
        plan = MessagePlan(objective_plan, roots, tuple(tasks), tuple(order), _freeze(messages), _freeze(strategies),
            frozenset(remaining), tuple(active.values()), tuple(consumption), _freeze(stops), usage, True,
            remaining == set(roots), inputs, upstream, "", None)
        artifact = write_stage(context, "O6", message_payload(context, plan), inputs, upstream)
        return replace(plan, output_digest=artifact["output_digest"], stage_artifact=artifact)
    except PipelineError as exc:
        failed = MessagePlan(objective_plan, roots, tuple(tasks), tuple(order), _freeze(messages), _freeze(strategies),
            frozenset(remaining), tuple(active.values()), tuple(consumption),
            _freeze([*stops, {"reason": exc.code}]), _freeze(dict(counters)), True, False, inputs, upstream, "", None)
        write_stage(context, "O6", message_payload(context, failed), inputs, upstream, failure=exc)
        raise
    except (KeyError, TypeError, ValueError, OSError) as exc:
        error = PipelineError("blocked_input", "optimization_elimination", str(exc))
        write_stage(context, "O6", {"tasks": tasks}, inputs, upstream, failure=error)
        raise error from exc
