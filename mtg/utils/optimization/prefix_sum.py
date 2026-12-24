"""Prefix-sum chain decomposition for additive SUM factors during O6 elimination.

Reduces O(|A|^g) message-table blowup on parent-child SUM groups of fan-out g
to O(g * |A| * |D_S|) pseudo-polynomial dynamic programming with suffix-bound pruning,
producing exact ConditionalMessage and RecoveryStrategy records compatible with O7-O9.
"""
from __future__ import annotations

from fractions import Fraction

from ..core import digest
from ..dependency import col_ref
from .factors import ConditionalMessage, MessageEntry, RecoveryStrategy
from .initialization import _freeze
from .objective import UnaryFactor
from .stages import cell_id, cell_record, cells_sorted, plain


def _satisfies_op(limit, total, op):
    if op == "ge":
        return limit >= total
    if op == "gt":
        return limit > total
    if op == "le":
        return limit <= total
    if op == "lt":
        return limit < total
    return limit == total


def eliminate_prefix_sum_groups(
    context, objective_plan, active, cell_factors, remaining, roots,
    parents, out_degree, ready, current, ranks, domain_sizes, cell_ids,
    owner, messages, strategies, order, tasks, consumption, counters,
    inputs, check, strategy_cache,
):
    """Collapse eligible parent-child SUM factors via exact prefix-sum chain DP.

    Returns stats dict {"groups_eliminated": int, "members_eliminated": int,
    "naive_entries_avoided": int, "actual_entries": int}.
    """
    stats = {"groups_eliminated": 0, "members_eliminated": 0,
             "naive_entries_avoided": 0, "actual_entries": 0}
    repair = context.config["repair"]
    # Optional per-factor observations for the experiment runner. Keep the
    # existing fast path and no event storage for ordinary repair runs.
    events = getattr(context.budget, "prefix_sum_events", None)
    if not cell_factors or not repair.get("enable_prefix_sum", True):
        return stats
    max_states = int(repair.get("max_prefix_states", 5000))
    if max_states <= 0:
        return stats
    max_entries = context.budget.limits["max_message_entries"]

    candidates = [
        f for f in objective_plan.constraint_factors
        if f.rule.get("group") and f.scope[0] in cell_factors
        and f.rule["group"].get("kind", "parent_child") == "parent_child"
        and f.rule["group"].get("agg", "sum") == "sum"
    ]

    for factor in candidates:
        check()
        if factor.factor_id not in active:
            continue
        group = factor.rule["group"]
        op = group.get("op", "ge")
        bindings = {b.alias: b for b in factor.bindings}
        parent_ref = col_ref(factor.rule["expression"]["left"])
        p_alias, p_col = parent_ref.split(".")
        p_binding = bindings[p_alias]
        parent_cell = (p_binding.table, p_binding.primary_key, p_col)
        parent_mutable = parent_cell in remaining

        member_ref = col_ref(factor.rule["expression"]["right"]["arg"])
        m_alias, m_col = member_ref.split(".")
        all_member_cells = [
            (m.table, m.primary_key, m_col)
            for m in factor.members
            if m.alias == m_alias
        ]
        editable_members = [c for c in all_member_cells if c in remaining]
        fixed_member_sum = 0
        has_null_fixed = False
        for c in all_member_cells:
            if c not in remaining:
                v = factor.fixed_values.get(c)
                if v is None:
                    has_null_fixed = True
                    break
                fixed_member_sum += v
        if has_null_fixed or len(editable_members) < 3:
            continue
        # Only collapse when every editable member is private to (UnaryFactor + this SUM factor)
        # and not a root (or all members are non-root leaves).
        private_ok = True
        member_unaries = {}
        for m in editable_members:
            if m in roots or out_degree.get(m, 0) != 0:
                private_ok = False
                break
            f_map = cell_factors.get(m, {})
            if len(f_map) != 2 or factor.factor_id not in f_map:
                private_ok = False
                break
            other_f = next(f for fid, f in f_map.items() if fid != factor.factor_id)
            if not isinstance(other_f, UnaryFactor):
                private_ok = False
                break
            member_unaries[m] = other_f
        if not private_ok:
            continue

        editable_members = list(cells_sorted(editable_members))
        g = len(editable_members)
        boundary = (parent_cell,) if parent_mutable else ()
        parent_vals = objective_plan.domains[parent_cell].runtime_values if parent_mutable else (factor.fixed_values.get(parent_cell),)
        if any(v is None for v in parent_vals):
            continue
        entries_needed = len(parent_vals) * g
        if events is not None:
            event = {"attempted": False, "outcome": "skipped", "reason": "message_entries",
                     "peak_states": 0, "combinations": 0}
            events[factor.factor_id] = event
        if counters["message_entries"] + entries_needed > max_entries:
            continue
        if events is not None:
            event.update(attempted=True, outcome="interrupted", reason="stage_stopped", peak_states=1)
            start_combinations = counters["elimination_combinations"]

        # Precompute unary costs, domains, and suffix min/max bounds for pruning.
        m_domains = [objective_plan.domains[m].runtime_values for m in editable_members]
        m_costs = [
            [member_unaries[m].evaluate({m: v}).cost for v in dom]
            for m, dom in zip(editable_members, m_domains)
        ]
        m_edits = [
            [int(v != current[m]) for v in dom]
            for m, dom in zip(editable_members, m_domains)
        ]
        rem_min = [0] * (g + 1)
        rem_max = [0] * (g + 1)
        for j in range(g - 1, -1, -1):
            rem_min[j] = rem_min[j + 1] + min(m_domains[j])
            rem_max[j] = rem_max[j + 1] + max(m_domains[j])
        l_min, l_max = min(parent_vals), max(parent_vals)

        # Prefix-sum DP: partial_sum -> (cost, edits, ranks_tuple, chosen_values_tuple)
        max_combos = int(context.budget.limits.get("max_elimination_combinations", 1000000))
        dp = {fixed_member_sum: (Fraction(0), 0, (), ())}
        aborted = False
        for j in range(g):
            check()
            dom = m_domains[j]
            costs_j = m_costs[j]
            edits_j = m_edits[j]
            suf_min = rem_min[j + 1]
            suf_max = rem_max[j + 1]
            next_dp = {}
            for partial, (c_prev, e_prev, r_prev, vals_prev) in dp.items():
                for idx_v, (val, c_v, e_v) in enumerate(zip(dom, costs_j, edits_j)):
                    if counters["elimination_combinations"] >= max_combos:
                        aborted = True
                        break
                    counters["elimination_combinations"] += 1
                    s_next = partial + val
                    # Exact suffix bound pruning.
                    if op == "ge" and s_next + suf_min > l_max:
                        continue
                    if op == "gt" and s_next + suf_min >= l_max:
                        continue
                    if op == "le" and s_next + suf_max < l_min:
                        continue
                    if op == "lt" and s_next + suf_max <= l_min:
                        continue
                    if op == "eq" and (s_next + suf_min > l_max or s_next + suf_max < l_min):
                        continue
                    cand = (c_prev + c_v, e_prev + e_v, r_prev + (idx_v,), vals_prev + (val,))
                    prev_best = next_dp.get(s_next)
                    if prev_best is None or cand[:3] < prev_best[:3]:
                        next_dp[s_next] = cand
                if events is not None:
                    event["peak_states"] = max(event["peak_states"], len(next_dp))
                    event["combinations"] = counters["elimination_combinations"] - start_combinations
                if aborted or len(next_dp) > max_states:
                    if events is not None:
                        event.update(outcome="aborted", reason="combinations" if aborted else "states")
                    aborted = True
                    break
            if aborted:
                break
            dp = next_dp
        if aborted:
            counters["prefix_sum_aborted"] = counters.get("prefix_sum_aborted", 0) + 1
            continue

        # Collapse final prefix sums against each parent boundary value.
        best_by_key = {}
        for p_val in parent_vals:
            check()
            key = (p_val,) if parent_mutable else ()
            best = None
            for total_sum, cand in dp.items():
                if _satisfies_op(p_val, total_sum, op):
                    if best is None or cand[:3] < best[:3]:
                        best = cand
            best_by_key[key] = best

        # Compute naive table size that would have been needed without prefix-sum decomposition.
        naive_entries = len(parent_vals)
        for dom in m_domains[1:]:
            naive_entries *= len(dom)

        # Materialize exact per-member messages M_1..M_{g-1} (aux) and combined active message M_g.
        sub_mids = []
        sub_strategies_by_key = {key: [] for key in best_by_key}
        for j in range(g - 1):
            m = editable_members[j]
            u_factor = member_unaries[m]
            mid_j = "M_" + digest({
                "prefix_sum_group": factor.factor_id, "member": cell_ids[m],
                "boundary": [cell_ids[c] for c in boundary],
                "objective_version": objective_plan.objective_version,
                "input_versions": dict(inputs),
            })
            sub_mids.append(mid_j)
            entries_j, strats_j = {}, {}
            for key, best in best_by_key.items():
                if best is None:
                    entries_j[key] = MessageEntry(False, None, 0, None)
                else:
                    v_j = best[3][j]
                    c_j = u_factor.evaluate({m: v_j}).cost
                    e_j = int(v_j != current[m])
                    sid_j = "S_" + digest(plain({"message": mid_j, "boundary": list(key), "value": v_j, "children": ()}))
                    entries_j[key] = MessageEntry(True, c_j, e_j, sid_j)
                    strats_j[sid_j] = RecoveryStrategy(
                        sid_j, mid_j, m, v_j, _freeze(dict(zip(boundary, key))), (),
                        objective_plan.domain_version, objective_plan.objective_version,
                    )
                    strategy_cache[sid_j] = ({m: v_j}, e_j)
                    sub_strategies_by_key[key].append(sid_j)
            msg_j = ConditionalMessage(
                mid_j, m, boundary, _freeze(entries_j),
                frozenset({u_factor.factor_id}), frozenset({m}),
                _freeze({c: objective_plan.domains[c] for c in boundary}),
                objective_plan.domain_version, objective_plan.objective_version,
            )
            messages[mid_j] = msg_j
            strategies.update(strats_j)

        # Final combined message on last member m_{g-1}, carrying all original factors & child strategies.
        last_m = editable_members[-1]
        all_input_ids = sorted([factor.factor_id] + [member_unaries[m].factor_id for m in editable_members])
        identity = {
            "prefix_sum_combined": factor.factor_id,
            "cell": cell_ids[last_m],
            "boundary": [cell_ids[c] for c in boundary],
            "input_factor_ids": all_input_ids,
            "objective_version": objective_plan.objective_version,
            "input_versions": dict(inputs),
        }
        mid_last = "M_" + digest(identity)
        entries_last, strats_last = {}, {}
        for key, best in best_by_key.items():
            if best is None:
                entries_last[key] = MessageEntry(False, None, 0, None)
            else:
                v_last = best[3][-1]
                child_ids = tuple(sub_strategies_by_key[key])
                sid_last = "S_" + digest(plain({"message": mid_last, "boundary": list(key),
                                                "value": v_last, "children": child_ids}))
                entries_last[key] = MessageEntry(True, best[0], best[1], sid_last)
                strats_last[sid_last] = RecoveryStrategy(
                    sid_last, mid_last, last_m, v_last, _freeze(dict(zip(boundary, key))), child_ids,
                    objective_plan.domain_version, objective_plan.objective_version,
                )
                recovered_map = {m: v for m, v in zip(editable_members, best[3])}
                strategy_cache[sid_last] = (recovered_map, best[1])

        msg_last = ConditionalMessage(
            mid_last, last_m, boundary, _freeze(entries_last),
            frozenset(all_input_ids), frozenset(editable_members),
            _freeze({c: objective_plan.domains[c] for c in boundary}),
            objective_plan.domain_version, objective_plan.objective_version,
        )
        messages[mid_last] = msg_last
        strategies.update(strats_last)

        # Update active factors and elimination state.
        del active[factor.factor_id]
        for scoped_cell in factor.scope:
            cell_factors[scoped_cell].pop(factor.factor_id, None)
        for m in editable_members:
            u_fid = member_unaries[m].factor_id
            del active[u_fid]
            cell_factors[m].pop(u_fid, None)
            remaining.remove(m)
            ready.discard(m)
            for p in parents[m]:
                out_degree[p] -= 1
                if p in remaining and p not in roots and out_degree[p] == 0:
                    ready.add(p)
            order.append(m)

        active[mid_last] = msg_last
        for scoped_cell in msg_last.scope:
            cell_factors[scoped_cell][mid_last] = msg_last

        counters["message_entries"] += entries_needed
        tasks.append(_freeze({
            "task_id": "T_" + digest(identity),
            "mode": "prefix_sum_chain",
            "cell": cell_record(context, last_m),
            "eliminated_members": [cell_record(context, m) for m in editable_members],
            "component_id": owner[last_m],
            "boundary": [cell_record(context, c) for c in boundary],
            "estimated_entries": entries_needed,
            "naive_entries_avoided": naive_entries,
            "input_factor_ids": all_input_ids,
            "output_factor_id": mid_last,
            "state": "complete",
        }))
        consumption.append(_freeze({
            "input_factor_ids": all_input_ids,
            "output_factor_id": mid_last,
            "original_factor_ids": sorted(msg_last.original_factor_ids),
        }))
        stats["groups_eliminated"] += 1
        stats["members_eliminated"] += g
        stats["naive_entries_avoided"] += naive_entries
        stats["actual_entries"] += entries_needed
        if events is not None:
            event.update(outcome="eliminated", reason=None, naive_entries=naive_entries,
                         actual_entries=entries_needed)

    return stats
