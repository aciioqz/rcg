"""VLDB evaluation metrics for distribution preservation, candidate completeness, and O6 efficiency.

Provides:
1. Boundary Clumping Rate: fraction of edited inequality/SUM instances pinned onto tight equality boundaries.
2. Cross-Table Difference Distribution Fidelity (1 - KS): preserves real difference distributions (right - left).
3. Artificial Infeasibility Rate: components feasible in continuous domain but infeasible in finite candidates.
4. O6 Elimination Coverage & Message Compression Ratio: quantifies prefix-sum chain decomposition impact.
"""
from __future__ import annotations

from ..dependency import GROUP_TYPES, col_ref
from ..exact_values import NUMERIC_SCALE, runtime_value
from .candidates import strict_delta


def _ks_similarity(sample_a, sample_b) -> float:
    """Return 1 - KS statistic in [0, 1] between two 1D numeric sequences (pure Python, no scipy required)."""
    if not sample_a or not sample_b:
        return 1.0
    a = sorted(sample_a)
    b = sorted(sample_b)
    na, nb = len(a), len(b)
    ia = ib = 0
    max_diff = 0.0
    while ia < na and ib < nb:
        val = a[ia] if a[ia] <= b[ib] else b[ib]
        while ia < na and a[ia] <= val:
            ia += 1
        while ib < nb and b[ib] <= val:
            ib += 1
        diff = abs(ia / na - ib / nb)
        if diff > max_diff:
            max_diff = diff
    return max(0.0, 1.0 - max_diff)


def _resolve_pair_diffs(db, metadata, rule, pk_index, fk_forward):
    """Return list of (anchor_pk, left_rt, right_rt) for a 2-column order/cross_table_order rule."""
    aliases = {b["alias"]: b["table"] for b in rule["bindings"]}
    expr = rule["expression"]
    l_ref, r_ref = col_ref(expr["left"]), col_ref(expr["right"])
    if not l_ref or not r_ref:
        return []
    la, lc = l_ref.split(".")
    ra, rc = r_ref.split(".")
    lt, rt = aliases[la], aliases[ra]
    l_dt = metadata["tables"][lt]["columns"][lc]["sdtype"]
    r_dt = metadata["tables"][rt]["columns"][rc]["sdtype"]
    if l_dt not in {"integer", "numerical", "datetime"} or r_dt not in {"integer", "numerical", "datetime"}:
        return []
    anchor_table = rule["anchor_table"]
    anchor_alias = rule["anchor_alias"]
    rows = []
    for pk, row_idx in pk_index[anchor_table].items():
        bindings = {anchor_alias: (anchor_table, pk)}
        if len(aliases) > 1:
            path = rule["dependency_paths"][0]
            alias_path, edge_ids = path["alias_path"], path["fk_edge_ids"]
            ok = True
            for i in range(len(edge_ids) - 1, -1, -1):
                child_pk = bindings[alias_path[i + 1]][1]
                parent_pk = fk_forward[edge_ids[i]].get(child_pk)
                if parent_pk is None:
                    ok = False
                    break
                p_alias = alias_path[i]
                bindings[p_alias] = (aliases[p_alias], parent_pk)
            if not ok:
                continue
        l_row = db[lt][pk_index[lt][bindings[la][1]]]
        r_row = db[rt][pk_index[rt][bindings[ra][1]]]
        lv = runtime_value(l_row[lc], l_dt)
        rv = runtime_value(r_row[rc], r_dt)
        if lv is not None and rv is not None:
            rows.append((pk, lv, rv))
    return rows


def compute_boundary_clumping_rate(d0_db, repaired_db, metadata, constraints,
                                   pk_index, fk_forward, fk_reverse) -> dict:
    """Measure how often edited inequality/order/SUM instances collapse onto tight equality boundaries."""
    edited_instances = 0
    clumped_instances = 0
    by_rule = {}

    for rule in constraints:
        if rule.get("status") != "accepted":
            continue
        rtype = rule.get("type")
        expr = rule.get("expression") or {}
        op = expr.get("op")
        if rtype in {"order", "cross_table_order"} and op in {"le", "ge", "lt", "gt"}:
            d0_pairs = dict((pk, (lv, rv)) for pk, lv, rv in _resolve_pair_diffs(d0_db, metadata, rule, pk_index, fk_forward))
            rep_pairs = _resolve_pair_diffs(repaired_db, metadata, rule, pk_index, fk_forward)
            aliases = {b["alias"]: b["table"] for b in rule["bindings"]}
            l_ref, r_ref = col_ref(expr["left"]), col_ref(expr["right"])
            l_dt = metadata["tables"][aliases[l_ref.split(".")[0]]]["columns"][l_ref.split(".")[1]]["sdtype"]
            r_dt = metadata["tables"][aliases[r_ref.split(".")[0]]]["columns"][r_ref.split(".")[1]]["sdtype"]
            if op in {"lt", "gt"}:
                min_slack = max(strict_delta(l_dt), strict_delta(r_dt))
            else:
                min_slack = 0
            r_edited = r_clumped = 0
            for pk, lv, rv in rep_pairs:
                orig = d0_pairs.get(pk)
                if orig is None or orig == (lv, rv):
                    continue
                r_edited += 1
                if abs(rv - lv) <= min_slack:
                    r_clumped += 1
            edited_instances += r_edited
            clumped_instances += r_clumped
            by_rule[rule["id"]] = {
                "edited": r_edited, "clumped": r_clumped,
                "rate": (r_clumped / r_edited) if r_edited else 0.0,
            }
        elif rtype in GROUP_TYPES and rule.get("group", {}).get("agg", "sum") == "sum" and op in {"le", "ge", "lt", "gt"}:
            group = rule["group"]
            aliases = {b["alias"]: b["table"] for b in rule["bindings"]}
            if group.get("kind") == "cross_sibling":
                p_tbl = aliases[group["parent_alias"]]
                l_tbl, r_tbl = aliases[group["left_alias"]], aliases[group["right_alias"]]
                l_col = col_ref(expr["left"]["arg"]).split(".")[1]
                r_col = col_ref(expr["right"]["arg"]).split(".")[1]
                l_dt = metadata["tables"][l_tbl]["columns"][l_col]["sdtype"]
                r_dt = metadata["tables"][r_tbl]["columns"][r_col]["sdtype"]
                min_slack = max(strict_delta(l_dt), strict_delta(r_dt)) if op in {"lt", "gt"} else 0
                r_edited = r_clumped = 0
                for p_pk in pk_index[p_tbl]:
                    l_pks = fk_reverse[group["left_fk_edge_id"]][p_pk]
                    r_pks = fk_reverse[group["right_fk_edge_id"]][p_pk]
                    l0 = [runtime_value(d0_db[l_tbl][pk_index[l_tbl][k]][l_col], l_dt) for k in l_pks]
                    l1 = [runtime_value(repaired_db[l_tbl][pk_index[l_tbl][k]][l_col], l_dt) for k in l_pks]
                    r0 = [runtime_value(d0_db[r_tbl][pk_index[r_tbl][k]][r_col], r_dt) for k in r_pks]
                    r1 = [runtime_value(repaired_db[r_tbl][pk_index[r_tbl][k]][r_col], r_dt) for k in r_pks]
                    if l0 == l1 and r0 == r1:
                        continue
                    if any(v is None for v in l1) or any(v is None for v in r1):
                        continue
                    r_edited += 1
                    if abs(sum(l1) - sum(r1)) <= min_slack:
                        r_clumped += 1
                edited_instances += r_edited
                clumped_instances += r_clumped
                by_rule[rule["id"]] = {
                    "edited": r_edited, "clumped": r_clumped,
                    "rate": (r_clumped / r_edited) if r_edited else 0.0,
                }
                continue
            p_tbl = aliases[group["parent_alias"]]
            m_tbl = aliases[group["member_alias"]]
            p_col = col_ref(expr["left"]).split(".")[1]
            m_col = col_ref(expr["right"]["arg"]).split(".")[1]
            p_dt = metadata["tables"][p_tbl]["columns"][p_col]["sdtype"]
            m_dt = metadata["tables"][m_tbl]["columns"][m_col]["sdtype"]
            min_slack = max(strict_delta(p_dt), strict_delta(m_dt)) if op in {"lt", "gt"} else 0
            r_edited = r_clumped = 0
            for p_pk, p_idx in pk_index[p_tbl].items():
                m_pks = fk_reverse[group["fk_edge_id"]][p_pk]
                p0 = runtime_value(d0_db[p_tbl][p_idx][p_col], p_dt)
                p1 = runtime_value(repaired_db[p_tbl][p_idx][p_col], p_dt)
                m0 = [runtime_value(d0_db[m_tbl][pk_index[m_tbl][k]][m_col], m_dt) for k in m_pks]
                m1 = [runtime_value(repaired_db[m_tbl][pk_index[m_tbl][k]][m_col], m_dt) for k in m_pks]
                if p0 == p1 and m0 == m1:
                    continue
                if p1 is None or any(v is None for v in m1):
                    continue
                r_edited += 1
                if abs(sum(m1) - p1) <= min_slack:
                    r_clumped += 1
            edited_instances += r_edited
            clumped_instances += r_clumped
            by_rule[rule["id"]] = {
                "edited": r_edited, "clumped": r_clumped,
                "rate": (r_clumped / r_edited) if r_edited else 0.0,
            }

    return {
        "edited_inequality_instances": edited_instances,
        "clumped_instances": clumped_instances,
        "boundary_clumping_rate": (clumped_instances / edited_instances) if edited_instances else 0.0,
        "by_rule": by_rule,
    }


def compute_cross_table_diff_fidelity(reference_db, repaired_db, metadata, constraints,
                                      ref_pk_index, ref_fk_forward,
                                      rep_pk_index, rep_fk_forward, *,
                                      cross_table_only=True) -> dict:
    """Compute mean (1 - KS) similarity of (right - left) difference distributions for order rules."""
    allowed_types = {"cross_table_order"} if cross_table_only else {"order", "cross_table_order"}
    scores = {}
    sample_counts = {}
    for rule in constraints:
        if rule.get("status") != "accepted" or rule.get("type") not in allowed_types:
            continue
        ref_diffs = [rv - lv for _, lv, rv in _resolve_pair_diffs(reference_db, metadata, rule, ref_pk_index, ref_fk_forward)]
        rep_diffs = [rv - lv for _, lv, rv in _resolve_pair_diffs(repaired_db, metadata, rule, rep_pk_index, rep_fk_forward)]
        sample_counts[rule["id"]] = {"ref": len(ref_diffs), "rep": len(rep_diffs)}
        if ref_diffs and rep_diffs:
            scores[rule["id"]] = _ks_similarity(ref_diffs, rep_diffs)
    mean_score = (sum(scores.values()) / len(scores)) if scores else None
    return {"mean_diff_fidelity": mean_score, "by_rule": scores, "sample_counts": sample_counts}


def compute_artificial_infeasibility_rate(milp_feasible_flags, cacr_statuses) -> dict:
    """Fraction of components feasible in continuous domain that failed due to candidate domain limits.

    Accepts either equal-length sequences or dicts keyed by component/task ID.
    """
    if isinstance(milp_feasible_flags, dict) and isinstance(cacr_statuses, dict):
        common_keys = sorted(set(milp_feasible_flags) & set(cacr_statuses))
        pairs = [(bool(milp_feasible_flags[k]), cacr_statuses[k]) for k in common_keys]
    else:
        flags = list(milp_feasible_flags)
        statuses = list(cacr_statuses)
        if len(flags) != len(statuses):
            raise ValueError(
                f"Mismatched lengths for artificial infeasibility rate: "
                f"{len(flags)} baseline flags vs {len(statuses)} CACR statuses"
            )
        pairs = [(bool(f), s) for f, s in zip(flags, statuses)]
    total_feasible = sum(1 for f, _ in pairs if f)
    artificial = sum(1 for f, status in pairs if f and status == "infeasible_candidate_domain")
    return {
        "continuous_feasible_count": total_feasible,
        "artificial_infeasible_count": artificial,
        "artificial_infeasibility_rate": (artificial / total_feasible) if total_feasible else 0.0,
    }


def compute_o6_elimination_metrics(message_plan) -> dict:
    """Summarize O6 elimination coverage and prefix-sum message compression ratio."""
    total_closure = len(message_plan.objective_plan.domains)
    eliminated = len(message_plan.elimination_order)
    usage = dict(message_plan.budget_usage)
    naive = int(usage.get("prefix_sum_naive_entries_avoided", 0))
    actual = int(usage.get("prefix_sum_actual_entries", 0))
    total_sum_groups = sum(
        1 for f in message_plan.objective_plan.constraint_factors
        if f.rule.get("group") and f.rule["group"].get("agg", "sum") == "sum"
    )
    elim_groups = int(usage.get("prefix_sum_groups_eliminated", 0))
    return {
        "closure_cells": total_closure,
        "o6_eliminated_cells": eliminated,
        "o6_remaining_cells": len(message_plan.remaining_variables),
        "o6_elimination_coverage": (eliminated / total_closure) if total_closure else 1.0,
        "total_sum_groups": total_sum_groups,
        "prefix_sum_groups_eliminated": elim_groups,
        "prefix_sum_group_coverage": (elim_groups / total_sum_groups) if total_sum_groups else 0.0,
        "prefix_sum_aborted": int(usage.get("prefix_sum_aborted", 0)),
        "prefix_sum_members_eliminated": int(usage.get("prefix_sum_members_eliminated", 0)),
        "prefix_sum_naive_entries_avoided": naive,
        "prefix_sum_actual_entries": actual,
        "prefix_sum_compression_ratio": (naive / actual) if actual > 0 else 1.0,
    }
