"""Schema-join-graph-aware bounded relational sampling and compact LLM evidence views."""
from __future__ import annotations

import heapq
import json
import math
import random
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone

from .core import PipelineError, finite_number, require
from .data import ORIGIN, ROW_ID
from .exact_values import NUMERIC_SCALE, runtime_value, scaled_number
from .single_scm import key_columns

ROLE_PRIORITY = {"anchor": 3, "linked": 2, "supplemental": 1}


class JoinIndex:
    """Lazy per-(table, columns) hash index and train column profile cache."""

    def __init__(self, db):
        self.db = db
        self._indices = {}
        self._profiles = {}

    def lookup_map(self, table, cols):
        cols = tuple(cols)
        key = (table, cols)
        mapping = self._indices.get(key)
        if mapping is None:
            mapping = defaultdict(list)
            for row in self.db[table]:
                value = tuple(row[c] for c in cols)
                if None not in value:
                    mapping[value].append(row)
            self._indices[key] = mapping
        return mapping

    def table_profile(self, table, metadata):
        cached = self._profiles.get(table)
        if cached is not None:
            return cached
        rows = self.db[table]
        spec = metadata["tables"][table]
        keys = key_columns(metadata, table)
        columns_profile = {}
        for col, col_spec in spec["columns"].items():
            if col in keys:
                continue
            sdtype = col_spec["sdtype"]
            non_null = [r[col] for r in rows if r[col] is not None]
            null_count = len(rows) - len(non_null)
            entry = {"sdtype": sdtype, "null_count": null_count, "distinct_count": len(set(non_null))}
            if non_null:
                if sdtype in {"integer", "numerical", "datetime"}:
                    entry["min"] = min(non_null, key=lambda v: _sort_key(v, sdtype))
                    entry["max"] = max(non_null, key=lambda v: _sort_key(v, sdtype))
                    if entry["distinct_count"] <= 20:
                        entry["distinct_values"] = sorted(set(non_null), key=lambda v: _sort_key(v, sdtype))
                elif entry["distinct_count"] <= 50:
                    entry["distinct_values"] = sorted(set(non_null), key=str)
                else:
                    entry["top_values"] = [val for val, _ in Counter(non_null).most_common(10)]
            columns_profile[col] = entry
        profile = {
            "row_count": len(rows),
            "profile_scope": "train_observed_evidence_not_proof",
            "columns": columns_profile,
        }
        self._profiles[table] = profile
        return profile


def _sort_key(value, sdtype):
    if sdtype in {"integer", "numerical"}:
        return float(value)
    if sdtype == "datetime":
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed
        except ValueError:
            return str(value)
    return str(value)


def _numeric_business_columns(metadata, table):
    keys = key_columns(metadata, table)
    return [col for col, spec in metadata["tables"][table]["columns"].items()
            if spec["sdtype"] in {"integer", "numerical"} and col not in keys]


def _scope_alias_edges(scope, join_graph):
    """Build directed alias adjacency strictly from scope['joins'], oriented by metadata FKs."""
    aliases = {b["alias"]: b["table"] for b in scope["bindings"]}
    grouped = {}
    for join in scope.get("joins", []):
        a, ac = join["left"].split(".")
        b, bc = join["right"].split(".")
        if a > b:
            a, ac, b, bc = b, bc, a, ac
        grouped.setdefault((a, b), []).append((ac, bc))

    adjacency = {alias: [] for alias in aliases}
    for (a, b), pairs in grouped.items():
        a_cols = tuple(x[0] for x in pairs)
        b_cols = tuple(x[1] for x in pairs)
        actual_ab = set(pairs)
        actual_ba = {(bc, ac) for ac, bc in pairs}
        matched_fk = None
        for edge in join_graph["edges"]:
            if aliases[a] == edge["child"] and aliases[b] == edge["parent"]:
                if actual_ab == set(zip(edge["child_columns"], edge["parent_columns"])):
                    matched_fk = ("a_to_b", edge)
                    break
            if aliases[b] == edge["child"] and aliases[a] == edge["parent"]:
                if actual_ba == set(zip(edge["child_columns"], edge["parent_columns"])):
                    matched_fk = ("b_to_a", edge)
                    break
        if matched_fk is not None:
            direction, fk_edge = matched_fk
            if direction == "a_to_b":
                adjacency[a].append({
                    "src": a, "dest": b, "src_cols": a_cols, "dest_cols": b_cols,
                    "cardinality": "n_to_1", "fk": fk_edge})
                adjacency[b].append({
                    "src": b, "dest": a, "src_cols": b_cols, "dest_cols": a_cols,
                    "cardinality": "1_to_n", "fk": fk_edge})
            else:
                adjacency[b].append({
                    "src": b, "dest": a, "src_cols": b_cols, "dest_cols": a_cols,
                    "cardinality": "n_to_1", "fk": fk_edge})
                adjacency[a].append({
                    "src": a, "dest": b, "src_cols": a_cols, "dest_cols": b_cols,
                    "cardinality": "1_to_n", "fk": fk_edge})
        else:
            adjacency[a].append({
                "src": a, "dest": b, "src_cols": a_cols, "dest_cols": b_cols,
                "cardinality": "m_to_n", "fk": None})
            adjacency[b].append({
                "src": b, "dest": a, "src_cols": b_cols, "dest_cols": a_cols,
                "cardinality": "m_to_n", "fk": None})
    return adjacency


def _boundary_rows(rows, metadata, table, limit):
    """Select boundary/extreme rows (min, max, low-cardinality categories, NULLs) up to limit."""
    if not rows or limit <= 0:
        return []
    keys = key_columns(metadata, table)
    spec = metadata["tables"][table]["columns"]
    picked = []
    seen = set()

    def add(row):
        rid = row[ROW_ID]
        if rid not in seen and len(picked) < limit:
            seen.add(rid)
            picked.append(row)

    for col, col_spec in spec.items():
        if col in keys or len(picked) >= limit:
            continue
        sdtype = col_spec["sdtype"]
        non_null = [r for r in rows if r[col] is not None]
        if sdtype in {"integer", "numerical", "datetime"} and non_null:
            add(min(non_null, key=lambda r: _sort_key(r[col], sdtype)))
            add(max(non_null, key=lambda r: _sort_key(r[col], sdtype)))
        elif sdtype in {"categorical", "boolean"} and non_null:
            by_val = {}
            for r in non_null:
                by_val.setdefault(r[col], r)
                if len(by_val) > 20:
                    break
            if len(by_val) <= 20:
                for val in sorted(by_val, key=str):
                    add(by_val[val])
        null_row = next((r for r in rows if r[col] is None), None)
        if null_row is not None:
            add(null_row)
    return picked


def _sample_anchor_rows(db, metadata, anchor_table, anchor_alias, alias_edges, aliases, join_index, target, rng):
    rows = db[anchor_table]
    if len(rows) <= target:
        return list(rows)
    outgoing_n1 = [e for e in alias_edges[anchor_alias] if e["cardinality"] == "n_to_1"]
    outgoing_any = alias_edges[anchor_alias]
    if outgoing_n1:
        lookup_pairs = [(e["src_cols"], join_index.lookup_map(aliases[e["dest"]], e["dest_cols"]))
                        for e in outgoing_n1]
        join_valid, unmatched = [], []
        for r in rows:
            ok = True
            for src_cols, mapping in lookup_pairs:
                key = tuple(r[c] for c in src_cols)
                if None in key or key not in mapping:
                    ok = False
                    break
            (join_valid if ok else unmatched).append(r)
    elif outgoing_any:
        lookup_pairs = [(e["src_cols"], join_index.lookup_map(aliases[e["dest"]], e["dest_cols"]))
                        for e in outgoing_any]
        join_valid, unmatched = [], []
        for r in rows:
            matched = any(
                None not in (key := tuple(r[c] for c in src_cols)) and key in mapping
                for src_cols, mapping in lookup_pairs
            )
            (join_valid if matched else unmatched).append(r)
    else:
        join_valid, unmatched = list(rows), []

    pool = join_valid if join_valid else rows
    boundary_cap = min(target, max(2, target // 2))
    selected = _boundary_rows(pool, metadata, anchor_table, boundary_cap)
    selected_ids = {r[ROW_ID] for r in selected}

    rem_valid = [r for r in join_valid if r[ROW_ID] not in selected_ids]
    rem_unmatched = [r for r in unmatched if r[ROW_ID] not in selected_ids]
    need = target - len(selected)
    if need > 0 and rem_unmatched and rem_valid:
        unmatched_quota = min(max(1, target // 10), len(rem_unmatched), need)
        valid_quota = min(len(rem_valid), need - unmatched_quota)
        selected.extend(rng.sample(rem_valid, valid_quota))
        need = target - len(selected)
        if need > 0:
            selected.extend(rng.sample(rem_unmatched, min(need, len(rem_unmatched))))
    elif need > 0:
        combined = rem_valid + rem_unmatched
        selected.extend(rng.sample(combined, min(need, len(combined))))
    return selected


def _direct_group_sum_edge(scope, alias_edges, aliases, metadata):
    if len(scope["bindings"]) != 2:
        return None
    anchor_alias = scope["anchor_alias"]
    n1_edges = [e for e in alias_edges[anchor_alias] if e["cardinality"] == "n_to_1" and e["fk"] is not None]
    if len(n1_edges) != 1:
        return None
    edge = n1_edges[0]
    anchor_table = aliases[anchor_alias]
    parent_table = aliases[edge["dest"]]
    if anchor_table == parent_table:
        return None
    if not (_numeric_business_columns(metadata, anchor_table) and _numeric_business_columns(metadata, parent_table)):
        return None
    return edge


def _water_fill_1_to_n(src_rows, edge, dest_table, join_index, chosen_table, alias_new_budget, rng):
    """Allocate 1:N child rows across parents via water-filling so small groups stay complete."""
    mapping = join_index.lookup_map(dest_table, edge["dest_cols"])
    reused = []
    per_parent_new = []
    seen_reused = set()
    for src_row in src_rows:
        key = tuple(src_row[c] for c in edge["src_cols"])
        if None in key:
            continue
        matched = mapping.get(key, ())
        new_rows = []
        for child in matched:
            rid = child[ROW_ID]
            if rid in chosen_table[dest_table]:
                if rid not in seen_reused:
                    seen_reused.add(rid)
                    reused.append(child)
            else:
                new_rows.append(child)
        if new_rows:
            per_parent_new.append((src_row[ROW_ID], new_rows))

    per_parent_new.sort(key=lambda item: (len(item[1]), item[0]))
    added = []
    added_ids = set()
    rem = alias_new_budget
    rem_p = len(per_parent_new)
    truncated = False
    for _, children in per_parent_new:
        candidates = [r for r in children if r[ROW_ID] not in added_ids]
        if not candidates:
            rem_p -= 1
            continue
        if rem <= 0:
            truncated = True
            rem_p -= 1
            continue
        quota = max(1, rem // rem_p) if rem >= rem_p else 1
        if len(candidates) <= quota:
            chosen = candidates
        else:
            chosen = rng.sample(candidates, quota)
            truncated = True
        for r in chosen:
            added_ids.add(r[ROW_ID])
            added.append(r)
        rem -= len(chosen)
        rem_p -= 1
    return reused + added, truncated


def sample_relational_context(db, metadata, scope, targets, policy, *, join_graph=None, join_index=None):
    """Single-pass join-graph-guided bounded sampling with hard per-table cap <= max_table_rows."""
    from .join_graph import build_join_graph

    target = policy.get("sample_target_rows", 100)
    hard_cap = policy.get("max_table_rows", 2000)
    max_single_group = policy.get("group_sample_max_single_group", 200)
    require(type(target) is int and target > 0, "C-07", "sample_target_rows must be positive")
    require(type(hard_cap) is int and hard_cap > 0, "C-07", "max_table_rows must be positive")
    require(type(max_single_group) is int and max_single_group > 0, "C-07",
            "group_sample_max_single_group must be positive")
    effective_target = min(target, hard_cap)
    max_single_group = min(max_single_group, hard_cap)

    aliases = {b["alias"]: b["table"] for b in scope["bindings"]}
    names = set(aliases.values())
    if scope.get("anchor_alias"):
        anchor_alias = scope["anchor_alias"]
        anchor_table = scope.get("anchor_table") or aliases.get(anchor_alias)
    else:
        anchor_tables = {scope["anchor_table"]} if scope.get("anchor_table") else names & set(targets)
        require(anchor_tables <= names, "sample_anchor", "Anchor must occur in the query scope")
        require(anchor_tables, "sample_anchor", "No anchor in scope")
        anchor_table = next(b["table"] for b in scope["bindings"] if b["table"] in anchor_tables)
        anchor_alias = next(b["alias"] for b in scope["bindings"] if b["table"] == anchor_table)
    require(anchor_alias in aliases and aliases[anchor_alias] == anchor_table,
            "sample_anchor", "Anchor must occur in the query scope")

    graph = join_graph or build_join_graph(metadata)
    index = join_index if join_index is not None else JoinIndex(db)
    seed = policy.get("sampling_seed", 42)
    rng = random.Random(seed)
    alias_edges = _scope_alias_edges(scope, graph)

    chosen_table = {t: {} for t in names}
    chosen_alias = {a: {} for a in aliases}
    cap_hit = {t: False for t in names}
    visited = set()

    def add_row(alias, row, role):
        table = aliases[alias]
        rid = row[ROW_ID]
        if rid in chosen_table[table]:
            if ROLE_PRIORITY[role] > ROLE_PRIORITY[chosen_table[table][rid]]:
                chosen_table[table][rid] = role
            chosen_alias[alias][rid] = row
            return True
        if len(chosen_table[table]) >= hard_cap:
            cap_hit[table] = True
            return False
        chosen_table[table][rid] = role
        chosen_alias[alias][rid] = row
        return True

    def remaining_alias_budget(alias):
        table = aliases[alias]
        remaining_slots = max(0, hard_cap - len(chosen_table[table]))
        unfilled = sum(1 for a, t in aliases.items() if t == table and a not in visited)
        if remaining_slots <= 0 or unfilled <= 0:
            return 0
        return max(1, remaining_slots // unfilled)

    # Strategy C: Direct 2-table FK with numeric columns -> stratified complete-group packing.
    group_edge = _direct_group_sum_edge(
        {**scope, "anchor_alias": anchor_alias, "anchor_table": anchor_table},
        alias_edges, aliases, metadata)
    if group_edge is not None:
        parent_alias = group_edge["dest"]
        parent_table = aliases[parent_alias]
        child_map = index.lookup_map(anchor_table, group_edge["src_cols"])
        multi, single, empty, mega = [], [], [], []
        for parent_row in db[parent_table]:
            pkey = tuple(parent_row[c] for c in group_edge["dest_cols"])
            members = child_map.get(pkey, []) if None not in pkey else []
            deg = len(members)
            if deg == 0:
                empty.append((parent_row, members))
            elif deg == 1:
                single.append((parent_row, members))
            elif deg <= max_single_group:
                multi.append((parent_row, members))
            else:
                mega.append((parent_row, members))
        for bucket in (multi, single, empty, mega):
            rng.shuffle(bucket)

        empty_quota = min(len(empty), max(1, min(5, effective_target // 10))) if empty and effective_target > 1 else 0
        interleaved = []
        mi = si = 0
        while mi < len(multi) or si < len(single):
            for _ in range(2):
                if mi < len(multi):
                    interleaved.append(multi[mi])
                    mi += 1
            if si < len(single):
                interleaved.append(single[si])
                si += 1
        ordered_groups = empty[:empty_quota] + interleaved + empty[empty_quota:]
        for parent_row, members in ordered_groups:
            if len(chosen_table[anchor_table]) >= effective_target:
                break
            if len(chosen_table[parent_table]) >= hard_cap:
                cap_hit[parent_table] = True
                break
            new_members = [m for m in members if m[ROW_ID] not in chosen_table[anchor_table]]
            if len(chosen_table[anchor_table]) + len(new_members) > hard_cap:
                cap_hit[anchor_table] = True
                continue
            add_row(parent_alias, parent_row, "linked")
            for member in members:
                add_row(anchor_alias, member, "anchor")

        if not chosen_table[anchor_table] and mega:
            parent_row, members = mega[0]
            add_row(parent_alias, parent_row, "linked")
            take = min(effective_target, hard_cap, len(members))
            for member in rng.sample(members, take):
                add_row(anchor_alias, member, "anchor")
            cap_hit[anchor_table] = True
        if not chosen_table[anchor_table] and db[anchor_table]:
            for row in _sample_anchor_rows(
                    db, metadata, anchor_table, anchor_alias, alias_edges, aliases, index, effective_target, rng):
                add_row(anchor_alias, row, "anchor")
        visited.update({anchor_alias, parent_alias})
    else:
        # Strategy A: Seed anchor rows with boundary preservation and join validity.
        for row in _sample_anchor_rows(
                db, metadata, anchor_table, anchor_alias, alias_edges, aliases, index, effective_target, rng):
            add_row(anchor_alias, row, "anchor")
        visited.add(anchor_alias)

        # Phase 1 (Strategy B): Pure upstream N:1 DAG in reverse FK topological order (single pass).
        upstream = {anchor_alias}
        bfs = deque([anchor_alias])
        while bfs:
            cur = bfs.popleft()
            for edge in alias_edges[cur]:
                if edge["cardinality"] == "n_to_1" and edge["dest"] not in upstream:
                    upstream.add(edge["dest"])
                    bfs.append(edge["dest"])

        indegree = {a: 0 for a in upstream}
        n1_out = {a: [] for a in upstream}
        n1_in = {a: [] for a in upstream}
        for src in upstream:
            for edge in alias_edges[src]:
                if edge["cardinality"] == "n_to_1" and edge["dest"] in upstream and edge["dest"] != src:
                    n1_out[src].append(edge)
                    n1_in[edge["dest"]].append(edge)
                    indegree[edge["dest"]] += 1

        ready = deque([a for a in sorted(upstream) if indegree[a] == 0])
        topo = []
        while ready:
            node = ready.popleft()
            topo.append(node)
            for edge in n1_out[node]:
                dest = edge["dest"]
                indegree[dest] -= 1
                if indegree[dest] == 0:
                    ready.append(dest)
        # Include any cycle-participating aliases deterministically (e.g. synthetic self-FK tests).
        for node in sorted(upstream):
            if node not in topo:
                topo.append(node)

        def fill_n_to_1(dest, incoming_edges):
            dest_table = aliases[dest]
            budget = remaining_alias_budget(dest)
            reused, new_rows, seen_ids = [], [], set()
            for edge in incoming_edges:
                mapping = index.lookup_map(dest_table, edge["dest_cols"])
                for src_row in chosen_alias[edge["src"]].values():
                    key = tuple(src_row[c] for c in edge["src_cols"])
                    if None in key:
                        continue
                    for match in mapping.get(key, ()):
                        rid = match[ROW_ID]
                        if rid in seen_ids:
                            continue
                        seen_ids.add(rid)
                        (reused if rid in chosen_table[dest_table] else new_rows).append(match)
            for row in reused:
                add_row(dest, row, "linked")
            if len(new_rows) > budget:
                cap_hit[dest_table] = True
                new_rows = rng.sample(new_rows, budget) if budget > 0 else []
            for row in new_rows:
                add_row(dest, row, "linked")

        for dest in topo:
            if dest in visited:
                continue
            fill_n_to_1(dest, n1_in[dest])
            visited.add(dest)

        # Phase 2 (Strategy D): Remaining non-upstream aliases via 0-1 priority tree + water-filling.
        heap = []
        counter = 0

        def push_frontier(src):
            nonlocal counter
            for edge in alias_edges[src]:
                if edge["dest"] not in visited:
                    weight = 0 if edge["cardinality"] == "n_to_1" else 1
                    counter += 1
                    heapq.heappush(heap, (weight, counter, edge))

        for src in sorted(visited):
            push_frontier(src)

        while heap and len(visited) < len(aliases):
            _, _, edge = heapq.heappop(heap)
            dest = edge["dest"]
            if dest in visited:
                continue
            if edge["cardinality"] == "n_to_1":
                fill_n_to_1(dest, [edge])
            else:
                dest_table = aliases[dest]
                src_rows = list(chosen_alias[edge["src"]].values())
                selected_rows, truncated = _water_fill_1_to_n(
                    src_rows, edge, dest_table, index, chosen_table, remaining_alias_budget(dest), rng)
                if truncated:
                    cap_hit[dest_table] = True
                for row in selected_rows:
                    add_row(dest, row, "linked")
            visited.add(dest)
            push_frontier(dest)

    # Supplemental fill up to effective_target (never exceeding hard_cap).
    for t in sorted(names):
        need = min(effective_target, len(db[t])) - len(chosen_table[t])
        if need > 0:
            require(type(policy.get("sampling_seed")) is int, "C-07", "Supplemental sampling requires a seed")
            remaining = [r for r in db[t] if r[ROW_ID] not in chosen_table[t]]
            for r in rng.sample(remaining, min(need, len(remaining))):
                chosen_table[t][r[ROW_ID]] = "supplemental"

    for t in names:
        require(len(chosen_table[t]) <= hard_cap, "C-07", f"Sampled table {t} exceeded max_table_rows={hard_cap}")

    context = {
        "scope": scope,
        "tables": {
            t: [{"row_id": r[ROW_ID], "role": chosen_table[t][r[ROW_ID]],
                 "values": {c: v for c, v in r.items() if c not in {ROW_ID, ORIGIN}}}
                for r in db[t] if r[ROW_ID] in chosen_table[t]]
            for t in sorted(names)
        },
        "counts": {
            t: {
                "available": len(db[t]),
                "sampled": len(chosen_table[t]),
                "target": effective_target,
                "max_rows": hard_cap,
                "shortfall": max(0, effective_target - len(chosen_table[t])),
                "over_target": max(0, len(chosen_table[t]) - effective_target),
                "cap_hit": cap_hit[t],
            }
            for t in sorted(names)
        },
        "table_profiles": {t: index.table_profile(t, metadata) for t in sorted(names)},
        "evidence_policy": "Only anchor/linked rows and explicit joins constitute relational evidence",
    }
    return attach_group_evidence(context, db, metadata, policy, join_graph=graph, join_index=index)


def attach_group_evidence(context, db, metadata, policy, *, join_graph=None, join_index=None):
    """Summarize complete direct FK groups from full train; stratify which parent groups are displayed."""
    from .dependency import fk_alias_edges
    from .join_graph import build_join_graph

    scope = context["scope"]
    predicates = [{"op": "eq", "left": j["left"], "right": j["right"]}
                  for j in scope.get("joins", [])]
    guard = predicates[0] if len(predicates) == 1 else {"op": "and", "args": predicates} if predicates else None
    graph = join_graph or build_join_graph(metadata)
    index = join_index if join_index is not None else JoinIndex(db)
    edges = fk_alias_edges(scope["bindings"], guard, graph, strict=False)
    limit = policy.get("join_preview_rows", 20)
    require(type(limit) is int and limit > 0, "group_evidence_budget", "Positive evidence display limit required")
    evidence = []
    for edge in edges:
        if edge["target"] != scope.get("anchor_alias"):
            continue
        fk = edge["fk"]
        child, parent = fk["child"], fk["parent"]
        numerical = _numeric_business_columns(metadata, child)
        grouped = index.lookup_map(child, fk["child_columns"])
        parents = context["tables"][parent]

        # Stratify displayed groups so multi-member and empty groups are prioritized over 1-member-only views.
        multi, empty, single = [], [], []
        for record in parents:
            key = tuple(record["values"][column] for column in fk["parent_columns"])
            rows = grouped.get(key, []) if None not in key else []
            item = (record, key, rows)
            if len(rows) >= 2:
                multi.append(item)
            elif len(rows) == 0:
                empty.append(item)
            else:
                single.append(item)
        multi.sort(key=lambda x: (-len(x[2]), x[0]["row_id"]))
        multi_take = min(len(multi), max(1, math.ceil(limit * 0.6))) if multi else 0
        empty_take = min(len(empty), max(1, limit // 5)) if empty else 0
        single_take = min(len(single), max(0, limit - multi_take - empty_take))
        chosen_groups = (
            multi[:multi_take] + empty[:empty_take] + single[:single_take]
            + multi[multi_take:] + single[single_take:] + empty[empty_take:]
        )[:limit]

        groups = []
        for record, key, rows in chosen_groups:
            statistics = {}
            for column in numerical:
                values = [row[column] for row in rows]
                null_count = sum(value is None for value in values)
                statistics[column] = {"sum": None if null_count else sum(scaled_number(v) for v in values) / NUMERIC_SCALE,
                                      "null_count": null_count}
            groups.append({"parent_row_id": record["row_id"], "parent_values": record["values"],
                           "group_key": list(key), "member_count": len(rows), "statistics": statistics,
                           "member_row_ids": [row[ROW_ID] for row in rows[:limit]],
                           "members_truncated": len(rows) > limit, "statistics_complete": True})
        evidence.append({"fk_edge_id": edge["edge_id"], "parent_alias": edge["source"],
                         "member_alias": edge["target"], "member_keys": fk["child_columns"],
                         "parent_keys": fk["parent_columns"],
                         "member_primary_key": metadata["tables"][child]["primary_key"],
                         "groups": groups, "groups_truncated": len(parents) > limit,
                         "semantics": "complete_train_fk_groups; original_units; display_only_budget"})
    context["group_evidence"] = evidence
    return context


def attach_join_preview(context, metadata, policy):
    """Materialize parsed equi-join predicates over linked samples via bounded hash-join.

    Alias-separated matched tuples make A.x versus B.y inspectable. Supplemental
    rows, WHERE filters and unmatched LEFT rows are not relational evidence.
    This is a bounded preview, not the full-data constraint verification.
    """
    limit = policy.get("join_preview_rows", 20)
    timeout = finite_number(policy.get("join_preview_timeout_seconds", 5), "join_preview_timeout_seconds")
    require(type(limit) is int and limit > 0 and timeout > 0,
            "join_preview_budget", "Preview budgets must be positive")
    scope = context["scope"]
    bindings = scope["bindings"]
    aliases = {b["alias"]: b["table"] for b in bindings}
    records_by_table = {
        table: sorted(
            (record for record in records if record["role"] != "supplemental"),
            key=lambda r: r["row_id"],
        )
        for table, records in context["tables"].items()
    }
    preview = {"status": "ok", "rows": [], "truncated": False, "limit": limit,
               "semantics": "matched_alias_bindings_only; no WHERE filters; not a constraint proof"}
    try:
        if len(bindings) == 1:
            only = bindings[0]
            rows = records_by_table.get(only["table"], [])
            preview["truncated"] = len(rows) > limit
            preview["rows"] = [{only["alias"]: {"table": only["table"], **rec}} for rec in rows[:limit]]
            context["joined_evidence"] = preview
            return context

        require(scope.get("joins"), "join_preview", "No implicit Cartesian evidence")
        pair_conds = defaultdict(list)
        for join in scope["joins"]:
            la, lc = join["left"].split(".")
            ra, rc = join["right"].split(".")
            pair_conds[(la, ra)].append((lc, rc))
            pair_conds[(ra, la)].append((rc, lc))

        start = scope.get("anchor_alias") or bindings[0]["alias"]
        order = [start]
        seen = {start}
        queue = deque([start])
        while queue:
            cur = queue.popleft()
            for b in bindings:
                nxt = b["alias"]
                if nxt not in seen and (cur, nxt) in pair_conds:
                    seen.add(nxt)
                    order.append(nxt)
                    queue.append(nxt)
        require(len(order) == len(aliases), "join_preview", "No implicit Cartesian evidence")

        def col_dtype(alias, col):
            return metadata["tables"][aliases[alias]]["columns"][col]["sdtype"]

        # Pre-build per-step hash maps and any extra cycle/diamond checks.
        steps = []
        for idx in range(1, len(order)):
            cur = order[idx]
            prev_matches = [(prev, pair_conds[(prev, cur)])
                            for prev in order[:idx] if (prev, cur) in pair_conds]
            primary_prev, primary_conds = prev_matches[0]
            extra_checks = prev_matches[1:]
            hmap = defaultdict(list)
            for rec in records_by_table.get(aliases[cur], []):
                key = tuple(runtime_value(rec["values"][c_cur], col_dtype(cur, c_cur))
                            for _, c_cur in primary_conds)
                if None not in key:
                    hmap[key].append(rec)
            steps.append((cur, primary_prev, primary_conds, hmap, extra_checks))

        deadline = time.monotonic() + timeout
        ops = 0
        matches = []
        binding_order = [(b["alias"], b["table"]) for b in bindings]

        def dfs(step_idx, bound):
            nonlocal ops
            ops += 1
            if ops % 512 == 0 and time.monotonic() > deadline:
                raise PipelineError("execution_error", "join_preview_timeout", "Join preview timed out")
            if step_idx == len(steps):
                matches.append({a: {"table": t, **bound[a]} for a, t in binding_order})
                return len(matches) > limit
            cur, primary_prev, primary_conds, hmap, extra_checks = steps[step_idx]
            prev_vals = bound[primary_prev]["values"]
            lookup_key = tuple(runtime_value(prev_vals[c_prev], col_dtype(primary_prev, c_prev))
                               for c_prev, _ in primary_conds)
            if None in lookup_key:
                return False
            for cand in hmap.get(lookup_key, ()):
                ok = True
                for other_prev, conds in extra_checks:
                    other_vals = bound[other_prev]["values"]
                    for c_other, c_cur in conds:
                        v1 = runtime_value(other_vals[c_other], col_dtype(other_prev, c_other))
                        v2 = runtime_value(cand["values"][c_cur], col_dtype(cur, c_cur))
                        if v1 is None or v2 is None or v1 != v2:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    bound[cur] = cand
                    if dfs(step_idx + 1, bound):
                        return True
            return False

        for root_rec in records_by_table.get(aliases[order[0]], []):
            if dfs(0, {order[0]: root_rec}):
                break

        preview["truncated"] = len(matches) > limit
        preview["rows"] = matches[:limit]
    except PipelineError as exc:
        preview.update(exc.as_dict())
    except (KeyError, TypeError, ValueError) as exc:
        preview.update(status="execution_error", message=str(exc))
    context["joined_evidence"] = preview
    return context


def build_llm_context_view(context, metadata=None, policy=None):
    """Project a bounded sampling pool into a compact, token-budgeted LLM view."""
    policy = policy or {}
    view = {k: v for k, v in context.items() if k != "tables"}
    if not policy.get("include_group_evidence", True):
        view["group_evidence"] = []
    tables = context.get("tables")
    if not isinstance(tables, dict):
        return view

    prompt_rows = policy.get("prompt_max_rows_per_table", 50)
    max_chars = policy.get("max_prompt_table_chars", 60000)
    require(type(prompt_rows) is int and prompt_rows > 0, "prompt_budget", "prompt_max_rows_per_table must be positive")
    require(type(max_chars) is int and max_chars > 0, "prompt_budget", "max_prompt_table_chars must be positive")

    # Collect row IDs referenced in joined_evidence and group_evidence so LLM can cross-reference them.
    referenced_ids = defaultdict(set)
    for match in context.get("joined_evidence", {}).get("rows", []):
        for entry in match.values():
            if isinstance(entry, dict) and "table" in entry and "row_id" in entry:
                referenced_ids[entry["table"]].add(entry["row_id"])
    for group_block in context.get("group_evidence", []):
        parent_alias = group_block.get("parent_alias")
        member_alias = group_block.get("member_alias")
        alias_map = {b["alias"]: b["table"] for b in context.get("scope", {}).get("bindings", [])}
        p_table = alias_map.get(parent_alias)
        m_table = alias_map.get(member_alias)
        for g in group_block.get("groups", []):
            if p_table and g.get("parent_row_id"):
                referenced_ids[p_table].add(g["parent_row_id"])
            if m_table:
                for rid in g.get("member_row_ids", []):
                    referenced_ids[m_table].add(rid)

    compact_tables = {}
    for table, records in tables.items():
        if not records:
            cols = ["row_id", "role"] + (list(metadata["tables"][table]["columns"])
                                         if metadata and table in metadata["tables"] else [])
            compact_tables[table] = {
                "columns": cols, "rows": [], "shown_rows": 0, "sampled_rows": 0, "truncated": False}
            continue
        val_cols = list(records[0]["values"].keys())
        cols = ["row_id", "role"] + val_cols

        # Priority: referenced in evidence -> boundary rows -> anchor -> linked -> supplemental.
        ref_set = referenced_ids[table]
        prioritized = []
        seen = set()

        def take_record(rec):
            rid = rec["row_id"]
            if rid not in seen and len(prioritized) < prompt_rows:
                seen.add(rid)
                prioritized.append(rec)

        for rec in records:
            if rec["row_id"] in ref_set:
                take_record(rec)
        if metadata and table in metadata["tables"] and len(prioritized) < prompt_rows:
            fake_rows = [{ROW_ID: r["row_id"], **r["values"]} for r in records]
            by_id = {r["row_id"]: r for r in records}
            for brow in _boundary_rows(fake_rows, metadata, table, prompt_rows - len(prioritized)):
                take_record(by_id[brow[ROW_ID]])
        for role_name in ("anchor", "linked", "supplemental"):
            for rec in records:
                if rec["role"] == role_name:
                    take_record(rec)

        matrix_rows = [[r["row_id"], r["role"]] + [r["values"][c] for c in val_cols] for r in prioritized]
        compact_tables[table] = {
            "columns": cols,
            "rows": matrix_rows,
            "shown_rows": len(matrix_rows),
            "sampled_rows": len(records),
            "truncated": len(matrix_rows) < len(records),
        }

    # Enforce global max_prompt_table_chars budget across all tables in the scope.
    serialized = json.dumps(compact_tables, ensure_ascii=False, allow_nan=False)
    while len(serialized) > max_chars:
        largest = max(compact_tables, key=lambda t: len(compact_tables[t]["rows"]))
        cur_rows = compact_tables[largest]["rows"]
        if len(cur_rows) <= 1:
            break
        new_len = max(1, len(cur_rows) * 3 // 4)
        compact_tables[largest]["rows"] = cur_rows[:new_len]
        compact_tables[largest]["shown_rows"] = new_len
        compact_tables[largest]["truncated"] = True
        serialized = json.dumps(compact_tables, ensure_ascii=False, allow_nan=False)

    view["tables_format"] = "compact_matrix"
    view["tables"] = compact_tables
    return view
