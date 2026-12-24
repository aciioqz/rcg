"""PK/FK join graph and deterministic, graph-backed discovery queries."""
from collections import deque

from .core import columns, digest, require


def build_join_graph(metadata):
    """Keep every FK as a separate edge (including composite keys and self joins)."""
    nodes, edges = [], []
    for table, spec in metadata["tables"].items():
        nodes.append({"table": table, "primary_key": columns(spec["primary_key"])})
        for index, fk in enumerate(spec["foreign_keys"]):
            ref = fk["references"]
            require(ref["table"] in metadata["tables"], "join_graph", "Unknown FK parent")
            edges.append({"edge_id": f"FK:{table}:{index}", "child": table,
                          "child_columns": columns(fk["columns"]), "parent": ref["table"],
                          "parent_columns": columns(ref["columns"]), "nullable": fk["nullable"]})
    return {"version": "1", "nodes": nodes, "edges": edges,
            "edge_direction": "child_to_parent", "discovery_traversal": "child_to_parent",
            "meaning": "Declared joinability only; not a proof of any business constraint"}


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _query(anchor, steps, mode):
    """steps contain (existing alias index, edge, traversal source table)."""
    sql = f"SELECT * FROM {_quote(anchor)} AS t0"
    edge_ids = []
    for i, (source_index, edge, source_table) in enumerate(steps, 1):
        forward = source_table == edge["child"]
        dest = edge["parent"] if forward else edge["child"]
        left = edge["child_columns"] if forward else edge["parent_columns"]
        right = edge["parent_columns"] if forward else edge["child_columns"]
        conditions = [f"t{source_index}.{_quote(a)} = t{i}.{_quote(b)}" for a, b in zip(left, right)]
        sql += f" INNER JOIN {_quote(dest)} AS t{i} ON " + " AND ".join(conditions)
        edge_ids.append(edge["edge_id"])
    sql += ";"
    return {"sql_id": "JG_" + digest({"anchor": anchor, "sql": sql})[:16],
            "sql": sql, "frequency": 1, "anchor_table": anchor, "anchor_alias": "t0",
            "origin": "join_graph", "mode": mode, "edge_ids": edge_ids,
            "generated": True}


def generate_graph_queries(graph, anchors, max_hops=2):
    """Single-table, bounded upstream (child -> parent) BFS paths, and joint direct parents per A.

    Cross-table constraints require directed FK paths parent -> ... -> anchor, so traversing
    forward along declared FK edges (child -> parent) covers all legal dependency paths while
    avoiding invalid 1:N downward/collider fan-out scopes.
    Different FK roles to the same table always receive different SQL aliases.
    """
    require(type(max_hops) is int and max_hops > 0, "join_graph_hops", "max_join_hops must be positive")
    names = {n["table"] for n in graph["nodes"]}
    require(set(anchors) <= names, "join_graph_anchor", "Unknown anchor table")
    outgoing = {t: [] for t in names}
    for edge in graph["edges"]:
        outgoing[edge["child"]].append(edge)
    result = []
    for anchor in anchors:
        result.append(_query(anchor, [], "single_table"))
        queue, expanded = deque([(anchor, [], {anchor})]), {anchor}
        while queue:
            table, steps, visited = queue.popleft()
            if len(steps) >= max_hops:
                continue
            for edge in outgoing[table]:
                other = edge["parent"]
                # A direct self-FK is bounded to one hop; repeated cycles are not expanded.
                if other in visited and not (not steps and other == anchor):
                    continue
                path = steps + [(len(steps), edge, table)]
                result.append(_query(anchor, path, "join_path"))
                if other not in expanded:
                    expanded.add(other)
                    queue.append((other, path, visited | {other}))
        if len(outgoing[anchor]) > 1:
            result.append(_query(anchor, [(0, e, anchor) for e in outgoing[anchor]],
                                 "joint_direct_parents"))
    # A single direct-parent query may coincide with a path; preserve deterministic IDs.
    return list({q["sql_id"]: q for q in result}.values())


def validate_graph_joins(scope, graph, anchor):
    """LLM-generated SQL must use complete upstream FK tuples leading toward anchor."""
    aliases = {b["alias"]: b["table"] for b in scope["bindings"]}
    require(anchor in aliases.values(), "llm_query_anchor", "Query must include its anchor table", "unsupported")
    pairs = {}
    for join in scope["joins"]:
        a, ac = join["left"].split(".")
        b, bc = join["right"].split(".")
        if a > b:
            a, ac, b, bc = b, bc, a, ac
        pairs.setdefault((a, b), set()).add((ac, bc))
    require(len(aliases) == 1 or pairs, "llm_query_join", "Cross-table query needs joins", "unsupported")
    parents_of = {alias: set() for alias in aliases}
    for (a, b), actual in pairs.items():
        matched = False
        for edge in graph["edges"]:
            if aliases[a] == edge["child"] and aliases[b] == edge["parent"]:
                if actual == set(zip(edge["child_columns"], edge["parent_columns"])):
                    matched = True
                    parents_of[a].add(b)
            if aliases[b] == edge["child"] and aliases[a] == edge["parent"]:
                if actual == set(zip(edge["parent_columns"], edge["child_columns"])):
                    matched = True
                    parents_of[b].add(a)
        require(matched, "llm_query_join", "JOIN must match one complete metadata FK edge", "unsupported")
    anchor_alias = scope.get("anchor_alias") or next(
        b["alias"] for b in scope["bindings"] if b["table"] == anchor)
    reached = {anchor_alias}
    queue = deque([anchor_alias])
    while queue:
        current = queue.popleft()
        for parent in parents_of[current]:
            if parent not in reached:
                reached.add(parent)
                queue.append(parent)
    require(reached == set(aliases), "llm_query_direction",
            "JOIN must follow upstream FK dependencies toward the anchor", "unsupported")
