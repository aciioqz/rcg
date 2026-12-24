"""Business IR direction and alias-safe constraint identity."""
from __future__ import annotations

import copy
import itertools
import json
import math
from collections.abc import Mapping

from .core import columns, digest, require
from .data import iso_time
from .exact_values import NUMERIC_SCALE
from .single_scm import business_columns, key_columns, reachable_path, topological_order


INVERSE = {"eq": "eq", "ge": "le", "le": "ge", "gt": "lt", "lt": "gt"}
SYMBOLS = {"eq": "=", "ge": ">=", "le": "<=", "gt": ">", "lt": "<",
           "add": "+", "sub": "-", "mul": "*"}
ARITHMETIC_OPS = {"add", "sub", "mul"}
AGG_OPS = {"sum", "count"}
GROUP_TYPES = {"cross_table_group_sum_upper_bound", "cross_table_group_agg", "cross_sibling_group_sum"}
STRUCTURAL = {"primary_key", "foreign_key"}
CONSTRAINT_KINDS = {"llm", "user", "workload"}
BUSINESS_TYPES = {"domain_bound", "order", "cross_table_order", "cross_table_equality",
                  "arithmetic", "cross_table_group_sum_upper_bound",
                  "cross_table_group_agg", "cross_sibling_group_sum"}


def col_ref(node):
    if isinstance(node, str):
        return node
    if isinstance(node, Mapping) and set(node) == {"col"}:
        return node["col"] if isinstance(node["col"], str) else None
    return None


def expression_columns(node):
    ref = col_ref(node)
    if ref is not None:
        return {ref}
    if not isinstance(node, dict):
        return set()
    refs = set()
    for key in ("left", "right", "arg"):
        refs.update(expression_columns(node.get(key)))
    for child in node.get("args", []) if isinstance(node.get("args"), list) else []:
        refs.update(expression_columns(child))
    return refs


def validate_ast(node):
    if isinstance(node, str) or col_ref(node) is not None:
        return
    require(isinstance(node, dict), "business_shape", "Expected an AST node", "unsupported")
    if set(node) == {"lit"}:
        return
    op = node.get("op")
    keys = {"and": {"op", "args"}, "in": {"op", "left", "values"},
            "sum": {"op", "arg"}, "count": {"op", "arg"}}
    expected = {"op", "left", "right"} if (op in INVERSE or op in ARITHMETIC_OPS) else keys.get(op)
    require(expected is not None and set(node) == expected, "business_shape",
            "Unsupported or malformed business expression", "unsupported")
    if op == "and":
        require(isinstance(node["args"], list) and len(node["args"]) >= 2,
                "business_shape", "AND requires at least two predicates", "unsupported")
        for arg in node["args"]:
            validate_ast(arg)
    else:
        for key in ("left", "right", "arg"):
            if key in node:
                validate_ast(node[key])


def _resolve(ref, bindings, metadata):
    require(isinstance(ref, str) and len(ref.split(".")) == 2,
            "direction_column", f"Invalid column reference {ref}", "input_error")
    alias, column = ref.split(".")
    table = bindings.get(alias)
    require(table in metadata["tables"] and column in metadata["tables"][table]["columns"],
            "direction_column", f"Unknown column {ref}", "input_error")
    return alias, table, column


def _equalities(node):
    require(isinstance(node, dict), "direction_join", "G must contain FK equalities", "input_error")
    if node.get("op") == "and":
        require(isinstance(node.get("args"), list) and len(node["args"]) >= 2,
                "direction_join", "G.and needs at least two equalities", "input_error")
        return list(itertools.chain.from_iterable(_equalities(arg) for arg in node["args"]))
    require(node.get("op") == "eq" and col_ref(node.get("left"))
            and col_ref(node.get("right")), "direction_join", "G accepts column equalities only", "input_error")
    return [(col_ref(node["left"]), col_ref(node["right"]))]


def fk_alias_edges(bindings, guard, graph, strict=True):
    """Orient each complete join parent -> FK owner, preserving alias roles."""
    aliases = {binding["alias"]: binding["table"] for binding in bindings}
    if guard is None:
        return []
    pairs = {}
    for left, right in _equalities(guard):
        pair = frozenset((left.split(".")[0], right.split(".")[0]))
        require(len(pair) == 2 and pair <= set(aliases), "direction_join",
                "Invalid join alias pair", "input_error")
        pairs.setdefault(pair, set()).add(frozenset((left, right)))
    result = []
    for pair, actual in pairs.items():
        matches = []
        for parent_alias, child_alias in itertools.permutations(sorted(pair)):
            for edge in graph["edges"]:
                if aliases[parent_alias] != edge["parent"] or aliases[child_alias] != edge["child"]:
                    continue
                expected = {frozenset((f"{child_alias}.{c}", f"{parent_alias}.{p}"))
                            for c, p in zip(edge["child_columns"], edge["parent_columns"])}
                if actual == expected:
                    matches.append({"source": parent_alias, "target": child_alias,
                                    "edge_id": edge["edge_id"], "fk": edge})
        if strict:
            require(matches, "direction_join", "Business G must match a complete metadata FK", "input_error")
        if matches:
            result.append(sorted(matches, key=lambda item: (item["source"], item["edge_id"]))[0])
    if strict:
        topological_order(aliases, [(edge["source"], edge["target"]) for edge in result],
                          "direction_alias_cycle")
    return result


def validate_table_dag(metadata, graph):
    return topological_order(metadata["tables"],
                             [(edge["parent"], edge["child"]) for edge in graph["edges"]],
                             "direction_table_cycle")


def direction_context(metadata, scope, graph, single_scm):
    """Give the LLM explicit legal upstreams before it proposes a predicate."""
    anchor, anchor_alias = scope["anchor_table"], scope["anchor_alias"]
    guard_nodes = [{"op": "eq", "left": join["left"], "right": join["right"]}
                   for join in scope.get("joins", [])]
    guard = guard_nodes[0] if len(guard_nodes) == 1 else {"op": "and", "args": guard_nodes} if guard_nodes else None
    edges = fk_alias_edges(scope["bindings"], guard, graph, strict=False)
    upstream = []
    for binding in scope["bindings"]:
        path = reachable_path(binding["alias"], anchor_alias, edges)
        if binding["alias"] != anchor_alias and path:
            upstream.append({**binding, "columns": business_columns(metadata, binding["table"]),
                             "fk_edge_ids": [edge["edge_id"] for edge in path]})
    table_graph = single_scm["tables"][anchor]
    within = {target: [source for source in table_graph["nodes"]
                       if source != target and reachable_path(source, target, table_graph["edges"])]
              for target in table_graph["nodes"]}
    return {"anchor_side": "right", "dependency_convention": "right_depends_on_left",
            "allowed_comparison_ops": ["eq", "le", "lt", "ge", "gt"],
            "fk_dependency_convention": "fk_owner_depends_on_referenced_table",
            "planning_edge_direction": "dependency_to_anchor",
            "anchor_columns": business_columns(metadata, anchor),
            "eligible_cross_table_dependencies": upstream,
            "eligible_single_table_dependencies": within,
            "single_scm": table_graph,
            "group_sum": "parent.limit >= SUM(anchor_member.value); one direct FK group only"}


def _literal_ok(value, dtype):
    if dtype == "integer":
        return type(value) is int
    if dtype == "numerical":
        return type(value) in {int, float} and math.isfinite(value)
    if dtype == "boolean":
        return type(value) is bool
    if dtype == "categorical":
        return isinstance(value, str)
    if dtype == "datetime":
        if not isinstance(value, str):
            return False
        try:
            iso_time(value)
            return True
        except (ValueError, TypeError):
            return False
    return False


def _literal_sql(value):
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if type(value) is bool:
        return "1" if value else "0"
    return str(value)


def render_expression(node):
    ref = col_ref(node)
    if ref is not None:
        return ref
    if set(node) == {"lit"}:
        return _literal_sql(node["lit"])
    if node["op"] == "sum":
        return f"SUM({render_expression(node['arg'])})"
    if node["op"] == "count":
        return f"COUNT({render_expression(node['arg'])})"
    if node["op"] == "in":
        return f"{render_expression(node['left'])} IN ({', '.join(_literal_sql(v) for v in node['values'])})"
    if node["op"] == "and":
        return "(" + " AND ".join(render_expression(arg) for arg in node["args"]) + ")"
    if node["op"] in ARITHMETIC_OPS:
        return f"({render_expression(node['left'])} {SYMBOLS[node['op']]} {render_expression(node['right'])})"
    return f"{render_expression(node['left'])} {SYMBOLS[node['op']]} {render_expression(node['right'])}"


def normalize_business_constraint(raw, metadata, graph, single_scm):
    """Validate supported shapes, preserve predicate meaning, derive direction fields."""
    c = copy.deepcopy(raw)
    if c.get("type") in STRUCTURAL:
        return c
    require(c.get("kind") in CONSTRAINT_KINDS, "business_kind",
            "kind must be llm, user or workload", "unsupported")
    bindings = {binding["alias"]: binding["table"] for binding in c.get("bindings", [])}
    require(bindings and len(bindings) == len(c["bindings"]), "direction_bindings",
            "Explicit unique bindings required", "input_error")
    anchor_table = c.get("anchor_table")
    anchor_alias = c.get("anchor_alias")
    if anchor_alias is None:
        matches = [alias for alias, table in bindings.items() if table == anchor_table]
        require(len(matches) == 1, "direction_anchor", "Specify anchor_alias", "input_error")
        anchor_alias = matches[0]
    require(bindings.get(anchor_alias) == anchor_table, "direction_anchor", "Invalid anchor_alias", "input_error")
    expression = c.get("expression")
    require(isinstance(expression, dict), "business_expression", "expression must be an object", "input_error")
    validate_ast(expression)
    if c.get("G") is not None:
        validate_ast(c["G"])
    refs = expression_columns(expression)
    resolved = {ref: _resolve(ref, bindings, metadata) for ref in refs}
    require(resolved, "business_expression", "Business rule must use a column", "input_error")
    declared_type = c.get("type")
    require(declared_type in BUSINESS_TYPES, "business_type", "Unsupported business type", "unsupported")
    count_args = set()
    if isinstance(expression.get("left"), dict) and expression["left"].get("op") == "count":
        count_args.add(col_ref(expression["left"].get("arg")))
    if isinstance(expression.get("right"), dict) and expression["right"].get("op") == "count":
        count_args.add(col_ref(expression["right"].get("arg")))
    for ref, (_, table, column) in resolved.items():
        if ref in count_args:
            continue
        require(column not in key_columns(metadata, table), "business_key",
                "Business DAG excludes PK/FK columns; schema keys are checked separately", "unsupported")
    candidates = [ref for ref, (alias, _, _) in resolved.items() if alias == anchor_alias]
    require(candidates, "direction_anchor", "Anchor alias must occur in the business expression", "input_error")
    requested = c.get("anchor_column")
    if requested is not None:
        require(isinstance(requested, str) and len(requested.split(".")) == 2
                and requested.split(".")[0] == anchor_table,
                "direction_anchor", "anchor_column must be anchor_table.column", "input_error")
        candidates = [ref for ref in candidates if resolved[ref][2] == requested.split(".")[1]]
    require(candidates, "direction_anchor", "anchor_column is not in the anchor expression", "input_error")

    def _is_agg(node):
        return isinstance(node, dict) and node.get("op") in AGG_OPS

    def orient(left, right, op, target):
        require(op in INVERSE, "business_operator", "Unsupported comparison", "unsupported")
        if col_ref(right) == target or (_is_agg(right) and col_ref(right.get("arg")) == target):
            return {"op": op, "left": left, "right": right}
        require(col_ref(left) == target or (_is_agg(left) and col_ref(left.get("arg")) == target),
                "direction_anchor", "Anchor must be one comparison operand", "input_error")
        return {"op": INVERSE[op], "left": right, "right": left}

    c["group"] = None
    paths = []
    numeric = {"integer", "numerical"}
    if len(refs) == 1:
        require(len(bindings) == 1 and c.get("G") is None,
                "domain_scope", "Domain bounds are single-binding rules", "unsupported")
        target = candidates[0]
        dtype = metadata["tables"][anchor_table]["columns"][resolved[target][2]]["sdtype"]

        def domain(node):
            require(isinstance(node, dict), "domain_shape", "Invalid domain expression", "unsupported")
            if node.get("op") == "and":
                require(isinstance(node.get("args"), list) and len(node["args"]) >= 2,
                        "domain_shape", "Bounds.and needs at least two bounds", "unsupported")
                return {"op": "and", "args": [domain(arg) for arg in node["args"]]}
            if node.get("op") == "in":
                values = node.get("values")
                require(col_ref(node.get("left")) == target and isinstance(values, list)
                        and values and all(_literal_ok(value, dtype) for value in values),
                        "domain_type", "Membership values must match column type", "unsupported")
                if dtype in numeric:
                    from .exact_values import scaled_number
                    for value in values:
                        scaled_number(value)
                return {"op": "in", "left": target,
                        "values": [iso_time(value) for value in values] if dtype == "datetime" else values}
            normalized = orient(node.get("left"), node.get("right"), node.get("op"), target)
            require(isinstance(normalized["left"], dict) and set(normalized["left"]) == {"lit"}
                    and _literal_ok(normalized["left"]["lit"], dtype),
                    "domain_type", "A bound requires a type-compatible literal", "unsupported")
            if dtype in numeric:
                from .exact_values import scaled_number
                scaled_number(normalized["left"]["lit"])
            require(normalized["op"] == "eq" or dtype in {"integer", "numerical", "datetime"},
                    "domain_type", "Ordering bounds require numeric or datetime values", "unsupported")
            if dtype == "datetime":
                normalized["left"] = {"lit": iso_time(normalized["left"]["lit"])}
            return normalized

        expression = domain(expression)
        c["type"], direction_source = "domain_bound", "domain"
    elif declared_type == "cross_sibling_group_sum":
        require(expression.get("op") in INVERSE and len(bindings) == 3 and len(refs) == 2,
                "group_sum_shape", "cross_sibling_group_sum requires 3 bindings and two SUM operands", "unsupported")
        left, right = expression.get("left"), expression.get("right")
        require(_is_agg(left) and left["op"] == "sum" and _is_agg(right) and right["op"] == "sum",
                "group_sum_shape", "cross_sibling_group_sum requires SUM(left) op SUM(right)", "unsupported")
        target = candidates[0]
        expression = orient(left, right, expression["op"], target)
        left_ref, right_ref = col_ref(expression["left"]["arg"]), col_ref(expression["right"]["arg"])
        left_alias, left_table, left_col = resolved[left_ref]
        right_alias, right_table, right_col = resolved[right_ref]
        require(left_alias != right_alias and right_alias == anchor_alias,
                "group_sum_shape", "cross_sibling_group_sum requires two distinct child aliases", "unsupported")
        parent_alias = next(a for a in bindings if a not in {left_alias, right_alias})
        for tbl, col in ((left_table, left_col), (right_table, right_col)):
            require(metadata["tables"][tbl]["columns"][col]["sdtype"] in numeric,
                    "group_type", "Sibling SUM operands must be numeric", "unsupported")
        edges = fk_alias_edges(c["bindings"], c.get("G"), graph)
        left_edges = [e for e in edges if e["source"] == parent_alias and e["target"] == left_alias]
        right_edges = [e for e in edges if e["source"] == parent_alias and e["target"] == right_alias]
        require(len(left_edges) == 1 and len(right_edges) == 1,
                "group_fk", "cross_sibling_group_sum requires two direct parent->child FKs", "unsupported")
        lfk, rfk = left_edges[0]["fk"], right_edges[0]["fk"]
        c["group"] = {
            "kind": "cross_sibling",
            "agg": "sum",
            "op": expression["op"],
            "parent_alias": parent_alias,
            "left_alias": left_alias,
            "right_alias": right_alias,
            "member_alias": right_alias,
            "left_fk_edge_id": lfk["edge_id"],
            "right_fk_edge_id": rfk["edge_id"],
            "fk_edge_id": rfk["edge_id"],
            "left_member_keys": [f"{left_alias}.{col}" for col in lfk["child_columns"]],
            "right_member_keys": [f"{right_alias}.{col}" for col in rfk["child_columns"]],
            "parent_left_keys": [f"{parent_alias}.{col}" for col in lfk["parent_columns"]],
            "parent_right_keys": [f"{parent_alias}.{col}" for col in rfk["parent_columns"]],
            "member_keys": [f"{right_alias}.{col}" for col in rfk["child_columns"]],
            "parent_keys": [f"{parent_alias}.{col}" for col in rfk["parent_columns"]],
            "left_member_primary_key": [f"{left_alias}.{col}" for col in metadata["tables"][left_table]["primary_key"]],
            "member_primary_key": [f"{right_alias}.{col}" for col in metadata["tables"][right_table]["primary_key"]],
            "empty_sum": 0,
            "null_policy": "violation",
        }
        paths.append({"dependency_alias": left_alias, "dependency_column": f"{left_table}.{left_col}",
                      "alias_path": [left_alias, parent_alias, right_alias],
                      "fk_edge_ids": [lfk["edge_id"], rfk["edge_id"]]})
        c["type"], direction_source = "cross_sibling_group_sum", "metadata_fk_group"
    elif declared_type == "arithmetic":
        require(expression.get("op") in INVERSE, "business_operator",
                "Arithmetic constraint requires a comparison operator", "unsupported")
        left, right = expression.get("left"), expression.get("right")
        if len(candidates) > 1:
            scm_edges = single_scm["tables"][anchor_table]["edges"]
            filtered = [cand for cand in candidates if col_ref(left) == cand or col_ref(right) == cand]
            if len(filtered) == 1:
                candidates = filtered
            else:
                scm_filtered = [cand for cand in candidates if all(
                    src == cand or resolved[src][0] != anchor_alias or
                    reachable_path(f"{resolved[src][1]}.{resolved[src][2]}",
                                   f"{anchor_table}.{resolved[cand][2]}", scm_edges)
                    for src in refs)]
                if len(scm_filtered) == 1:
                    candidates = scm_filtered
        require(len(candidates) == 1, "direction_unresolved",
                "Specify anchor_column for arithmetic constraint", "input_error")
        target = candidates[0]
        expression = orient(left, right, expression["op"], target)
        for ref, (_, tbl, col) in resolved.items():
            require(metadata["tables"][tbl]["columns"][col]["sdtype"] in numeric,
                    "business_type", "Arithmetic operands must be numeric", "unsupported")
        if len(bindings) > 1:
            edges = fk_alias_edges(c["bindings"], c.get("G"), graph)
            covered_aliases = {anchor_alias}
            for ref, (dep_alias, dep_table, dep_col) in sorted(resolved.items()):
                if dep_alias == anchor_alias:
                    continue
                path = reachable_path(dep_alias, anchor_alias, edges)
                require(path, "reverse_anchor", "Cross-table arithmetic dependency must be upstream of anchor", "input_error")
                alias_path = [dep_alias] + [e["target"] for e in path]
                covered_aliases.update(alias_path)
                paths.append({"dependency_alias": dep_alias, "dependency_column": f"{dep_table}.{dep_col}",
                              "alias_path": alias_path,
                              "fk_edge_ids": [e["edge_id"] for e in path]})
            for extra_alias in sorted(bindings):
                if extra_alias in covered_aliases:
                    continue
                path = reachable_path(extra_alias, anchor_alias, edges)
                require(path, "business_scope",
                        f"Extra joined alias {extra_alias} must be upstream of anchor {anchor_alias}", "input_error")
                alias_path = [extra_alias] + [e["target"] for e in path]
                covered_aliases.update(alias_path)
                paths.append({"dependency_alias": extra_alias, "dependency_column": None,
                              "alias_path": alias_path,
                              "fk_edge_ids": [e["edge_id"] for e in path]})
        else:
            require(c.get("G") is None, "business_scope", "Single-table arithmetic requires G=null", "unsupported")
        c["type"] = "arithmetic"
        direction_source = "metadata_fk" if len(bindings) > 1 else "arithmetic_anchor"
    else:
        require(expression.get("op") in INVERSE, "business_operator",
                "Only comparisons/equality and group aggregates supported", "unsupported")
        left, right = expression.get("left"), expression.get("right")
        agg_nodes = [node for node in (left, right) if _is_agg(node)]
        require(len(refs) == 2, "business_shape", "Two-column business predicate expected", "unsupported")
        if len(candidates) > 1:
            scm_edges = single_scm["tables"][anchor_table]["edges"]
            candidates = [target for target in candidates if all(
                source == target or reachable_path(f"{resolved[source][1]}.{resolved[source][2]}",
                                                  f"{anchor_table}.{resolved[target][2]}", scm_edges)
                for source in refs)]
        require(len(candidates) == 1, "direction_unresolved",
                "One downstream anchor_column must be determined by the frozen SCM", "input_error")
        target = candidates[0]
        dependency_ref = next(ref for ref in refs if ref != target)
        dep_alias, dep_table, dep_column = resolved[dependency_ref]
        cross_record = dep_alias != anchor_alias
        target_dtype = metadata["tables"][anchor_table]["columns"][resolved[target][2]]["sdtype"]
        dep_dtype = metadata["tables"][dep_table]["columns"][dep_column]["sdtype"]
        if agg_nodes and agg_nodes[0]["op"] == "count":
            require(len(agg_nodes) == 1 and cross_record and len(bindings) == 2,
                    "group_agg_shape", "COUNT requires two bindings with one direct FK", "unsupported")
            edges = fk_alias_edges(c["bindings"], c.get("G"), graph)
            require(len(edges) == 1, "group_fk", "COUNT requires one direct parent->member FK", "unsupported")
            fk_edge = edges[0]
            parent_alias, member_alias = fk_edge["source"], fk_edge["target"]
            require(anchor_alias == parent_alias and target_dtype in numeric,
                    "group_agg_shape", "COUNT anchor must be a numeric parent column", "unsupported")
            expression = orient(left, right, expression["op"], target)
            # Store canonical parent.count op COUNT(member.col) with parent on left, COUNT on right.
            expression = {"op": INVERSE[expression["op"]], "left": expression["right"], "right": expression["left"]}
            fk = fk_edge["fk"]
            member_table = bindings[member_alias]
            c["group"] = {"kind": "parent_child", "agg": "count", "op": expression["op"],
                          "member_alias": member_alias, "parent_alias": parent_alias,
                          "fk_edge_id": fk["edge_id"],
                          "member_keys": [f"{member_alias}.{column}" for column in fk["child_columns"]],
                          "parent_keys": [f"{parent_alias}.{column}" for column in fk["parent_columns"]],
                          "member_primary_key": [f"{member_alias}.{column}" for column in metadata["tables"][member_table]["primary_key"]],
                          "empty_sum": 0, "null_policy": "violation"}
            paths.append({"dependency_alias": member_alias, "dependency_column": f"{member_table}.{dep_column}",
                          "alias_path": [member_alias, parent_alias], "fk_edge_ids": [fk["edge_id"]]})
            c["type"], direction_source = "cross_table_group_agg", "metadata_fk_group"
        else:
            if expression["op"] == "eq" and not agg_nodes and cross_record:
                require((target_dtype in numeric and dep_dtype in numeric) or target_dtype == dep_dtype,
                        "business_type", "Equality operands must have compatible types", "unsupported")
            else:
                require(target_dtype in numeric and dep_dtype in numeric or target_dtype == dep_dtype == "datetime",
                        "business_type", "Compare compatible numeric or datetime columns", "unsupported")
            left_spec = metadata["tables"][dep_table]["columns"][dep_column]
            right_spec = metadata["tables"][anchor_table]["columns"][resolved[target][2]]
            require(left_spec.get("unit") == right_spec.get("unit"), "business_unit",
                    "Comparison operands require compatible metadata units", "unsupported")
            if cross_record:
                require(dep_table != anchor_table, "business_self_join",
                        "Self-FK business rules require a different planning model", "unsupported")
                edges = fk_alias_edges(c["bindings"], c.get("G"), graph)
                path = reachable_path(dep_alias, anchor_alias, edges)
                require(path, "reverse_anchor", "Dependency must be upstream of the FK-owner anchor; reverse-anchored rule rejected", "input_error")
                require(set(bindings) == {dep_alias} | {edge["target"] for edge in path},
                        "business_scope", "Bindings must contain only the business columns' required FK path", "input_error")
                paths.append({"dependency_alias": dep_alias, "dependency_column": f"{dep_table}.{dep_column}",
                              "alias_path": [dep_alias] + [edge["target"] for edge in path],
                              "fk_edge_ids": [edge["edge_id"] for edge in path]})
            else:
                require(len(bindings) == 1 and c.get("G") is None and not agg_nodes,
                        "business_scope", "Single-row rules require one binding and G=null", "unsupported")
                scm_path = reachable_path(f"{dep_table}.{dep_column}", f"{anchor_table}.{resolved[target][2]}",
                                          single_scm["tables"][anchor_table]["edges"])
                require(scm_path,
                        "reverse_anchor", "Single-table direction is absent from the frozen SCM", "input_error")
                paths.append({"dependency_column": f"{dep_table}.{dep_column}", "scm_table": anchor_table,
                              "column_path": [f"{dep_table}.{dep_column}"] + [edge["target"] for edge in scm_path]})
            expression = orient(left, right, expression["op"], target)
            if agg_nodes:
                require(len(agg_nodes) == 1 and cross_record and len(bindings) == 2
                        and col_ref(expression["left"]) == dependency_ref
                        and isinstance(expression["right"], dict) and set(expression["right"]) == {"op", "arg"}
                        and expression["right"].get("op") == "sum" and col_ref(expression["right"]["arg"]) == target
                        and len(path) == 1 and target_dtype in numeric and dep_dtype in numeric,
                        "group_sum_shape", "Use parent.limit op SUM(FK-owner.value), one direct FK only", "unsupported")
                fk = path[0]["fk"]
                if declared_type == "cross_table_group_sum_upper_bound":
                    require(expression["op"] == "ge", "group_sum_shape",
                            "Use parent.limit >= SUM(FK-owner.value), one direct FK only", "unsupported")
                    c["group"] = {"member_alias": anchor_alias, "parent_alias": dep_alias,
                                  "fk_edge_id": fk["edge_id"],
                                  "member_keys": [f"{anchor_alias}.{column}" for column in fk["child_columns"]],
                                  "parent_keys": [f"{dep_alias}.{column}" for column in fk["parent_columns"]],
                                  "member_primary_key": [f"{anchor_alias}.{column}" for column in metadata["tables"][anchor_table]["primary_key"]],
                                  "empty_sum": 0, "null_policy": "violation"}
                    c["type"], direction_source = "cross_table_group_sum_upper_bound", "metadata_fk_group"
                else:
                    c["group"] = {"kind": "parent_child", "agg": "sum", "op": expression["op"],
                                  "member_alias": anchor_alias, "parent_alias": dep_alias,
                                  "fk_edge_id": fk["edge_id"],
                                  "member_keys": [f"{anchor_alias}.{column}" for column in fk["child_columns"]],
                                  "parent_keys": [f"{dep_alias}.{column}" for column in fk["parent_columns"]],
                                  "member_primary_key": [f"{anchor_alias}.{column}" for column in metadata["tables"][anchor_table]["primary_key"]],
                                  "empty_sum": 0, "null_policy": "violation"}
                    c["type"], direction_source = "cross_table_group_agg", "metadata_fk_group"
            else:
                require(col_ref(expression["left"]) == dependency_ref and col_ref(expression["right"]) == target,
                        "business_shape", "Row comparison needs two direct column operands", "unsupported")
                if expression["op"] == "eq":
                    require(cross_record, "business_equality",
                            "Equality across rows requires cross_table_equality", "unsupported")
                    c["type"] = "cross_table_equality"
                else:
                    c["type"] = "cross_table_order" if cross_record else "order"
                direction_source = "metadata_fk" if cross_record else "single_scm"
    require(c["type"] == declared_type, "business_category", "Declared type does not match expression shape", "unsupported")
    anchor_column = f"{anchor_table}.{resolved[target][2]}"
    dependencies = [{"alias": alias, "table": table, "column": column}
                    for ref, (alias, table, column) in resolved.items() if ref != target]
    dependencies.sort(key=lambda item: (item["table"], item["column"], item["alias"]))
    c.update(schema_version="0.3", anchor_alias=anchor_alias, anchor_column=anchor_column,
             dependencies=dependencies, dependency_paths=paths, direction_source=direction_source,
             dependency_convention="right_depends_on_left",
             read_columns=sorted(expression_columns(expression) | expression_columns(c.get("G")) |
                                 set(c["group"]["member_primary_key"] if c["group"] else [])),
             numeric_scale=NUMERIC_SCALE, expression=expression, expression_math=render_expression(expression))
    return c


def _canonical_node(node, alias_map):
    ref = col_ref(node)
    if ref is not None:
        alias, column = ref.split(".")
        return {"col": f"{alias_map[alias]}.{column}"}
    if not isinstance(node, dict):
        return node
    if set(node) == {"lit"}:
        return node
    result = {key: _canonical_node(value, alias_map) if key in {"left", "right", "arg"}
              else [_canonical_node(arg, alias_map) for arg in value] if key == "args" else value
              for key, value in node.items()}
    if result.get("op") in {"le", "lt"}:
        result["left"], result["right"] = result["right"], result["left"]
        result["op"] = INVERSE[result["op"]]
    if result.get("op") in {"eq", "add", "mul"}:
        values = sorted((result["left"], result["right"]), key=lambda value: json.dumps(value, sort_keys=True))
        result["left"], result["right"] = values
    if result.get("op") == "and":
        result["args"] = sorted(result["args"], key=lambda value: json.dumps(value, sort_keys=True))
    if result.get("op") == "in":
        result["values"] = sorted(result["values"], key=lambda value: json.dumps(value, sort_keys=True))
    return result


def constraint_signature(c):
    """Ignore provenance/alias spelling/display text, preserve FK roles and predicates."""
    if c.get("type") in STRUCTURAL:
        return digest({key: c.get(key) for key in
                       ("type", "anchor_table", "columns", "references", "nullable")})
    anchor_alias = c.get("anchor_alias")
    groups = {}
    for binding in c.get("bindings", []):
        if binding["alias"] != anchor_alias:
            groups.setdefault(binding["table"], []).append(binding["alias"])
    require(all(len(values) == 1 for values in groups.values()), "identity_bindings",
            "Business bindings must form an acyclic FK path without repeated tables", "unsupported")
    alias_map = {anchor_alias: "b0"}
    table_map = {"b0": c["anchor_table"]}
    for table in sorted(groups):
        alias = groups[table][0]
        label = f"b{len(alias_map)}"
        alias_map[alias], table_map[label] = label, table
    group = copy.deepcopy(c.get("group"))
    if group:
        for key in ("member_alias", "parent_alias", "left_alias", "right_alias"):
            if key in group and group[key] in alias_map:
                group[key] = alias_map[group[key]]
        for key in ("member_keys", "parent_keys", "member_primary_key",
                    "left_member_keys", "right_member_keys",
                    "parent_left_keys", "parent_right_keys", "left_member_primary_key"):
            if key in group:
                group[key] = [f"{alias_map[ref.split('.')[0]]}.{ref.split('.')[1]}" for ref in group[key]]
    identity = {"type": c["type"], "bindings": table_map,
                "G": _canonical_node(c.get("G"), alias_map),
                "expression": _canonical_node(c["expression"], alias_map),
                "anchor_column": c.get("anchor_column"), "group": group, "numeric_scale": c.get("numeric_scale")}
    return digest(identity)
