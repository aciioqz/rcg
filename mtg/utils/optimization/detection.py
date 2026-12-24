"""O3: bulk violation detection with on-demand lazy instance materialization."""
from __future__ import annotations

import csv
import json
import operator
import os
import sqlite3
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ..core import PipelineError, digest, require
from ..data import ORIGIN, ROW_ID
from ..dependency import BUSINESS_TYPES, GROUP_TYPES, _literal_ok, col_ref, expression_columns
from ..exact_values import runtime_value
from ..run_logging import log_artifact
from ..single_scm import key_columns
from ..validation import (evaluate_group_agg_runtime, evaluate_group_sum_runtime,
                          evaluate_runtime_predicate, evaluate_sibling_sum_runtime)


CSV_HEADER = ("table", "key", "id", "column", "constraint_id",
              "dependency_table", "dependency_key", "dependency_id", "dependency_column")
_BINARY_OPS = {"eq": operator.eq, "le": operator.le, "lt": operator.lt,
               "ge": operator.ge, "gt": operator.gt}


@dataclass(frozen=True)
class RecordBinding:
    alias: str
    table: str
    primary_key: tuple


@dataclass(frozen=True)
class ConstraintInstance:
    id: str
    constraint_id: str
    bindings: tuple
    members: tuple
    fk_edge_ids: tuple
    business_cells: frozenset
    read_cells: frozenset
    actual_values: object
    satisfied: bool
    group_evaluation: object = None


class RuntimeColumnCache:
    """Lazily convert referenced candidate columns to exact runtime values once per column."""

    def __init__(self, db, metadata):
        self.db = db
        self.metadata = metadata
        self._cols = {}

    def column(self, table, col):
        key = (table, col)
        values = self._cols.get(key)
        if values is None:
            dtype = self.metadata["tables"][table]["columns"][col]["sdtype"]
            values = [runtime_value(row[col], dtype) for row in self.db[table]]
            self._cols[key] = values
        return values


def _compile_domain_node(node, ref, dtype):
    op = node["op"]
    if op == "and":
        children = tuple(_compile_domain_node(arg, ref, dtype) for arg in node["args"])
        return lambda val: all(fn(val) for fn in children)
    if op == "in":
        allowed = frozenset(runtime_value(v, dtype) for v in node["values"])
        return lambda val: val is not None and val in allowed
    op_fn = _BINARY_OPS[op]
    left_ref, right_ref = col_ref(node["left"]), col_ref(node["right"])
    if left_ref == ref:
        lit = node["right"]["lit"]
        require(_literal_ok(lit, dtype), "literal_type", "Type-compatible literal required", "unsupported")
        bound = runtime_value(lit, dtype)
        return lambda val: val is not None and op_fn(val, bound)
    lit = node["left"]["lit"]
    require(_literal_ok(lit, dtype), "literal_type", "Type-compatible literal required", "unsupported")
    bound = runtime_value(lit, dtype)
    return lambda val: val is not None and op_fn(bound, val)


def _compile_ordinary_rule(rule, metadata):
    """Compile an ordinary business rule into a fast exact runtime evaluator."""
    aliases = {b["alias"]: b["table"] for b in rule["bindings"]}
    expr = rule["expression"]
    if rule["type"] == "domain_bound":
        ref = next(iter(expression_columns(expr)))
        alias, col = ref.split(".")
        table = aliases[alias]
        dtype = metadata["tables"][table]["columns"][col]["sdtype"]
        return {"mode": "domain", "alias": alias, "table": table, "col": col,
                "eval": _compile_domain_node(expr, ref, dtype)}
    if rule["type"] == "arithmetic":
        refs = sorted(expression_columns(expr))
        dtypes = {ref: metadata["tables"][aliases[ref.split(".")[0]]]["columns"][ref.split(".")[1]]["sdtype"]
                  for ref in refs}
        return {"mode": "expr", "expression": expr, "refs": refs, "aliases": aliases, "dtypes": dtypes}
    op = expr["op"]
    require(op in _BINARY_OPS, "expression", f"Unsupported comparison op {op}", "unsupported")
    left_ref, right_ref = col_ref(expr["left"]), col_ref(expr["right"])
    la, lc = left_ref.split(".")
    ra, rc = right_ref.split(".")
    lt, rt = aliases[la], aliases[ra]
    lspec = metadata["tables"][lt]["columns"][lc]
    rspec = metadata["tables"][rt]["columns"][rc]
    require(lspec.get("unit") == rspec.get("unit"), "comparison_unit",
            "Incompatible metadata units", "unsupported")
    op_fn = _BINARY_OPS[op]
    return {"mode": "pair", "left": (la, lt, lc), "right": (ra, rt, rc), "op": op_fn}


def _rule_business_columns(rule):
    cols = {(rule["anchor_table"], rule["anchor_column"].split(".")[1])}
    for dep in rule["dependencies"]:
        cols.add((dep["table"], dep["column"]))
    return cols


def _row(context, binding):
    return context.candidate_db[binding.table][context.pk_index[binding.table][binding.primary_key]]


def _cell(ref, bindings):
    alias, column = ref.split(".")
    binding = bindings[alias]
    return binding.table, binding.primary_key, column


def _value(context, cell):
    table, primary, column = cell
    return context.candidate_db[table][context.pk_index[table][primary]][column]


def _check_structure(context, check):
    require(set(context.candidate_db) == set(context.D0), "optimization_detection_structure",
            "Candidate table set differs from D0")
    for table, baseline in context.D0.items():
        rows = context.candidate_db[table]
        require(len(rows) == len(baseline), "optimization_detection_structure",
                f"Candidate row count differs from D0: {table}")
        protected = key_columns(context.metadata, table) | {ROW_ID, ORIGIN}
        for idx, (old, row) in enumerate(zip(baseline, rows)):
            if (idx & 511) == 0:
                check()
            require(all(row[column] == old[column] for column in protected),
                    "optimization_detection_structure", f"Fixed keys or row identity changed: {table}")


def _schedule(context, static_plan):
    """Use both DAGs for placement; predicates and FK paths remain in the original IR."""
    rules = {rule["id"]: rule for rule in context.accepted_constraints}
    require(len(rules) == len(context.accepted_constraints), "optimization_detection_rules",
            "Duplicate accepted constraint IDs")
    table_order = static_plan.table_graph.topological_order
    require(set(table_order) == set(context.metadata["tables"]) and
            len(table_order) == len(set(table_order)), "optimization_detection_graph",
            "Table order must cover all metadata tables exactly once")
    columns = {node["name"]: set(node["constraint_ids"]) for node in static_plan.column_graph.nodes}
    ranks = {name: index for index, name in enumerate(static_plan.column_graph.topological_order)}
    tables = {node["name"]: set(node["constraint_ids"]) for node in static_plan.table_graph.nodes}
    for cid, rule in rules.items():
        require(rule["status"] == "accepted" and rule["type"] in BUSINESS_TYPES,
                "optimization_detection_rules", f"Invalid O1 accepted business constraint: {cid}")
        refs = {rule["anchor_column"]} | {f"{d['table']}.{d['column']}" for d in rule["dependencies"]}
        require(all(cid in columns.get(ref, ()) and ref in ranks for ref in refs),
                "optimization_detection_graph", f"Accepted constraint missing from column graph: {cid}")
    scheduled, seen = [], set()
    for table in table_order:
        owned = [rules[cid] for cid in tables.get(table, ()) if cid in rules
                 and rules[cid]["anchor_table"] == table and cid not in seen]
        for rule in sorted(owned, key=lambda rule: (ranks[rule["anchor_column"]], rule["id"])):
            scheduled.append(rule)
            seen.add(rule["id"])
    require(seen == set(rules), "optimization_detection_graph",
            f"Accepted constraints missing from their downstream table nodes: {sorted(set(rules) - seen)}")
    return scheduled


def _resolve_ordinary_binding(context, rule, anchor_pk):
    """Resolve the unique FK-ancestor binding for an anchor primary key, or None if nullable FK is NULL."""
    anchor = rule["anchor_alias"]
    bindings = {anchor: RecordBinding(anchor, rule["anchor_table"], anchor_pk)}
    if len(rule["bindings"]) == 1:
        return bindings
    aliases = {binding["alias"]: binding["table"] for binding in rule["bindings"]}
    for path in rule["dependency_paths"]:
        if "fk_edge_ids" not in path:
            continue
        alias_path, edge_ids = path["alias_path"], path["fk_edge_ids"]
        for index in range(len(edge_ids) - 1, -1, -1):
            child = bindings[alias_path[index + 1]]
            parent_key = context.fk_forward[edge_ids[index]][child.primary_key]
            if parent_key is None:  # Legal nullable FK: no ordinary INNER JOIN instance.
                return None
            parent_alias = alias_path[index]
            require(parent_key in context.pk_index[aliases[parent_alias]],
                    "optimization_detection_structure", f"Missing FK parent: {edge_ids[index]}")
            bindings[parent_alias] = RecordBinding(parent_alias, aliases[parent_alias], parent_key)
    require(set(bindings) == set(aliases), "optimization_incomplete_binding",
            f"Incomplete binding for {rule['id']}: missing {sorted(set(aliases) - set(bindings))}",
            "blocked_input")
    return bindings


def _make_instance(context, rule, bindings, members, satisfied, check, evaluation=None):
    group = rule.get("group")
    is_count = bool(group and group.get("agg") == "count")
    roles = ({**bindings, member.alias: member} for member in members) if members else (bindings,)
    business, reads = set(), set()
    for idx, role in enumerate(roles):
        if (idx & 511) == 0:
            check()
        if not is_count:
            for dep in rule["dependencies"]:
                if dep["alias"] in role:
                    business.add(_cell(f"{dep['alias']}.{dep['column']}", role))
        if rule["anchor_alias"] in role:
            business.add(_cell(f"{rule['anchor_alias']}.{rule['anchor_column'].split('.')[1]}", role))
        reads.update(_cell(ref, role) for ref in rule["read_columns"] if ref.split('.')[0] in role)
    require(all(cell in context.cell_registry for cell in business | reads),
            "optimization_detection_cell", f"Unregistered cell in constraint {rule['id']}")
    identity = [[b.alias, b.table, b.primary_key] for _, b in sorted(bindings.items())]
    if group and group.get("kind") == "cross_sibling":
        edges = (group["left_fk_edge_id"], group["right_fk_edge_id"])
    elif group:
        edges = (group["fk_edge_id"],)
    else:
        edges = tuple(edge for path in rule["dependency_paths"] for edge in path.get("fk_edge_ids", ()))
    return ConstraintInstance("I_" + digest([rule["id"], identity]), rule["id"],
        tuple(bindings[a] for a in sorted(bindings)), tuple(members), edges,
        frozenset(business), frozenset(reads),
        MappingProxyType({cell: _value(context, cell) for cell in business}),
        bool(satisfied), MappingProxyType(evaluation) if evaluation is not None else None)


def _eval_ordinary_binding(compiled, bindings, pk_index, runtime_cache):
    if compiled["mode"] == "domain":
        b = bindings[compiled["alias"]]
        val = runtime_cache.column(compiled["table"], compiled["col"])[pk_index[compiled["table"]][b.primary_key]]
        return bool(compiled["eval"](val))
    if compiled["mode"] == "expr":
        values = {}
        for ref in compiled["refs"]:
            alias, col = ref.split(".")
            tbl = compiled["aliases"][alias]
            values[ref] = runtime_cache.column(tbl, col)[pk_index[tbl][bindings[alias].primary_key]]
        return bool(evaluate_runtime_predicate(compiled["expression"], values, compiled["dtypes"]))
    la, lt, lc = compiled["left"]
    ra, rt, rc = compiled["right"]
    lv = runtime_cache.column(lt, lc)[pk_index[lt][bindings[la].primary_key]]
    rv = runtime_cache.column(rt, rc)[pk_index[rt][bindings[ra].primary_key]]
    return lv is not None and rv is not None and bool(compiled["op"](lv, rv))


def _build_group_instance(context, rule, parent_pk, runtime_cache, check):
    group = rule["group"]
    aliases = {b["alias"]: b["table"] for b in rule["bindings"]}
    if group.get("kind") == "cross_sibling":
        parent_alias = group["parent_alias"]
        left_alias, right_alias = group["left_alias"], group["right_alias"]
        parent_table, left_table, right_table = aliases[parent_alias], aliases[left_alias], aliases[right_alias]
        left_col = col_ref(rule["expression"]["left"]["arg"]).split(".")[1]
        right_col = col_ref(rule["expression"]["right"]["arg"]).split(".")[1]
        left_vals = runtime_cache.column(left_table, left_col)
        right_vals = runtime_cache.column(right_table, right_col)
        l_pk_idx, r_pk_idx = context.pk_index[left_table], context.pk_index[right_table]
        lkeys = context.fk_reverse[group["left_fk_edge_id"]][parent_pk]
        rkeys = context.fk_reverse[group["right_fk_edge_id"]][parent_pk]
        parent = RecordBinding(parent_alias, parent_table, parent_pk)
        members = (tuple(RecordBinding(left_alias, left_table, k) for k in lkeys)
                   + tuple(RecordBinding(right_alias, right_table, k) for k in rkeys))
        lvals = [left_vals[l_pk_idx[k]] for k in lkeys]
        rvals = [right_vals[r_pk_idx[k]] for k in rkeys]
        evaluation = evaluate_sibling_sum_runtime(lvals, rvals, op=group["op"])
        return _make_instance(context, rule, {parent_alias: parent}, members,
                              evaluation["satisfied"], check, evaluation)
    parent_alias, member_alias = group["parent_alias"], group["member_alias"]
    parent_table, member_table = aliases[parent_alias], aliases[member_alias]
    agg = group.get("agg", "sum")
    op = group.get("op", "ge")
    parent_col = col_ref(rule["expression"]["left"]).split('.')[1]
    member_col = col_ref(rule["expression"]["right"]["arg"]).split('.')[1]
    parent_vals = runtime_cache.column(parent_table, parent_col)
    member_pk_index = context.pk_index[member_table]

    parent = RecordBinding(parent_alias, parent_table, parent_pk)
    keys = context.fk_reverse[group["fk_edge_id"]][parent_pk]
    require(len(keys) == len(set(keys)), "optimization_detection_group",
            f"Duplicate physical group member: {rule['id']}")
    members = tuple(RecordBinding(member_alias, member_table, key) for key in keys)
    if agg == "count":
        values = [0] * len(keys)
    else:
        member_vals = runtime_cache.column(member_table, member_col)
        values = [member_vals[member_pk_index[key]] for key in keys]
    limit_val = parent_vals[context.pk_index[parent_table][parent_pk]]
    evaluation = evaluate_group_agg_runtime(limit_val, values, agg=agg, op=op)
    return _make_instance(context, rule, {parent_alias: parent}, members,
                          evaluation["satisfied"], check, evaluation)


def audit_rule_instances(context, rule, runtime_cache, check, *, closure=None,
                         materialize_all=False, max_materialized=None):
    """Evaluate every binding/group of rule in pure Python; materialize only needed instances.

    Returns (total_instances, materialized_instances) where materialized_instances contains:
    - all bindings/groups when materialize_all=True;
    - otherwise only violated instances plus any instance whose business_cells intersect closure.
    """
    closure_by_col = defaultdict(set)
    if closure:
        for table, pk, col in closure:
            closure_by_col[(table, col)].add(pk)

    pk_index = context.pk_index
    total = 0
    materialized = []

    def append_materialized(instance):
        if max_materialized is not None:
            require(len(materialized) < max_materialized, "optimization_max_instances",
                    "Constraint instance budget exceeded", "budget_exhausted")
        materialized.append(instance)

    if rule["type"] in GROUP_TYPES:
        group = rule["group"]
        aliases = {b["alias"]: b["table"] for b in rule["bindings"]}
        if group.get("kind") == "cross_sibling":
            parent_alias = group["parent_alias"]
            left_alias, right_alias = group["left_alias"], group["right_alias"]
            parent_table, left_table, right_table = aliases[parent_alias], aliases[left_alias], aliases[right_alias]
            left_col = col_ref(rule["expression"]["left"]["arg"]).split(".")[1]
            right_col = col_ref(rule["expression"]["right"]["arg"]).split(".")[1]
            left_vals = runtime_cache.column(left_table, left_col)
            right_vals = runtime_cache.column(right_table, right_col)
            l_pk_idx, r_pk_idx = pk_index[left_table], pk_index[right_table]
            l_rev = context.fk_reverse[group["left_fk_edge_id"]]
            r_rev = context.fk_reverse[group["right_fk_edge_id"]]
            l_closure = closure_by_col.get((left_table, left_col))
            r_closure = closure_by_col.get((right_table, right_col))
            for idx, parent_pk in enumerate(pk_index[parent_table]):
                if (idx & 511) == 0:
                    check()
                lkeys, rkeys = l_rev[parent_pk], r_rev[parent_pk]
                lvals = [left_vals[l_pk_idx[k]] for k in lkeys]
                rvals = [right_vals[r_pk_idx[k]] for k in rkeys]
                evaluation = evaluate_sibling_sum_runtime(lvals, rvals, op=group["op"])
                total += 1
                satisfied = evaluation["satisfied"]
                touches = False
                if not materialize_all and satisfied and closure:
                    if (l_closure and any(k in l_closure for k in lkeys)) or (r_closure and any(k in r_closure for k in rkeys)):
                        touches = True
                if materialize_all or not satisfied or touches:
                    parent = RecordBinding(parent_alias, parent_table, parent_pk)
                    members = (tuple(RecordBinding(left_alias, left_table, k) for k in lkeys)
                               + tuple(RecordBinding(right_alias, right_table, k) for k in rkeys))
                    append_materialized(_make_instance(
                        context, rule, {parent_alias: parent}, members, satisfied, check, evaluation))
            return total, materialized
        parent_alias, member_alias = group["parent_alias"], group["member_alias"]
        parent_table, member_table = aliases[parent_alias], aliases[member_alias]
        agg = group.get("agg", "sum")
        op = group.get("op", "ge")
        parent_col = col_ref(rule["expression"]["left"]).split('.')[1]
        member_col = col_ref(rule["expression"]["right"]["arg"]).split('.')[1]
        parent_vals = runtime_cache.column(parent_table, parent_col)
        member_vals = None if agg == "count" else runtime_cache.column(member_table, member_col)
        member_pk_index = pk_index[member_table]
        fk_reverse = context.fk_reverse[group["fk_edge_id"]]
        p_closure = closure_by_col.get((parent_table, parent_col))
        m_closure = None if agg == "count" else closure_by_col.get((member_table, member_col))

        for idx, (parent_pk, parent_row_idx) in enumerate(pk_index[parent_table].items()):
            if (idx & 511) == 0:
                check()
            keys = fk_reverse[parent_pk]
            if len(keys) > 1:
                require(len(keys) == len(set(keys)), "optimization_detection_group",
                        f"Duplicate physical group member: {rule['id']}")
            values = [0] * len(keys) if agg == "count" else [member_vals[member_pk_index[k]] for k in keys]
            evaluation = evaluate_group_agg_runtime(parent_vals[parent_row_idx], values, agg=agg, op=op)
            total += 1
            satisfied = evaluation["satisfied"]
            touches = False
            if not materialize_all and satisfied and closure:
                if p_closure and parent_pk in p_closure:
                    touches = True
                elif m_closure and any(k in m_closure for k in keys):
                    touches = True
            if materialize_all or not satisfied or touches:
                parent = RecordBinding(parent_alias, parent_table, parent_pk)
                members = tuple(RecordBinding(member_alias, member_table, k) for k in keys)
                append_materialized(_make_instance(
                    context, rule, {parent_alias: parent}, members, satisfied, check, evaluation))
        return total, materialized

    compiled = _compile_ordinary_rule(rule, context.metadata)
    anchor_table = rule["anchor_table"]
    anchor_alias = rule["anchor_alias"]
    anchor_pk_index = pk_index[anchor_table]

    if compiled["mode"] == "domain":
        col = compiled["col"]
        col_vals = runtime_cache.column(anchor_table, col)
        eval_fn = compiled["eval"]
        c_pks = closure_by_col.get((anchor_table, col))
        for idx, (primary, row_idx) in enumerate(anchor_pk_index.items()):
            if (idx & 511) == 0:
                check()
            satisfied = bool(eval_fn(col_vals[row_idx]))
            total += 1
            if materialize_all or not satisfied or (c_pks and primary in c_pks):
                bindings = {anchor_alias: RecordBinding(anchor_alias, anchor_table, primary)}
                append_materialized(_make_instance(context, rule, bindings, (), satisfied, check))
        return total, materialized

    if compiled["mode"] == "expr":
        ref_cols = [(ref, ref.split(".")[0], compiled["aliases"][ref.split(".")[0]], ref.split(".")[1])
                    for ref in compiled["refs"]]
        for idx, primary in enumerate(anchor_pk_index):
            if (idx & 511) == 0:
                check()
            bindings = _resolve_ordinary_binding(context, rule, primary)
            if bindings is None:
                continue
            satisfied = _eval_ordinary_binding(compiled, bindings, pk_index, runtime_cache)
            total += 1
            touches = False
            if not materialize_all and satisfied and closure:
                touches = any((closure_by_col.get((tbl, col)) and bindings[alias].primary_key in closure_by_col[(tbl, col)])
                              for _, alias, tbl, col in ref_cols)
            if materialize_all or not satisfied or touches:
                append_materialized(_make_instance(context, rule, bindings, (), satisfied, check))
        return total, materialized

    la, lt, lc = compiled["left"]
    ra, rt, rc = compiled["right"]
    left_vals = runtime_cache.column(lt, lc)
    right_vals = runtime_cache.column(rt, rc)
    op_fn = compiled["op"]
    l_closure = closure_by_col.get((lt, lc))
    r_closure = closure_by_col.get((rt, rc))

    if len(rule["bindings"]) == 1:
        for idx, (primary, row_idx) in enumerate(anchor_pk_index.items()):
            if (idx & 511) == 0:
                check()
            lv, rv = left_vals[row_idx], right_vals[row_idx]
            satisfied = lv is not None and rv is not None and bool(op_fn(lv, rv))
            total += 1
            touches = bool((l_closure and primary in l_closure) or (r_closure and primary in r_closure))
            if materialize_all or not satisfied or touches:
                bindings = {anchor_alias: RecordBinding(anchor_alias, anchor_table, primary)}
                append_materialized(_make_instance(context, rule, bindings, (), satisfied, check))
        return total, materialized

    # Cross-table ordinary rule: walk fk_forward along the directed FK dependency path.
    aliases = {b["alias"]: b["table"] for b in rule["bindings"]}
    path = rule["dependency_paths"][0]
    alias_path, edge_ids = path["alias_path"], path["fk_edge_ids"]
    hop_count = len(edge_ids)

    if hop_count == 1:
        # Fast path for direct 1-hop cross-table rules (dominant case).
        parent_alias = alias_path[0]
        parent_table = aliases[parent_alias]
        fk_fwd = context.fk_forward[edge_ids[0]]
        parent_pk_index = pk_index[parent_table]
        edge_id = edge_ids[0]
        left_is_parent = la == parent_alias
        for idx, (primary, row_idx) in enumerate(anchor_pk_index.items()):
            if (idx & 511) == 0:
                check()
            parent_pk = fk_fwd[primary]
            if parent_pk is None:
                continue
            parent_idx = parent_pk_index.get(parent_pk)
            require(parent_idx is not None, "optimization_detection_structure",
                    f"Missing FK parent: {edge_id}")
            lv = left_vals[parent_idx] if left_is_parent else left_vals[row_idx]
            rv = right_vals[row_idx] if left_is_parent else right_vals[parent_idx]
            satisfied = lv is not None and rv is not None and bool(op_fn(lv, rv))
            total += 1
            touches = False
            if not materialize_all and satisfied and closure:
                l_pk = parent_pk if left_is_parent else primary
                r_pk = primary if left_is_parent else parent_pk
                touches = bool((l_closure and l_pk in l_closure) or (r_closure and r_pk in r_closure))
            if materialize_all or not satisfied or touches:
                bindings = {
                    anchor_alias: RecordBinding(anchor_alias, anchor_table, primary),
                    parent_alias: RecordBinding(parent_alias, parent_table, parent_pk),
                }
                append_materialized(_make_instance(context, rule, bindings, (), satisfied, check))
        return total, materialized

    # Multi-hop cross-table rule.
    left_pk_index = pk_index[lt]
    right_pk_index = pk_index[rt]
    for idx, primary in enumerate(anchor_pk_index):
        if (idx & 511) == 0:
            check()
        bindings = _resolve_ordinary_binding(context, rule, primary)
        if bindings is None:
            continue
        l_pk = bindings[la].primary_key
        r_pk = bindings[ra].primary_key
        lv = left_vals[left_pk_index[l_pk]]
        rv = right_vals[right_pk_index[r_pk]]
        satisfied = lv is not None and rv is not None and bool(op_fn(lv, rv))
        total += 1
        touches = bool((l_closure and l_pk in l_closure) or (r_closure and r_pk in r_closure))
        if materialize_all or not satisfied or touches:
            append_materialized(_make_instance(context, rule, bindings, (), satisfied, check))
    return total, materialized


class InstanceIndex:
    """Lazy constraint instance index: stores violated instances upfront, materializes neighbors on demand."""

    def __init__(self, context, scheduled, runtime_cache, initial_instances, check):
        self._context = context
        self._scheduled = tuple(scheduled)
        self._runtime_cache = runtime_cache
        self._compiled = {
            rule["id"]: _compile_ordinary_rule(rule, context.metadata)
            for rule in self._scheduled
            if rule["type"] not in GROUP_TYPES
        }
        self._rules_by_col = defaultdict(list)
        for rule in self._scheduled:
            for col_key in _rule_business_columns(rule):
                self._rules_by_col[col_key].append(rule)

        self._instances = {}
        self._by_key = {}
        self._cell_cache = {}
        self._all_materialized = False
        self._ordered_all_ids = None

        for rule_id, owner_pk, instance in initial_instances:
            check()
            self._instances[instance.id] = instance
            self._by_key[(rule_id, owner_pk)] = instance

    def __len__(self):
        return len(self._instances)

    def materialized(self):
        return tuple(self._instances.values())

    def _register(self, rule_id, owner_pk, instance):
        existing = self._by_key.get((rule_id, owner_pk))
        if existing is not None:
            return existing
        require(instance.id not in self._instances, "optimization_detection_instance",
                f"Duplicate instance: {instance.id}")
        require(len(self._instances) < self._context.budget.limits["max_instances"],
                "optimization_max_instances", "Constraint instance budget exceeded", "budget_exhausted")
        self._instances[instance.id] = instance
        self._by_key[(rule_id, owner_pk)] = instance
        self._context.budget.counters["instances"] = len(self._instances)
        return instance

    def _get_or_build_ordinary(self, rule, anchor_pk, bindings=None):
        key = (rule["id"], anchor_pk)
        existing = self._by_key.get(key)
        if existing is not None:
            return existing
        if bindings is None:
            bindings = _resolve_ordinary_binding(self._context, rule, anchor_pk)
            if bindings is None:
                return None
        satisfied = _eval_ordinary_binding(
            self._compiled[rule["id"]], bindings, self._context.pk_index, self._runtime_cache)
        instance = _make_instance(self._context, rule, bindings, (), satisfied, self._context.budget.check)
        return self._register(rule["id"], anchor_pk, instance)

    def _get_or_build_group(self, rule, parent_pk):
        key = (rule["id"], parent_pk)
        existing = self._by_key.get(key)
        if existing is not None:
            return existing
        instance = _build_group_instance(
            self._context, rule, parent_pk, self._runtime_cache, self._context.budget.check)
        return self._register(rule["id"], parent_pk, instance)

    def _materialize_all(self):
        if self._all_materialized:
            return
        ordered_ids = []
        for rule in self._scheduled:
            self._context.budget.check()
            if rule["type"] in GROUP_TYPES:
                aliases = {b["alias"]: b["table"] for b in rule["bindings"]}
                parent_table = aliases[rule["group"]["parent_alias"]]
                for idx, parent_pk in enumerate(self._context.pk_index[parent_table]):
                    if (idx & 511) == 0:
                        self._context.budget.check()
                    inst = self._get_or_build_group(rule, parent_pk)
                    ordered_ids.append(inst.id)
            else:
                for idx, anchor_pk in enumerate(self._context.pk_index[rule["anchor_table"]]):
                    if (idx & 511) == 0:
                        self._context.budget.check()
                    inst = self._get_or_build_ordinary(rule, anchor_pk)
                    if inst is not None:
                        ordered_ids.append(inst.id)
        self._ordered_all_ids = tuple(ordered_ids)
        self._all_materialized = True

    def iter_all(self):
        self._materialize_all()
        return (self._instances[iid] for iid in self._ordered_all_ids)

    def get(self, instance_id):
        if instance_id in self._instances:
            return self._instances[instance_id]
        self._materialize_all()
        return self._instances[instance_id]

    def for_cell(self, cell):
        cached = self._cell_cache.get(cell)
        if cached is not None:
            return tuple(self._instances[iid] for iid in cached)
        table, primary_key, column = cell
        rules = self._rules_by_col.get((table, column))
        if not rules or primary_key not in self._context.pk_index.get(table, ()):
            self._cell_cache[cell] = ()
            return ()

        found_ids = []
        seen_ids = set()

        def collect(inst):
            if inst is not None and cell in inst.business_cells and inst.id not in seen_ids:
                seen_ids.add(inst.id)
                found_ids.append(inst.id)

        for rule in rules:
            self._context.budget.check()
            if rule["type"] in GROUP_TYPES:
                group = rule["group"]
                aliases = {b["alias"]: b["table"] for b in rule["bindings"]}
                if group.get("kind") == "cross_sibling":
                    if table == aliases[group["left_alias"]]:
                        parent_pk = self._context.fk_forward[group["left_fk_edge_id"]][primary_key]
                        if parent_pk is not None:
                            collect(self._get_or_build_group(rule, parent_pk))
                    if table == aliases[group["right_alias"]]:
                        parent_pk = self._context.fk_forward[group["right_fk_edge_id"]][primary_key]
                        if parent_pk is not None:
                            collect(self._get_or_build_group(rule, parent_pk))
                else:
                    parent_table = aliases[group["parent_alias"]]
                    if table == parent_table:
                        collect(self._get_or_build_group(rule, primary_key))
                    else:
                        parent_pk = self._context.fk_forward[group["fk_edge_id"]][primary_key]
                        if parent_pk is not None:
                            collect(self._get_or_build_group(rule, parent_pk))
            elif len(rule["bindings"]) == 1:
                collect(self._get_or_build_ordinary(rule, primary_key))
            else:
                aliases = {b["alias"]: b["table"] for b in rule["bindings"]}
                if table == rule["anchor_table"]:
                    collect(self._get_or_build_ordinary(rule, primary_key))
                for path in rule["dependency_paths"]:
                    if "fk_edge_ids" not in path:
                        continue
                    alias_path, edge_ids = path["alias_path"], path["fk_edge_ids"]
                    dep_alias = alias_path[0]
                    if table == aliases[dep_alias]:
                        # Walk down fk_reverse from the dependency ancestor to all matching anchor rows.
                        frontier = [{dep_alias: RecordBinding(dep_alias, aliases[dep_alias], primary_key)}]
                        for step_idx, eid in enumerate(edge_ids):
                            parent_a = alias_path[step_idx]
                            child_a = alias_path[step_idx + 1]
                            child_table = aliases[child_a]
                            rev = self._context.fk_reverse[eid]
                            nxt = []
                            for partial in frontier:
                                for child_idx, child_pk in enumerate(rev.get(partial[parent_a].primary_key, ())):
                                    if (child_idx & 511) == 0:
                                        self._context.budget.check()
                                    nxt.append({**partial, child_a: RecordBinding(child_a, child_table, child_pk)})
                            frontier = nxt
                            if not frontier:
                                break
                        anchor_alias = rule["anchor_alias"]
                        for idx, bindings in enumerate(frontier):
                            if (idx & 511) == 0:
                                self._context.budget.check()
                            collect(self._get_or_build_ordinary(rule, bindings[anchor_alias].primary_key))

        result_ids = tuple(found_ids)
        self._cell_cache[cell] = result_ids
        return tuple(self._instances[iid] for iid in result_ids)


@dataclass(frozen=True)
class DetectionResult:
    static_plan: object
    instances: InstanceIndex
    violated_instance_ids: tuple
    seed_cells: frozenset
    fixed_boundary_conflicts: tuple
    initial_report: dict
    violated_cells_path: Path
    candidate_digest: str = ""


def _csv_rows(context, rule, instance, check):
    bindings = {b.alias: b for b in instance.bindings}
    roles = ({**bindings, member.alias: member} for member in instance.members) if instance.members else (bindings,)
    for idx, role in enumerate(roles):
        if (idx & 511) == 0:
            check()
        anchor_ref = f"{rule['anchor_alias']}.{rule['anchor_column'].split('.')[1]}"
        if rule["anchor_alias"] in role:
            anchor = _cell(anchor_ref, role)
        elif instance.business_cells:
            anchor = next(iter(instance.business_cells))
        else:
            continue
        dependencies = [_cell(f"{d['alias']}.{d['column']}", role) for d in rule["dependencies"] if d["alias"] in role]
        # A violated empty SUM group has only the parent cell, without a member endpoint.
        dependencies = [cell for cell in dependencies if cell != anchor] or [None]
        for dependency in dependencies:
            def fields(cell):
                if cell is None:
                    return "", "", "", ""
                table, primary, column = cell
                keys = context.metadata["tables"][table]["primary_key"]
                if len(keys) == 1:
                    return table, keys[0], str(primary[0]), column
                return (table, json.dumps(keys, ensure_ascii=False, separators=(",", ":")),
                        json.dumps(primary, ensure_ascii=False, separators=(",", ":")), column)
            yield (*fields(anchor), rule["id"], *fields(dependency))


def _write_csv(context, rows, check, table_order):
    root = Path(context.paths["output"])
    root.mkdir(parents=True, exist_ok=True)
    path = root / "violated_cells.csv"
    with tempfile.TemporaryDirectory(prefix=".violated-cells-", dir=root) as directory:
        staged = Path(directory) / path.name
        with staged.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_HEADER)
            ranks = {table: index for index, table in enumerate(table_order)}
            for idx, row in enumerate(sorted(rows, key=lambda row: (ranks[row[0]], row[1:]))):
                if (idx & 511) == 0:
                    check()
                writer.writerow(row)
        check()
        os.replace(staged, path)
    log_artifact(path)
    return path


def detect_violations(context, static_plan, *, on_phase=None) -> DetectionResult:
    """Run O3 via bulk violation detection; materialize satisfied closure instances lazily in O4."""
    deadline = time.monotonic() + context.budget.limits["binding_timeout_seconds"]

    def check():
        context.budget.check()
        require(time.monotonic() <= deadline, "optimization_binding_timeout",
                "Constraint binding timeout exceeded", "budget_exhausted")

    try:
        check()
        if on_phase is not None:
            on_phase("structure")
        _check_structure(context, check)
        scheduled = _schedule(context, static_plan)
        runtime_cache = RuntimeColumnCache(context.candidate_db, context.metadata)
        initial_entries = []
        seen_ids = set()
        violated, seeds, conflicts, reports, csv_rows = [], set(), [], {}, set()
        total_instances = 0

        for rule in scheduled:
            check()
            if on_phase is not None:
                on_phase("rule_" + rule["id"])
            remaining_budget = context.budget.limits["max_instances"] - len(seen_ids)
            total, violated_for_rule = audit_rule_instances(
                context, rule, runtime_cache, check, materialize_all=False,
                max_materialized=remaining_budget)
            total_instances += total
            witnesses = []
            owner_alias = rule["group"]["parent_alias"] if rule["group"] else rule["anchor_alias"]
            for instance in violated_for_rule:
                check()
                require(instance.id not in seen_ids, "optimization_detection_instance",
                        f"Duplicate instance: {instance.id}")
                require(len(seen_ids) < context.budget.limits["max_instances"],
                        "optimization_max_instances", "Constraint instance budget exceeded", "budget_exhausted")
                seen_ids.add(instance.id)
                owner_pk = next(b.primary_key for b in instance.bindings if b.alias == owner_alias)
                initial_entries.append((rule["id"], owner_pk, instance))
                context.budget.counters["instances"] = len(seen_ids)
                violated.append(instance.id)
                mutable = instance.business_cells & context.mutable_cells
                seeds.update(mutable)
                csv_rows.update(_csv_rows(context, rule, instance, check))
                if not mutable:
                    conflicts.append({"code": "fixed_boundary_conflict", "constraint_id": rule["id"],
                        "instance_id": instance.id, "actual_values": instance.actual_values,
                        "readonly_reason": "No business cell is mutable under the O1 policy"})
                if len(witnesses) < context.config["validation"]["max_witnesses"]:
                    witnesses.append(instance.id)
            reports[rule["id"]] = {"owner_table": rule["anchor_table"], "total_instances": total,
                "violated_instances": len(violated_for_rule),
                "violation_unit": "parent_group" if rule["group"] else "row_binding",
                "witness_instance_ids": witnesses, "witnesses_truncated": len(violated_for_rule) > len(witnesses)}

        check()
        context.budget.counters["instances"] = len(seen_ids)
        if on_phase is not None:
            on_phase("index")
        index = InstanceIndex(context, scheduled, runtime_cache, initial_entries, check)
        if on_phase is not None:
            on_phase("digest")
        candidate_digest = digest(context.candidate_db)
        if on_phase is not None:
            on_phase("write_csv")
        path = _write_csv(context, csv_rows, check, static_plan.table_graph.topological_order)
        report = {"input_versions": dict(context.versions),
            "table_order": list(static_plan.table_graph.topological_order),
            "scheduled_constraint_ids": [rule["id"] for rule in scheduled], "constraints": reports,
            "total_instances": total_instances, "violated_instances": len(violated),
            "unique_seed_cells": len(seeds), "fixed_boundary_conflicts": len(conflicts),
            "csv_rows": len(csv_rows), "violated_cells_path": str(path)}
        return DetectionResult(static_plan, index, tuple(violated), frozenset(seeds),
                               tuple(conflicts), report, path, candidate_digest)
    except PipelineError as exc:
        if exc.status == "budget_exhausted":
            raise
        raise PipelineError("blocked_input", exc.code, f"{context.dataset}: {exc}") from exc
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
        raise PipelineError("blocked_input", "optimization_detection", f"{context.dataset}: {exc}") from exc
