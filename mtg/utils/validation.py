"""Compile a small declarative expression language to parameterized, read-only SQLite.

No LLM Python/SQL is executed. A logical anchor violates if ANY matched binding
violates. An unmatched parent is handled by FK validation, not an invented witness.
"""
from __future__ import annotations

import operator
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import Mapping
from fractions import Fraction

from .core import PipelineError, require
from .data import ROW_ID, ORIGIN
from .dependency import (ARITHMETIC_OPS, BUSINESS_TYPES, CONSTRAINT_KINDS, GROUP_TYPES,
                         col_ref, expression_columns, fk_alias_edges)
from .exact_values import NUMERIC_SCALE, runtime_value, scaled_number
from .join_graph import build_join_graph

_CMP_OPS = {"eq": operator.eq, "le": operator.le, "lt": operator.lt,
            "ge": operator.ge, "gt": operator.gt}


def quote(value):
    return '"' + value.replace('"', '""') + '"'


def evaluate_group_sum(limit, values):
    """Evaluate a complete FK group in original units, including NULL and empty groups."""
    return evaluate_group_sum_runtime(None if limit is None else scaled_number(limit),
                                     [None if v is None else scaled_number(v) for v in values])


def evaluate_group_sum_runtime(limit, values):
    """Evaluate an already-bound complete group using exact scaled integers."""
    return evaluate_group_agg_runtime(limit, values, agg="sum", op="ge")


def evaluate_group_agg_runtime(limit, values, *, agg="sum", op="ge"):
    """Evaluate parent.col <op> AGG(member.col) using exact scaled integers."""
    values = tuple(values)
    cmp_fn = _CMP_OPS[op]
    if agg == "count":
        agg_val = len(values) * NUMERIC_SCALE
        return {"sum": agg_val, "count": len(values), "limit": limit, "has_null_member": False,
                "satisfied": limit is not None and cmp_fn(limit, agg_val)}
    has_null = any(value is None for value in values)
    total = sum(value for value in values if value is not None)
    return {"sum": total, "limit": limit, "has_null_member": has_null,
            "satisfied": not has_null and limit is not None and cmp_fn(limit, total)}


def evaluate_sibling_sum_runtime(left_values, right_values, *, op="ge"):
    """Evaluate SUM(left) <op> SUM(right) across sibling FK groups sharing one parent."""
    left_values, right_values = tuple(left_values), tuple(right_values)
    has_null = any(v is None for v in left_values) or any(v is None for v in right_values)
    left_sum = sum(v for v in left_values if v is not None)
    right_sum = sum(v for v in right_values if v is not None)
    cmp_fn = _CMP_OPS[op]
    return {"left_sum": left_sum, "right_sum": right_sum, "has_null_member": has_null,
            "satisfied": not has_null and cmp_fn(left_sum, right_sum)}


def _has_arithmetic(node):
    if not isinstance(node, Mapping):
        return False
    if node.get("op") in ARITHMETIC_OPS:
        return True
    return any(_has_arithmetic(node.get(k)) for k in ("left", "right"))


def evaluate_runtime_expr(node, values, dtypes, expected=None):
    """Exact evaluation of runtime value or arithmetic sub-expression (Fraction when mul occurs)."""
    ref = col_ref(node)
    if ref is not None:
        return values[ref]
    if isinstance(node, Mapping) and set(node) == {"lit"}:
        return runtime_value(node["lit"], expected)
    op = node["op"]
    require(op in ARITHMETIC_OPS, "expression", f"Unsupported arithmetic op {op}", "unsupported")
    left = evaluate_runtime_expr(node["left"], values, dtypes, expected or "numerical")
    right = evaluate_runtime_expr(node["right"], values, dtypes, expected or "numerical")
    if left is None or right is None:
        return None
    if op == "add":
        return left + right
    if op == "sub":
        return left - right
    return Fraction(left * right, NUMERIC_SCALE)


def evaluate_runtime_predicate(expression, values, dtypes):
    """Pure evaluation of normalized, typed IR; NULL is always a violation."""
    op = expression["op"]
    if op == "and":
        return all(evaluate_runtime_predicate(arg, values, dtypes) for arg in expression["args"])
    if op == "in":
        ref = col_ref(expression["left"])
        value = values[ref]
        return value is not None and value in {runtime_value(v, dtypes[ref]) for v in expression["values"]}
    require(op in _CMP_OPS, "expression", f"Unsupported bound predicate {op}", "unsupported")
    left_ref, right_ref = col_ref(expression["left"]), col_ref(expression["right"])
    expected = dtypes.get(left_ref) or dtypes.get(right_ref) or "numerical"
    left = evaluate_runtime_expr(expression["left"], values, dtypes, expected)
    right = evaluate_runtime_expr(expression["right"], values, dtypes, expected)
    if left is None or right is None:
        return False
    return _CMP_OPS[op](left, right)


class Validator:
    def __init__(self, db, metadata, policy):
        # Row predicates use exact SQLite comparisons; SUM has explicit fixed-FK group semantics.
        require(policy.get("null_policy") == "violation" and policy.get("comparison") == "exact",
                "C-04", "Explicit null_policy=violation and comparison=exact required")
        self.db, self.metadata, self.policy = db, metadata, policy
        self.conn = sqlite3.connect(":memory:")
        for table, spec in metadata["tables"].items():
            require(table in db, "validation_database", f"Missing table {table}")
            cols = list(spec["columns"]) + [ROW_ID]
            declarations = []
            for c in cols:
                dtype = spec["columns"].get(c, {}).get("sdtype", "categorical")
                affinity = "INTEGER" if dtype in {"integer", "numerical", "boolean", "datetime"} else "TEXT"
                declarations.append(f"{quote(c)} {affinity}" + (" PRIMARY KEY" if c == ROW_ID else ""))
            self.conn.execute(f"CREATE TABLE {quote(table)} ({', '.join(declarations)})")
            ids = [r[ROW_ID] for r in db[table]]
            require(len(ids) == len(set(ids)), "row_identity", f"Duplicate internal row IDs in {table}")
            self.conn.executemany(f"INSERT INTO {quote(table)} VALUES ({','.join('?' for _ in cols)})",
                                  [[runtime_value(r[c], spec["columns"].get(c, {}).get("sdtype", "categorical"))
                                    for c in cols] for r in db[table]])
        created_indexes = set()

        def ensure_index(tbl, idx_cols):
            idx_cols = tuple([idx_cols] if isinstance(idx_cols, str) else idx_cols)
            if not idx_cols or (tbl, idx_cols) in created_indexes:
                return
            created_indexes.add((tbl, idx_cols))
            idx_name = f"idx_{tbl}_{len(created_indexes)}"
            cols_sql = ", ".join(quote(c) for c in idx_cols)
            self.conn.execute(f"CREATE INDEX {quote(idx_name)} ON {quote(tbl)} ({cols_sql})")

        for table, spec in metadata["tables"].items():
            ensure_index(table, spec.get("primary_key", []))
            for fk in spec.get("foreign_keys", []):
                ensure_index(table, fk["columns"])
                ref = fk["references"]
                ensure_index(ref["table"], ref["columns"])
        self.conn.commit()
        self.conn.execute("PRAGMA query_only=ON")

    def close(self):
        self.conn.close()

    def compile_validator(self, c, *, join_graph=None):
        require(c["kind"] in CONSTRAINT_KINDS, "ir_kind", "kind must be llm, user or workload", "unsupported")
        bindings = c.get("bindings", [])
        require(bindings and len({b["alias"] for b in bindings}) == len(bindings),
                "bindings", "Unique explicit aliases required", "unsupported")
        aliases = {b["alias"]: b["table"] for b in bindings}
        require(set(aliases.values()) <= set(c["scope"]), "scope", "Binding outside constraint scope", "unsupported")
        anchor_alias = c.get("anchor_alias")
        anchors = [a for a, t in aliases.items() if t == c["anchor_table"]]
        require(anchor_alias in anchors if anchor_alias else len(anchors) == 1,
                "anchor_alias", "Self joins require an explicit anchor_alias", "unsupported")
        anchor_alias = anchor_alias or anchors[0]
        params = []

        def dtype(node):
            ref = col_ref(node)
            if ref is None:
                return None
            parts = ref.split(".")
            require(len(parts) == 2 and parts[0] in aliases and
                    parts[1] in self.metadata["tables"][aliases[parts[0]]]["columns"],
                    "expression_column", str(node), "unsupported")
            return self.metadata["tables"][aliases[parts[0]]]["columns"][parts[1]]["sdtype"]

        def operand(node, expected):
            ref = col_ref(node)
            if ref is not None:
                dtype(node)
                alias, column = ref.split(".")
                return f"{quote(alias)}.{quote(column)}"
            if isinstance(node, dict) and node.get("op") in ARITHMETIC_OPS:
                left = operand(node["left"], expected)
                right = operand(node["right"], expected)
                if node["op"] == "add":
                    return f"({left} + {right})"
                if node["op"] == "sub":
                    return f"({left} - {right})"
                return f"(({left} * {right}) / {NUMERIC_SCALE}.0)"
            require(isinstance(node, dict) and set(node) == {"lit"},
                    "expression", "Use direct column, arithmetic or literal operands", "unsupported")
            from .dependency import _literal_ok
            require(_literal_ok(node["lit"], expected), "literal_type", "Type-compatible literal required", "unsupported")
            params.append(runtime_value(node["lit"], expected))
            return "?"

        def expression(node, guard=False):
            require(isinstance(node, dict), "expression", "Expected an AST operator", "unsupported")
            op = node.get("op")
            if op == "and":
                require(set(node) == {"op", "args"} and isinstance(node["args"], list) and len(node["args"]) >= 2,
                        "expression", "AND needs at least two predicates", "unsupported")
                return "(" + " AND ".join(expression(arg, guard) for arg in node["args"]) + ")"
            if op == "in" and not guard:
                require(set(node) == {"op", "left", "values"} and isinstance(node["values"], list) and node["values"],
                        "expression", "IN requires a column and a nonempty literal list", "unsupported")
                expected = dtype(node["left"])
                require(expected is not None, "expression", "IN requires a column", "unsupported")
                left = operand(node["left"], expected)
                values = [operand({"lit": value}, expected) for value in node["values"]]
                return f"({left} IN ({','.join(values)}))"
            binary = {"eq": "=", "ge": ">=", "le": "<=", "gt": ">", "lt": "<"}
            require(op in binary and set(node) == {"op", "left", "right"},
                    "expression", f"Unsupported or malformed expression op {op}", "unsupported")
            left_type, right_type = dtype(node["left"]), dtype(node["right"])
            expected = left_type or right_type
            if expected is None and (_has_arithmetic(node["left"]) or _has_arithmetic(node["right"])):
                expected = "numerical"
            require(expected is not None, "expression", "Comparison requires a column", "unsupported")
            if left_type and right_type:
                require(left_type == right_type or {left_type, right_type} <= {"integer", "numerical"},
                        "comparison_type", "Incompatible column types", "unsupported")
                if not guard:
                    specs = []
                    for side in ("left", "right"):
                        alias, column = col_ref(node[side]).split(".")
                        specs.append(self.metadata["tables"][aliases[alias]]["columns"][column])
                    require(specs[0].get("unit") == specs[1].get("unit"), "comparison_unit",
                            "Incompatible metadata units", "unsupported")
            require(op == "eq" or expected in {"integer", "numerical", "datetime"},
                    "comparison_type", "Ordering requires numeric or datetime columns", "unsupported")
            if guard:
                require(op == "eq" and left_type and right_type, "guard_shape", "G requires FK column equalities", "unsupported")
            left, right = operand(node["left"], expected), operand(node["right"], expected)
            return f"({left} {binary[op]} {right})"

        require(c.get("type") in BUSINESS_TYPES - GROUP_TYPES,
                "constraint_type", "Unsupported row constraint type", "unsupported")
        from .dependency import expression_columns
        from .single_scm import key_columns
        refs = expression_columns(c["expression"])
        for ref in refs:
            dtype({"col": ref})
            alias, column = ref.split(".")
            require(column not in key_columns(self.metadata, aliases[alias]), "business_key",
                    "Business predicates exclude PK/FK columns", "unsupported")
        if c["type"] == "domain_bound":
            require(len(bindings) == 1 and len(refs) == 1, "domain_shape", "Domain requires one column", "unsupported")
        elif c["type"] == "arithmetic":
            require(c["expression"].get("op") in {"eq", "le", "lt", "ge", "gt"} and len(refs) >= 2,
                    "arithmetic_shape", "Arithmetic constraint requires numeric comparison", "unsupported")
            require(all(dtype({"col": ref}) in {"integer", "numerical"} for ref in refs),
                    "comparison_type", "Arithmetic operands must be numeric", "unsupported")
        else:
            require(len(refs) == 2 and c["expression"].get("op") in {"eq", "le", "lt", "ge", "gt"}
                    and col_ref(c["expression"].get("left")) and col_ref(c["expression"].get("right")),
                    "comparison_shape", "Column comparison requires two direct operands", "unsupported")
            require((c["type"] == "order") == (len(bindings) == 1), "comparison_scope", "Invalid comparison scope", "unsupported")
            equal = c["expression"]["op"] == "eq"
            require(equal == (c["type"] == "cross_table_equality"), "comparison_type", "Equality requires cross_table_equality", "unsupported")
        if len(bindings) > 1:
            edges = fk_alias_edges(bindings, c.get("G"),
                                   join_graph if join_graph is not None else build_join_graph(self.metadata))
            reached = {anchor_alias}
            while True:
                more = set()
                for edge in edges:
                    if edge["source"] in reached and edge["target"] not in reached:
                        more.add(edge["target"])
                    if edge["target"] in reached and edge["source"] not in reached:
                        more.add(edge["source"])
                if not more:
                    break
                reached.update(more)
            require(reached == set(aliases), "bindings", "Cross-table G must connect all bindings", "unsupported")
        require(len(bindings) == 1 or c.get("G") is not None, "bindings", "Cross-table rule requires G", "unsupported")
        guard = expression(c["G"], guard=True) if c.get("G") is not None else "1"
        predicate = expression(c["expression"])
        source = ", ".join(f"{quote(t)} AS {quote(a)}" for a, t in aliases.items())
        witness_cols = ", ".join(f"{quote(a)}.{quote(ROW_ID)}" for a in aliases)
        condition = f"({guard}) AND NOT COALESCE(({predicate}), 0)"
        anchor = f"{quote(anchor_alias)}.{quote(ROW_ID)}"
        row_matches = " AND ".join(f"{quote(a)}.{quote(ROW_ID)} = ?" for a in aliases)
        return {"sql": f"SELECT DISTINCT {anchor} FROM {source} WHERE {condition}",
                "binding_sql": f"SELECT COALESCE(({predicate}), 0) FROM {source} WHERE {row_matches}",
                "witness_sql": f"SELECT {witness_cols} FROM {source} WHERE {condition} LIMIT ?",
                "matched_sql": f"SELECT COUNT(*) FROM {source} WHERE {guard}",
                "violated_instances_sql": f"SELECT COUNT(*) FROM {source} WHERE {condition}",
                "params": params, "guard_params": [], "aliases": aliases}

    def validate_constraint(self, c):
        total = len(self.db[c["anchor_table"]]) if c.get("anchor_table") in self.db else 0
        base = {"constraint_id": c["id"], "anchor_table": c.get("anchor_table"),
                "total_anchor_rows": total, "violated_row_ids": [], "witnesses": [], "violation_rate": None}
        try:
            require(c["kind"] in CONSTRAINT_KINDS, "ir_kind", "kind must be llm, user or workload", "unsupported")
            rows = self.db[c["anchor_table"]]
            violations, witnesses = [], []
            cap = self.policy.get("max_witnesses", 20)
            if c["type"] == "primary_key":
                counts = Counter(tuple(r[x] for x in c["columns"]) for r in rows)
                violations = [r[ROW_ID] for r in rows if None in tuple(r[x] for x in c["columns"]) or
                              counts[tuple(r[x] for x in c["columns"])] > 1]
                base["compiled"] = {"backend": "python", "operation": "pk_nonnull_unique"}
            elif c["type"] == "foreign_key":
                ref = c["references"]
                keys = {tuple(r[x] for x in ref["columns"]) for r in self.db[ref["table"]]}
                for r in rows:
                    key = tuple(r[x] for x in c["columns"])
                    if None in key and c["nullable"]:
                        continue  # Explicit SQL MATCH SIMPLE policy.
                    if None in key or key not in keys:
                        violations.append(r[ROW_ID])
                base["compiled"] = {"backend": "python", "operation": "fk_match_simple"}
            elif c["type"] in {"cross_table_group_sum_upper_bound", "cross_table_group_agg"}:
                return self._validate_group_sum(c, base, cap)
            elif c["type"] == "cross_sibling_group_sum":
                return self._validate_sibling_group_sum(c, base, cap)
            else:
                compiled = self.compile_validator(c)
                base["compiled"] = compiled
                bound_rows = sum(len(self.db[t]) for t in compiled["aliases"].values())
                require(bound_rows <= self.policy.get("max_binding_product", 1000000), "validation_budget",
                        "Bound table rows exceed configured validation budget", "unsupported")
                deadline = time.monotonic() + self.policy.get("timeout_seconds", 5)
                self.conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
                if _has_arithmetic(c["expression"]):
                    # Use independent SQL JOIN enumeration + exact Python Fraction arithmetic to avoid float64 drift.
                    aliases = compiled["aliases"]
                    alias_list = list(aliases)
                    expr_refs = sorted(expression_columns(c["expression"]))
                    source = ", ".join(f"{quote(t)} AS {quote(a)}" for a, t in aliases.items())
                    guard_sql = expression_guard_sql = compiled["matched_sql"].split(" WHERE ", 1)[1]
                    select_parts = [f"{quote(a)}.{quote(ROW_ID)}" for a in alias_list] + [
                        f"{quote(ref.split('.')[0])}.{quote(ref.split('.')[1])}" for ref in expr_refs
                    ]
                    rows_sql = f"SELECT {', '.join(select_parts)} FROM {source} WHERE {guard_sql}"
                    anchor_idx = alias_list.index(c.get("anchor_alias") or next(a for a, t in aliases.items() if t == c["anchor_table"]))
                    n_aliases = len(alias_list)
                    dtypes = {
                        ref: self.metadata["tables"][aliases[ref.split(".")[0]]]["columns"][ref.split(".")[1]]["sdtype"]
                        for ref in expr_refs
                    }
                    total_inst = 0
                    viol_inst = 0
                    viol_set = set()
                    for row in self.conn.execute(rows_sql, compiled["guard_params"]):
                        total_inst += 1
                        val_map = {ref: row[n_aliases + i] for i, ref in enumerate(expr_refs)}
                        if not evaluate_runtime_predicate(c["expression"], val_map, dtypes):
                            viol_inst += 1
                            viol_set.add(row[anchor_idx])
                            if len(witnesses) < cap:
                                witnesses.append(dict(zip(alias_list, row[:n_aliases])))
                    base["total_instances"] = total_inst
                    base["violated_instances"] = viol_inst
                    violations = sorted(viol_set)
                else:
                    base["total_instances"] = self.conn.execute(compiled["matched_sql"], compiled["guard_params"]).fetchone()[0]
                    base["violated_instances"] = self.conn.execute(compiled["violated_instances_sql"], compiled["params"]).fetchone()[0]
                    violations = [r[0] for r in self.conn.execute(compiled["sql"], compiled["params"])]
                    witnesses = [dict(zip(compiled["aliases"], r)) for r in
                                 self.conn.execute(compiled["witness_sql"], compiled["params"] + [cap])]
            if not witnesses:
                witnesses = [{c["anchor_table"]: rid} for rid in violations[:cap]]
            base.update(status="ok" if total else "not_applicable", violated_row_ids=sorted(set(violations)),
                        witnesses=witnesses, witness_rows=self._witness_rows(witnesses),
                        violation_rate=len(set(violations)) / total if total else None)
        except PipelineError as exc:
            base.update(exc.as_dict())
        except (KeyError, TypeError, ValueError, sqlite3.Error) as exc:
            base.update(status="execution_error", code="validator_error", message=str(exc))
        finally:
            self.conn.set_progress_handler(None, 0)
        return base

    def _validate_group_sum(self, c, base, cap):
        """Validate complete FK groups without duplicating members through a JOIN."""
        bindings = c.get("bindings", [])
        require(len(bindings) == 2 and len({b["alias"] for b in bindings}) == 2,
                "group_bindings", "Group aggregate needs exactly two bindings", "unsupported")
        aliases = {binding["alias"]: binding["table"] for binding in bindings}
        group = c.get("group")
        require(isinstance(group, dict), "group_descriptor", "Group aggregate requires a derived group descriptor", "unsupported")
        member_alias, parent_alias = group.get("member_alias"), group.get("parent_alias")
        agg = group.get("agg", "sum")
        op = group.get("op", "ge")
        edges = fk_alias_edges(bindings, c.get("G"), build_join_graph(self.metadata))
        require(len(edges) == 1 and edges[0]["source"] == parent_alias
                and edges[0]["target"] == member_alias,
                "group_fk", "Group aggregate requires one complete parent-to-member FK", "unsupported")
        fk = edges[0]["fk"]
        parent_table, member_table = aliases[parent_alias], aliases[member_alias]
        expression = c.get("expression", {})
        agg_node = expression.get("right")
        require(expression.get("op") == op and isinstance(agg_node, dict)
                and set(agg_node) == {"op", "arg"} and agg_node["op"] == agg
                and col_ref(expression.get("left")) and col_ref(agg_node.get("arg")),
                "group_expression", "Use parent.col op AGG(member.col)", "unsupported")
        parent_ref, member_ref = col_ref(expression["left"]), col_ref(agg_node["arg"])
        require(parent_ref.split(".")[0] == parent_alias and member_ref.split(".")[0] == member_alias,
                "group_expression", "Group operands must match their roles", "unsupported")
        parent_column, member_column = parent_ref.split(".")[1], member_ref.split(".")[1]
        from .single_scm import key_columns
        require(parent_column in self.metadata["tables"][parent_table]["columns"] and
                self.metadata["tables"][parent_table]["columns"][parent_column]["sdtype"] in {"integer", "numerical"},
                "group_type", "Parent aggregate operand must be numeric", "unsupported")
        require(parent_column not in key_columns(self.metadata, parent_table), "business_key",
                "Parent aggregate operand excludes PK/FK columns", "unsupported")
        if agg == "sum":
            require(member_column in self.metadata["tables"][member_table]["columns"] and
                    self.metadata["tables"][member_table]["columns"][member_column]["sdtype"] in {"integer", "numerical"},
                    "group_type", "SUM member operand must be numeric", "unsupported")
            require(member_column not in key_columns(self.metadata, member_table), "business_key",
                    "SUM operands exclude PK/FK columns", "unsupported")
            require(self.metadata["tables"][parent_table]["columns"][parent_column].get("unit") ==
                    self.metadata["tables"][member_table]["columns"][member_column].get("unit"),
                    "group_unit", "SUM operands require compatible metadata units", "unsupported")
        parents, members = self.db[parent_table], self.db[member_table]
        require(len(parents) + len(members) <= self.policy.get("max_group_rows", self.policy.get("max_binding_product", 1000000)),
                "validation_budget", "Group rows exceed validation budget", "unsupported")
        deadline = time.monotonic() + self.policy.get("timeout_seconds", 5)
        grouped = defaultdict(list)
        for index, row in enumerate(members):
            if index % 512 == 0:
                require(time.monotonic() <= deadline, "validation_timeout", "Group validation timed out", "execution_error")
            key = tuple(row[column] for column in fk["child_columns"])
            if None not in key:
                grouped[key].append(row)
        violated_rows, violated_groups, witnesses, group_witnesses = set(), [], [], []
        for index, parent in enumerate(parents):
            if index % 512 == 0:
                require(time.monotonic() <= deadline, "validation_timeout", "Group validation timed out", "execution_error")
            key = tuple(parent[column] for column in fk["parent_columns"])
            rows = grouped.get(key, []) if None not in key else []
            values = [None if row[member_column] is None else scaled_number(row[member_column]) for row in rows] if agg == "sum" else [0] * len(rows)
            limit = parent[parent_column]
            evaluation = evaluate_group_agg_runtime(None if limit is None else scaled_number(limit), values, agg=agg, op=op)
            has_null, total = evaluation["has_null_member"], evaluation["sum"]
            if not evaluation["satisfied"]:
                violated_groups.append(parent[ROW_ID])
                violated_rows.update(row[ROW_ID] for row in rows)
                if len(group_witnesses) < cap:
                    witness = {parent_alias: parent[ROW_ID]}
                    if rows:
                        witness[member_alias] = rows[0][ROW_ID]
                    witnesses.append(witness)
                    group_witnesses.append({"parent_row_id": parent[ROW_ID], "sum": total / NUMERIC_SCALE,
                                            "limit": limit, "has_null_member": has_null,
                                            "member_count": len(rows),
                                            "member_row_ids": [row[ROW_ID] for row in rows[:cap]],
                                            "members_truncated": len(rows) > cap})
        base.update(status="ok" if parents else "not_applicable", total_groups=len(parents),
                    violation_unit="parent_group", total_instances=len(parents),
                    violated_instances=len(set(violated_groups)), violated_group_ids=sorted(set(violated_groups)),
                    violated_row_ids=sorted(violated_rows), witnesses=witnesses,
                    group_witnesses=group_witnesses, witness_rows=self._witness_rows(witnesses),
                    violation_rate=len(set(violated_groups)) / len(parents) if parents else None,
                    compiled={"backend": "python", "operation": f"complete_fk_group_{agg}", "numeric_scale": NUMERIC_SCALE, "group": group})
        return base

    def _validate_sibling_group_sum(self, c, base, cap):
        """Validate SUM(child1.col1) op SUM(child2.col2) across sibling FK groups sharing one parent."""
        bindings = c.get("bindings", [])
        aliases = {b["alias"]: b["table"] for b in bindings}
        group = c.get("group")
        require(isinstance(group, dict) and group.get("kind") == "cross_sibling",
                "group_descriptor", "cross_sibling_group_sum requires a cross_sibling descriptor", "unsupported")
        parent_alias = group["parent_alias"]
        left_alias, right_alias = group["left_alias"], group["right_alias"]
        parent_table, left_table, right_table = aliases[parent_alias], aliases[left_alias], aliases[right_alias]
        left_col = col_ref(c["expression"]["left"]["arg"]).split(".")[1]
        right_col = col_ref(c["expression"]["right"]["arg"]).split(".")[1]
        op = group["op"]
        parents = self.db[parent_table]
        left_rows, right_rows = self.db[left_table], self.db[right_table]
        left_keys = [k.split(".")[1] for k in group["left_member_keys"]]
        right_keys = [k.split(".")[1] for k in group["right_member_keys"]]
        p_left_keys = [k.split(".")[1] for k in group["parent_left_keys"]]
        p_right_keys = [k.split(".")[1] for k in group["parent_right_keys"]]
        left_grouped, right_grouped = defaultdict(list), defaultdict(list)
        for row in left_rows:
            k = tuple(row[col] for col in left_keys)
            if None not in k:
                left_grouped[k].append(row)
        for row in right_rows:
            k = tuple(row[col] for col in right_keys)
            if None not in k:
                right_grouped[k].append(row)
        violated_rows, violated_groups, witnesses, group_witnesses = set(), [], [], []
        for parent in parents:
            lk = tuple(parent[col] for col in p_left_keys)
            rk = tuple(parent[col] for col in p_right_keys)
            lrows = left_grouped.get(lk, []) if None not in lk else []
            rrows = right_grouped.get(rk, []) if None not in rk else []
            lvals = [None if r[left_col] is None else scaled_number(r[left_col]) for r in lrows]
            rvals = [None if r[right_col] is None else scaled_number(r[right_col]) for r in rrows]
            evaluation = evaluate_sibling_sum_runtime(lvals, rvals, op=op)
            if not evaluation["satisfied"]:
                violated_groups.append(parent[ROW_ID])
                violated_rows.update(r[ROW_ID] for r in rrows)
                if len(group_witnesses) < cap:
                    w = {parent_alias: parent[ROW_ID]}
                    if lrows:
                        w[left_alias] = lrows[0][ROW_ID]
                    if rrows:
                        w[right_alias] = rrows[0][ROW_ID]
                    witnesses.append(w)
                    group_witnesses.append({
                        "parent_row_id": parent[ROW_ID],
                        "left_sum": evaluation["left_sum"] / NUMERIC_SCALE,
                        "right_sum": evaluation["right_sum"] / NUMERIC_SCALE,
                        "left_count": len(lrows), "right_count": len(rrows),
                    })
        base.update(status="ok" if parents else "not_applicable", total_groups=len(parents),
                    violation_unit="parent_group", total_instances=len(parents),
                    violated_instances=len(set(violated_groups)), violated_group_ids=sorted(set(violated_groups)),
                    violated_row_ids=sorted(violated_rows), witnesses=witnesses,
                    group_witnesses=group_witnesses, witness_rows=self._witness_rows(witnesses),
                    violation_rate=len(set(violated_groups)) / len(parents) if parents else None,
                    compiled={"backend": "python", "operation": "complete_fk_sibling_sum", "numeric_scale": NUMERIC_SCALE, "group": group})
        return base

    def _witness_rows(self, witnesses):
        ids = {rid for w in witnesses for rid in w.values()}
        return {table: [r for r in rows if r[ROW_ID] in ids] for table, rows in self.db.items()
                if any(r[ROW_ID] in ids for r in rows)}


def verify_database(db, metadata, constraints, policy):
    validator = Validator(db, metadata, policy)
    try:
        reports = {c["id"]: validator.validate_constraint(c) for c in constraints}
    finally:
        validator.close()
    hard = [reports[c["id"]] for c in constraints if c["hardness"] == "hard"]
    # Empty-table rules are vacuous; execution errors and unsupported rules never pass.
    feasible = all(r["status"] in {"ok", "not_applicable"} and not r["violated_row_ids"]
                   and not r.get("violated_group_ids") for r in hard)
    return {"status": "ok" if feasible else "hard_audit_failed", "feasible": feasible,
            "audit_scope": "entire_supplied_database_including_reference_rows", "reports": reports}
