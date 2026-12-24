"""IR 0.3, declared keys, directional business fields and canonical integration."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

from .core import confidence_number, digest, finite_number, require
from .dependency import BUSINESS_TYPES, CONSTRAINT_KINDS, STRUCTURAL, constraint_signature


def normalize_ir(raw, metadata):
    c = copy.deepcopy(raw)
    require(isinstance(c, dict), "ir", "Constraint must be an object")
    c.setdefault("schema_version", "0.3")
    require(c["schema_version"] == "0.3", "ir_version", "Unsupported IR", "unsupported")
    require(c.get("kind") in CONSTRAINT_KINDS, "ir_kind", "kind must be llm, user or workload")
    require(isinstance(c.get("scope"), list) and c["scope"] and set(c["scope"]) <= set(metadata["tables"]),
            "ir_scope", "Invalid constraint scope")
    require(c.get("anchor_table") in c["scope"], "ir_anchor", "anchor_table required")
    require(c.get("type") in BUSINESS_TYPES | STRUCTURAL, "ir_type", "Unsupported constraint type", "unsupported")
    require(not {"O", "I", "de_tables"} & set(c), "ir_obsolete", "Use anchor_column and dependencies")
    bindings = c.get("bindings", [])
    require(isinstance(bindings, list) and all(isinstance(b, dict) and
            isinstance(b.get("alias"), str) and b.get("table") in c["scope"] for b in bindings),
            "ir_bindings", "Invalid bindings")
    require(len({b["alias"] for b in bindings}) == len(bindings), "ir_bindings", "Duplicate aliases")
    if c["type"] in BUSINESS_TYPES:
        require(set(c["scope"]) == {b["table"] for b in bindings},
                "ir_scope", "Business scope must equal bound tables")
    if bindings and c.get("anchor_alias") is None:
        matches = [b["alias"] for b in bindings if b["table"] == c.get("anchor_table")]
        require(len(matches) == 1, "ir_anchor_alias", "Self joins require explicit anchor_alias")
        c["anchor_alias"] = matches[0]
    c.setdefault("anchor_column", None)
    c.setdefault("dependencies", [])
    c.setdefault("dependency_paths", [])
    c.setdefault("direction_source", None)
    c.setdefault("group", None)
    if c["anchor_column"] is not None:
        require(isinstance(c["anchor_column"], str) and len(c["anchor_column"].split(".")) == 2,
                "ir_anchor_column", "anchor_column must be table.column")
        table, column = c["anchor_column"].split(".")
        require(table == c.get("anchor_table") and column in metadata["tables"][table]["columns"],
                "ir_anchor_column", "anchor_column must belong to anchor_table")
    require(isinstance(c["dependencies"], list), "ir_dependencies", "dependencies must be a list")
    alias_tables = {b["alias"]: b["table"] for b in bindings}
    for dep in c["dependencies"]:
        require(isinstance(dep, dict) and dep.get("table") in c["scope"]
                and dep.get("column") in metadata["tables"][dep["table"]]["columns"]
                and alias_tables.get(dep.get("alias")) == dep["table"],
                "ir_dependencies", "Dependency must specify a valid alias, table and column")
    c["confidence"] = confidence_number(c.get("confidence"))
    c.setdefault("hardness", "unresolved")
    require(c["hardness"] in {"hard", "soft", "unresolved"}, "ir_hardness", "Invalid hardness")
    for key in ("confidence_method", "confidence_reason", "violation_rate", "weight", "enforcement_mode", "expression_math"):
        c.setdefault(key, None)
    require(c["expression_math"] is None or isinstance(c["expression_math"], str)
            and c["expression_math"].strip(), "ir_expression_math",
            "expression_math must be a non-empty string or null")
    c.setdefault("source", [])
    require(isinstance(c["source"], list) and all(isinstance(s, dict) for s in c["source"]), "ir_source", "source must be object list")
    c.setdefault("status", "candidate")
    c.setdefault("id", "C_" + digest(c)[:12])
    return c


def extract_schema_constraints(metadata):
    result = []
    for table, spec in metadata["tables"].items():
        common = {"schema_version": "0.3", "kind": "workload", "hardness": "hard",
                  "confidence": None, "confidence_method": "schema_declaration",
                  "source": [{"kind": "schema"}], "status": "declared", "anchor_table": table,
                  "weight": 1.0}
        result.append(normalize_ir({**common, "id": f"PK:{table}", "type": "primary_key",
                                    "scope": [table], "columns": spec["primary_key"]}, metadata))
        for i, fk in enumerate(spec["foreign_keys"]):
            result.append(normalize_ir({**common, "id": f"FK:{table}:{i}", "type": "foreign_key",
                                        "scope": list(dict.fromkeys([table, fk["references"]["table"]])),
                                        **fk}, metadata))
    return result


def _comparable_literal(value):
    """Return a comparable (kind, exact_value) tuple for numeric or UTC datetime literals."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            number = Decimal(str(value))
        except InvalidOperation:
            return None
        return ("num", number) if number.is_finite() else None
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is not None:
            return ("dt", parsed.astimezone(timezone.utc))
    return None


def _domain_atoms(expr):
    if not isinstance(expr, dict):
        return []
    if expr.get("op") == "and":
        atoms = []
        for arg in expr.get("args") or []:
            atoms.extend(_domain_atoms(arg))
        return atoms
    return [expr]


def _literals_equal(left, right):
    l_key, r_key = _comparable_literal(left), _comparable_literal(right)
    if l_key is not None and r_key is not None:
        return l_key == r_key
    return type(left) is type(right) and left == right


def _value_satisfies_bound(value, bound_atom):
    op = bound_atom.get("op")
    if op == "in":
        return any(_literals_equal(value, item) for item in (bound_atom.get("values") or []))
    left = bound_atom.get("left")
    if not isinstance(left, dict) or set(left) != {"lit"}:
        return False
    lit = left["lit"]
    if op == "eq":
        return _literals_equal(value, lit)
    if op in {"le", "lt", "ge", "gt"}:
        v_key, b_key = _comparable_literal(value), _comparable_literal(lit)
        if v_key is None or b_key is None or v_key[0] != b_key[0]:
            return False
        if op == "le":
            return b_key[1] <= v_key[1]
        if op == "lt":
            return b_key[1] < v_key[1]
        if op == "ge":
            return b_key[1] >= v_key[1]
        return b_key[1] > v_key[1]
    return False


def _domain_atom_subsumes(strong, weak):
    s_op, w_op = strong.get("op"), weak.get("op")
    if s_op == "eq":
        left = strong.get("left")
        return isinstance(left, dict) and set(left) == {"lit"} and _value_satisfies_bound(left["lit"], weak)
    if s_op == "in":
        values = strong.get("values") or []
        return bool(values) and all(_value_satisfies_bound(v, weak) for v in values)
    s_left, w_left = strong.get("left"), weak.get("left")
    if not (isinstance(s_left, dict) and set(s_left) == {"lit"}
            and isinstance(w_left, dict) and set(w_left) == {"lit"}):
        return False
    if s_op in {"le", "lt"} and w_op in {"le", "lt"}:
        s_key, w_key = _comparable_literal(s_left["lit"]), _comparable_literal(w_left["lit"])
        if s_key is None or w_key is None or s_key[0] != w_key[0]:
            return False
        return (s_key[1], 1 if s_op == "lt" else 0) >= (w_key[1], 1 if w_op == "lt" else 0)
    if s_op in {"ge", "gt"} and w_op in {"ge", "gt"}:
        s_key, w_key = _comparable_literal(s_left["lit"]), _comparable_literal(w_left["lit"])
        if s_key is None or w_key is None or s_key[0] != w_key[0]:
            return False
        return (s_key[1], -1 if s_op == "gt" else 0) <= (w_key[1], -1 if w_op == "gt" else 0)
    return False


def _order_key(constraint):
    ctype = constraint.get("type")
    if ctype not in {"order", "cross_table_order"}:
        return None
    deps = constraint.get("dependencies") or []
    expr = constraint.get("expression") or {}
    anchor_col = constraint.get("anchor_column")
    if len(deps) != 1 or not anchor_col or expr.get("op") not in {"lt", "le", "gt", "ge"}:
        return None
    dep_col = f"{deps[0]['table']}.{deps[0]['column']}"
    if ctype == "order":
        return (("order", anchor_col, dep_col, ()), expr["op"])
    paths = constraint.get("dependency_paths") or []
    if len(paths) != 1 or "fk_edge_ids" not in paths[0]:
        return None
    return (("cross_table_order", anchor_col, dep_col, tuple(paths[0]["fk_edge_ids"])), expr["op"])


def constraint_subsumes(strong, weak):
    """Return True if normalized business rule `strong` logically implies `weak`."""
    s_type, w_type = strong.get("type"), weak.get("type")
    if s_type != w_type:
        return False
    if s_type == "domain_bound":
        if not strong.get("anchor_column") or strong["anchor_column"] != weak.get("anchor_column"):
            return False
        s_atoms = _domain_atoms(strong.get("expression"))
        w_atoms = _domain_atoms(weak.get("expression"))
        return (bool(s_atoms) and bool(w_atoms)
                and all(any(_domain_atom_subsumes(sa, wa) for sa in s_atoms) for wa in w_atoms))
    if s_type in {"order", "cross_table_order"}:
        sk, wk = _order_key(strong), _order_key(weak)
        if sk is None or wk is None or sk[0] != wk[0]:
            return False
        s_op, w_op = sk[1], wk[1]
        return s_op == w_op or (s_op == "lt" and w_op == "le") or (s_op == "gt" and w_op == "ge")
    return False


def prune_subsumed_constraints(constraints):
    """Prune accepted business rules strictly implied by a tighter accepted rule."""
    accepted_indices = [
        i for i, c in enumerate(constraints)
        if c.get("status") == "accepted" and c.get("type") in BUSINESS_TYPES
    ]
    pruned = set()
    for i in accepted_indices:
        weak = constraints[i]
        for j in accepted_indices:
            if i == j:
                continue
            strong = constraints[j]
            if weak.get("hardness") == "hard" and strong.get("hardness") != "hard":
                continue
            if not constraint_subsumes(strong, weak):
                continue
            strictly_stronger = not constraint_subsumes(weak, strong)
            if strictly_stronger or (strong.get("hardness") == "hard", -j) > (weak.get("hardness") == "hard", -i):
                pruned.add(i)
                break
    return [c for i, c in enumerate(constraints) if i not in pruned]


def integrate_constraints(constraints, reports, acceptance_policy=None, *,
                          include_schema_constraints=True, max_violation_rate=0.0):
    max_vr = finite_number(max_violation_rate, "discovery.max_violation_rate")
    require(0.0 <= max_vr <= 1.0, "discovery_tolerance",
            "discovery.max_violation_rate must be in [0, 1]")
    merged = {}
    for c in constraints:
        if not include_schema_constraints and c.get("type") in STRUCTURAL:
            continue
        c = copy.deepcopy(c)
        key = constraint_signature(c)
        report = reports[c["id"]]
        c["violation_rate"] = report.get("violation_rate")
        if report["status"] != "ok":
            c["status"] = report["status"]
        elif report["violation_rate"] is not None and report["violation_rate"] <= max_vr:
            c["status"] = "accepted"
            c["accepted_tolerance"] = max_vr
            if (c["hardness"] == "unresolved" and c["confidence"] is not None
                    and acceptance_policy in {"zero_violation_hard", "tolerance_hard"}):
                c["hardness"] = "hard"
        else:
            c["status"] = "counterexamples"
        if key not in merged:
            c["merged_ids"] = [c["id"]]
            merged[key] = c
        else:
            previous = merged[key]
            sources = previous["source"] + [s for s in c["source"] if s not in previous["source"]]
            ids = previous["merged_ids"] + [c["id"]]
            if c["status"] == "accepted" and c["hardness"] == "hard":
                merged[key] = c
            merged[key].update(source=sources, merged_ids=ids)
    return prune_subsumed_constraints(list(merged.values()))


def assign_constraint_weight(constraint, policy):
    if constraint.get("weight") is not None and any(s["kind"] == "schema" for s in constraint["source"]):
        return {"status": "ok", "weight": constraint["weight"],
                "method": "schema_declaration", "usage": "priority only; hard constraints remain mandatory"}
    if constraint.get("weight") is not None and any(s["kind"] == "llm" for s in constraint["source"]):
        return {"status": "ok", "weight": constraint["weight"],
                "method": "llm_self_report", "usage": "priority only; hard constraints remain mandatory"}
    if constraint["hardness"] == "unresolved" or constraint["confidence"] is None:
        return {"status": "spec_missing", "code": "C-06", "weight": None}
    # TODO[C-06]: Multiple-source trust aggregation needs an explicit policy.
    if not policy or any(policy.get(k) is None for k in ("a", "b", "c", "source_trust")):
        return {"status": "spec_missing", "code": "C-06", "weight": None}
    kinds = set(s["kind"] for s in constraint["source"])
    require(kinds and kinds <= set(policy["source_trust"]), "C-06", "Missing source trust")
    values = [finite_number(policy["source_trust"][kind], "source_trust") for kind in kinds]
    require(all(0 <= x <= 1 for x in values), "C-06", "source_trust outside [0,1]")
    if len(values) > 1:
        require(policy.get("multi_source_aggregation") in {"max", "mean"}, "C-06", "Choose multi_source_aggregation")
    trust = sum(values) / len(values) if policy.get("multi_source_aggregation") == "mean" else max(values)
    a, b, c = [finite_number(policy[k], k) for k in ("a", "b", "c")]
    require(min(a, b, c) >= 0, "C-06", "Weight coefficients must be nonnegative")
    weight = a * trust + b * (constraint["hardness"] == "hard") + c * constraint["confidence"]
    return {"status": "ok", "source_trust": trust, "weight": weight,
            "usage": "priority only; hard constraints remain mandatory"}
