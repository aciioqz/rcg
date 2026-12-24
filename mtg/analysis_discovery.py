"""Directional business discovery with metadata/SCM guards and safe SQL scopes."""

from pathlib import Path

from .utils.constraints import normalize_ir
from .utils.core import PipelineError, digest, finite_number, require, write_json
from .utils.data import ROW_ID
from .utils.dependency import (constraint_signature, direction_context,
                               normalize_business_constraint)
from .utils.exact_values import NUMERIC_DECIMALS, NUMERIC_SCALE
from .utils.join_graph import build_join_graph, validate_graph_joins
from .utils.sampling import build_llm_context_view
from .utils.workload import extract_discovery_scope, tokenize


PREDICATE_SEMANTICS = {
    "comparison_ops": {"eq": "left = right", "le": "left <= right", "lt": "left < right",
                       "ge": "left >= right", "gt": "left > right"},
    "swap_operands": {"eq": "eq", "le": "ge", "lt": "gt", "ge": "le", "gt": "lt"},
    "domain_bound_literal_left_ops": {
        "inclusive_lower_bound": "le", "strict_lower_bound": "lt",
        "inclusive_upper_bound": "ge", "strict_upper_bound": "gt", "fixed_value": "eq"},
    "anchor_placement": "The right operand is the anchor, not necessarily the larger value; "
                        "domain bounds have no column dependency.",
    "literal_units": f"Use original data units (up to {NUMERIC_DECIMALS} decimal places). "
                     f"Do not multiply literals by numeric_scale={NUMERIC_SCALE}; "
                     "scaling is internal to validation.",
    "validation_feedback": "Report status=ok means execution succeeded. Check violation_rate "
                           "and witnesses to assess the predicate; zero violations is not proof."
}


DISCOVER_TASK = """Discover testable business predicates for the supplied anchor table A,
with column dependencies fixed by direction_context. Use metadata descriptions, table_profiles,
joined_evidence, group_evidence, predicate_semantics and validation history. First determine
the business condition in ordinary mathematical notation, then encode it without changing its
meaning. relational_context.tables uses compact matrix format {"columns":[...],"rows":[[...]]}
showing a bounded subset of sampled rows; table_profiles summarizes train-observed min/max/null
and distinct values. Samples and profiles do not prove a rule; supplemental rows provide
semantics only. Do not infer relations between arbitrary samples. Business WHERE filters are
not constraints.

SUPPORTED TYPES ONLY
- domain_bound: one-column typed bounds or finite membership, single table only.
- order: numeric or datetime comparison between columns of one row.
- cross_table_order: numeric or datetime comparison across a metadata FK path.
- cross_table_equality: numeric, categorical, boolean, or datetime equality across a metadata FK path.
- arithmetic: intra-table or cross-table arithmetic (+, -, *) with comparison (=, <=, <, >=, >).
- cross_table_group_sum_upper_bound: parent limit >= SUM(FK-owner member value), one direct FK group.
- cross_table_group_agg: parent column op SUM(member.col) or COUNT(member.col) with op in {le, lt, ge, gt, eq}, one direct FK group.
- cross_sibling_group_sum: SUM(child1.col) op SUM(child2.col) sharing a direct parent FK.
Do not propose mappings, conditional/exclusive predicates,
statistical targets, key rules, AVG/MIN/MAX, row edits, or arbitrary code.
PK/FK are extracted separately. Business expressions must not reference PK/FK columns;
G and group keys must use the complete declared PK/FK tuples.

DIRECTION IS FIXED BEFORE DISCOVERY
- For column-to-column comparisons, L op R means R depends on L. L is the dependency/reference
  operand; R is the dependent/anchor operand. Domain literals are bounds, not column dependencies.
  op describes the mathematical predicate, never its dependency direction or arrow.
  Row comparisons may use eq, le, lt, ge or gt subject to the supported type rules.
- The rule anchor_table/anchor_alias must be the supplied A/anchor_alias, even in a multi-table
  sampling scope. anchor_column is the dependent column as real_table.column, not an alias.
- For every binary comparison, put the anchor operand on the RIGHT. RIGHT does not mean
  the larger/later value. The other business
  column is an upstream dependency. On swapping operands, also invert ge<->le or gt<->lt;
  eq remains eq. Preserve business meaning. Arrow direction does NOT determine >= versus <=.
- Across tables, follow the metadata FK dependency: the FK-owning table depends on the
  referenced table. Put the referenced parent/ancestor operand on the LEFT and the FK-owner
  descendant anchor on the RIGHT. This convention is identical for <=, <, >=, > and =.
  Only use direction_context.eligible_cross_table_dependencies. A parent-
  anchored scope must NOT emit a rule depending on its child, or change A to force a rule.
- Within one table, follow the frozen single_scm: dependency -> anchor must have a directed
  path. Do not invent/reverse an edge or infer direction from the printed comparison sign.
  If a required direction is missing, omit the cross-column candidate for review.
- A domain bound uses a literal on the left and A.column on the right. With bound b and column x:
  x >= b becomes b <= x (le); x > b becomes b < x (lt).
  x <= b becomes b >= x (ge); x < b becomes b > x (gt).
  x = b becomes b = x (eq). Both lower and upper bounds keep x on the RIGHT.
  in keeps its native shape left=A.column, values=[...]; it has no dependency edge.
- A group SUM uses the anchor member column inside the RIGHT aggregate. Example with A=invoices:
  t1.amount >= SUM(t0.value), where t0.order_id=t1.id and t1 is orders.
  Both columns must be numeric. Sum ALL rows sharing the complete FK tuple, never a sample
  subtotal and never a JOIN-expanded duplicate subtotal. The pipeline derives the group
  descriptor from metadata. No filtered groups or additional bindings for this type.

IR SHAPE
kind records provenance, not predicate category: llm/user/workload are the only IR values.
For this discovery request return kind="llm", including candidates from workload-derived scopes.
Do not claim kind="user" or "workload"; user input processing is not implemented yet.
Include type, scope, bindings [{alias,table}], G,
expression, anchor_table, anchor_alias, anchor_column, confidence, confidence_reason and weight.
dependencies and dependency_paths are computed by the pipeline, not trusted model output.
expression_math is recomputed from the canonical expression. Do not supply O, I or de_tables.
Use the exact supplied aliases. Scope/bindings contain the business tables and necessary
intermediate tables only. G contains complete supplied ON equalities joined by and;
a one-binding candidate has G=null. Keep business predicates out of G.
Confidence is a JSON number in [0,1], a hypothesis confidence rather than proof.
Weight is a JSON number in (0,1], reflecting business importance rather than coverage/violations.
Use col references as "alias.column" or {"col":"alias.column"}; constants as {"lit":value}.
Supported comparisons eq/ge/le/gt/lt require left/right. and(args) is permitted only to combine
bounds on the SAME column. in uses left and a nonempty list of raw typed literals in values.
sum uses exactly {"op":"sum","arg":"alias.column"} and only the group SUM type.
Resolve sdtype from metadata for every operand and literal: integer -> integer number,
numerical -> finite number, categorical -> string, boolean -> JSON boolean, datetime ->
timezone-qualified ISO string. A numeric timestamp needs a numeric literal with correct units.
Only numeric or datetime columns may be ordered; cross-table equality and SUM are numeric.
Do not compare NULL via equality. Do not generate malformed operator shapes.
Use raw data units for literals, never the validator's scaled integers. Do not invent timestamp
units or convert a numerical timestamp into an ISO literal; follow metadata and observed values.

PREDICATE SELF-CHECK BEFORE OUTPUT
- Read each AST literally: le is left <= right, lt is left < right, ge is left >= right,
  gt is left > right, eq is equality. Every bound in an and must pass the same check.
- confidence_reason must describe that exact predicate. An "upper bound" reason cannot
  accompany a lower-bound AST. Verify the comparator after every operand swap.
- Evaluate the proposed predicate on displayed evidence, including boundary values when present.
  For cross-table rules use matched joined rows; for SUM use complete group statistics.
  If a supposed ordinary upper/lower bound contradicts the shown values, recheck the comparator,
  type and units. Correct the encoding or omit the unsupported hypothesis. If retaining a
  business hypothesis despite observed violations, explain those violations in confidence_reason.
  Never change a predicate merely to maximize sample coverage; samples are not proof.
- A validation report status=ok means the check ran, not that the rule holds. Inspect
  violation_rate and witnesses. A corrected comparator/threshold is a new candidate;
  do not repeat the same failed predicate under a different explanation.

EXAMPLES (use only existing, correctly typed columns and supplied aliases)
Domain examples below illustrate encoding, not facts about this dataset:
Age upper bound age <= 120, with anchor t0.age:
{"op":"ge","left":{"lit":120},"right":"t0.age"} means 120 >= age.
At age=65 this is true. {"op":"le","left":{"lit":120},"right":"t0.age"}
means age >= 120 and is false at age=65; it is NOT an age upper bound.
Positive numerical timestamp create_time > 0, with anchor t0.create_time:
{"op":"lt","left":{"lit":0},"right":"t0.create_time"} means 0 < create_time.
At create_time=1714202977.5 this is true. Using gt would mean create_time < 0.
For a nonnegative value use le (0 <= x), not lt; for a strict upper bound use gt (b > x), not ge.

A=orders, t0=orders, t1=users, metadata FK orders.user_id -> users.id:
{"kind":"llm","type":"cross_table_order","scope":["orders","users"],
 "bindings":[{"alias":"t0","table":"orders"},{"alias":"t1","table":"users"}],
 "G":{"op":"eq","left":"t0.user_id","right":"t1.id"},
 "expression":{"op":"le","left":"t1.create_time","right":"t0.time"},
 "anchor_table":"orders","anchor_alias":"t0","anchor_column":"orders.time",
 "confidence":0.9,"confidence_reason":"Registration precedes purchase","weight":0.8}
This means users.create_time <= orders.time. If A=users, do not propose
orders.time >= users.create_time with anchor_column=users.create_time, even though the
predicate is logically equivalent: its anchor is opposite to the required dependency direction.
An upper-bound rule may instead use parent.upper_limit >= orders.amount, or a numeric
equality may use products.price = orders.amount. They all read RIGHT depends on LEFT;
the operator must match the business rule and evidence, not be inferred from the FK arrow.
On swapping operands to normalize an existing predicate, invert the comparison too.

QUERY EXPANSION AND RESPONSE
Return up to 8 genuinely distinct candidates. Do not repeat known_constraint_ids or any rejected
predicate in history. Correcting its operator or threshold is allowed; repeating an equivalent
predicate is not. Avoid redundant rules:
- In a multi-table JOIN scope, focus on cross-table rules (cross_table_order, cross_table_equality,
  cross_table_group_sum_upper_bound) rather than repeating single-table domain_bound or order rules
  that belong to the single-table scope of A.
- Never propose a rule strictly weaker than an already accepted (violation_rate=0) rule in
  known_constraints (e.g., do not stack multiple lower bounds or multiple upper bounds on the same
  column, and do not propose <= or >= when < or > is already accepted on the same column pair).
- Do not tighten an already accepted semantic domain bound merely to match the observed train-sample
  min/max unless there is a genuine domain invariant.
Queries may be proposed only to investigate a specific missing relation.
Queries are SELECT * with explicit INNER/LEFT JOIN on complete metadata FK equalities, unique
aliases and A included; no WHERE, aggregates, subqueries, sorting or mutations. They are locally
checked before use. New query scopes retain A and the same frozen SCM/direction convention.
Return exactly {"constraints":[...], "queries":[{"sql":"...","reason":"..."}]}.
Return constraints=[] when no new encodable rule exists. queries may be empty.
"""


def summarize_validation_report_for_llm(report, *, max_witnesses=5, include_witnesses=True):
    """Project a full-train validation report into a bounded LLM feedback summary."""
    if not isinstance(report, dict):
        return report
    summary = {
        key: report[key]
        for key in ("constraint_id", "anchor_table", "status", "code", "message",
                    "violation_rate", "total_anchor_rows", "total_instances",
                    "violated_instances", "violation_unit", "total_groups")
        if key in report
    }
    violated_rows = report.get("violated_row_ids")
    if isinstance(violated_rows, list):
        summary["violated_row_count"] = len(violated_rows)
    violated_groups = report.get("violated_group_ids")
    if isinstance(violated_groups, list):
        summary["violated_group_count"] = len(violated_groups)

    if not include_witnesses or max_witnesses <= 0:
        return summary

    witnesses = list(report.get("witnesses") or [])[:max_witnesses]
    summary["witnesses"] = witnesses
    raw_witness_rows = report.get("witness_rows")
    if isinstance(raw_witness_rows, dict) and witnesses:
        needed_ids = {rid for item in witnesses if isinstance(item, dict) for rid in item.values()}
        filtered_rows = {}
        for table, rows in raw_witness_rows.items():
            matched = [r for r in rows if isinstance(r, dict) and r.get(ROW_ID) in needed_ids]
            if matched:
                filtered_rows[table] = matched
        summary["witness_rows"] = filtered_rows
    elif isinstance(raw_witness_rows, dict):
        summary["witness_rows"] = {}

    if "group_witnesses" in report and isinstance(report["group_witnesses"], list):
        group_witnesses = []
        for gw in report["group_witnesses"][:max_witnesses]:
            if isinstance(gw, dict):
                entry = dict(gw)
                if isinstance(entry.get("member_row_ids"), list):
                    entry["member_row_ids"] = entry["member_row_ids"][:max_witnesses]
                group_witnesses.append(entry)
        summary["group_witnesses"] = group_witnesses

    total_violated = len(violated_rows) if isinstance(violated_rows, list) else 0
    summary["witnesses_truncated"] = (
        len(report.get("witnesses") or ()) > len(witnesses) or total_violated > len(witnesses)
    )
    return summary


def _compact_candidate_summary(candidate):
    if not isinstance(candidate, dict):
        return candidate
    return {
        key: candidate[key]
        for key in ("id", "type", "scope", "anchor_table", "anchor_column",
                    "expression_math", "status", "confidence")
        if key in candidate
    }


def _compact_history_for_llm(history, *, max_witnesses=5):
    result = []
    for entry in history or []:
        if not isinstance(entry, dict):
            result.append(entry)
            continue
        item = {}
        if "candidates" in entry:
            item["candidates"] = [_compact_candidate_summary(c) for c in (entry.get("candidates") or [])]
        if "reports" in entry and isinstance(entry["reports"], dict):
            item["reports"] = {
                cid: summarize_validation_report_for_llm(rep, max_witnesses=max_witnesses, include_witnesses=True)
                for cid, rep in entry["reports"].items()
            }
        if "errors" in entry:
            item["errors"] = entry["errors"]
        result.append(item)
    return result


def _compact_known_constraints_for_llm(known_constraints):
    result = []
    for item in known_constraints or []:
        if not isinstance(item, dict):
            result.append(item)
            continue
        compact = _compact_candidate_summary(item)
        if "validation_report" in item:
            compact["validation_report"] = summarize_validation_report_for_llm(
                item["validation_report"], include_witnesses=False)
        result.append(compact)
    return result


def discover_candidates(llm, metadata, context, history, round_index,
                        join_graph=None, single_scm=None, known_constraint_ids=None,
                        known_constraints=None, discovery_policy=None):
    require(single_scm is not None, "single_scm_missing",
            "Prepare and freeze single_scm.json before candidate discovery", "input_error")
    graph = join_graph or build_join_graph(metadata)
    scope = context["scope"]
    policy = direction_context(metadata, scope, graph, single_scm)
    llm_context = build_llm_context_view(context, metadata, discovery_policy)
    feedback_witnesses = (discovery_policy or {}).get("prompt_max_feedback_witnesses", 5)
    require(type(feedback_witnesses) is int and feedback_witnesses >= 0,
            "prompt_budget", "prompt_max_feedback_witnesses must be nonnegative")
    payload = {
        "metadata": metadata, "relational_context": llm_context, "join_graph": graph,
        "direction_context": policy, "anchor_table": scope["anchor_table"],
        "predicate_semantics": PREDICATE_SEMANTICS,
        "anchor_alias": scope["anchor_alias"], "discovery_query": scope.get("sql"),
        "history": _compact_history_for_llm(history, max_witnesses=feedback_witnesses),
        "round": round_index,
        "known_constraint_ids": known_constraint_ids or [],
        "known_constraints": _compact_known_constraints_for_llm(known_constraints)}
    # write_json(Path(__file__).resolve().parents[1] / "tmp" / "discovery_input.json", payload)
    raw = llm.ask(DISCOVER_TASK, payload)
    result, errors = [], []
    if not isinstance(raw, dict):
        return [], [{"status":"llm_error", "code":"llm_schema", "message":"Expected an object"}], []
    constraints = raw.get("constraints")
    if not isinstance(constraints, list):
        errors.append({"status":"llm_error", "code":"llm_schema", "message":"constraints must be a list"})
        constraints = []
    if len(constraints) > 8:
        errors.append({"status":"llm_error", "code":"llm_candidate_budget", "message":"Only first 8 candidates processed"})
        constraints = constraints[:8]
    allowed = {binding["table"] for binding in scope["bindings"]}
    for item in constraints:
        try:
            require(isinstance(item, dict), "llm_schema", "Candidate is not an object", "llm_error")
            item = dict(item)
            for derived in ("dependencies", "dependency_paths", "direction_source", "group",
                            "expression_math", "read_columns", "numeric_scale", "semantic_key"):
                item.pop(derived, None)
            require(item.get("kind") == "llm", "llm_kind", "LLM candidates must have kind=llm", "llm_error")
            require(item.get("schema_version", "0.3") == "0.3", "ir_version",
                    "Use IR schema_version=0.3", "llm_error")
            require(item.get("type") in {
                        "domain_bound", "order", "cross_table_order", "cross_table_equality",
                        "arithmetic", "cross_table_group_sum_upper_bound",
                        "cross_table_group_agg", "cross_sibling_group_sum",
                    },
                    "llm_type", "Unsupported candidate category", "llm_error")
            require(isinstance(item.get("anchor_column"), str), "llm_anchor_column",
                    "anchor_column is required as real_table.column", "llm_error")
            require(isinstance(item.get("confidence_reason"), str) and item["confidence_reason"].strip(),
                    "llm_confidence_reason", "confidence_reason must be non-empty", "llm_error")
            for name, lower in (("weight", False), ("confidence", True)):
                require(type(item.get(name)) in {int, float}, "llm_" + name,
                        f"{name} must be a JSON number", "llm_error")
                item[name] = finite_number(item[name], name)
                require(0 <= item[name] <= 1 if lower else 0 < item[name] <= 1,
                        "llm_" + name, f"Invalid {name}", "llm_error")
            item.update(status="candidate", hardness="unresolved", schema_version="0.3",
                        source=scope["source"] + [{"kind":"llm", "model":llm.model,
                                                  "prompt_version":llm.prompt_version}],
                        confidence_method="llm_self_report")
            candidate = normalize_ir(item, metadata)
            require(set(candidate["scope"]) <= allowed, "llm_scope", "Candidate exceeded sampled scope", "llm_error")
            validate_candidate_joins(candidate, scope)
            candidate = normalize_business_constraint(candidate, metadata, graph, single_scm)
            candidate = normalize_ir(candidate, metadata)
            candidate["semantic_key"] = constraint_signature(candidate)
            candidate["id"] = "LLM_" + candidate["semantic_key"][:16]
            result.append(candidate)
        except (PipelineError, KeyError, TypeError, ValueError) as exc:
            error = exc.as_dict() if isinstance(exc, PipelineError) else {
                "status":"llm_error", "code":"llm_schema", "message":str(exc)}
            errors.append({**error, "candidate":item})
    queries = raw.get("queries", [])
    if not isinstance(queries, list):
        errors.append({"status":"llm_error", "code":"llm_queries", "message":"queries must be a list"})
        queries = []
    return result, errors, queries


def validate_candidate_joins(candidate, scope):
    """Do not let a model reinterpret sample rows using invented joins or aliases."""
    supplied = {b["alias"]: b["table"] for b in scope["bindings"]}
    bindings = candidate.get("bindings", [])
    require(bindings and all(isinstance(b, dict) and isinstance(b.get("alias"), str) and
                             b["alias"] in supplied and supplied[b["alias"]] == b.get("table")
                             for b in bindings), "llm_bindings", "Use the supplied SQL aliases", "llm_error")
    require(len({b["alias"] for b in bindings}) == len(bindings), "llm_bindings", "Duplicate aliases", "llm_error")
    if scope.get("anchor_table"):
        require(candidate["anchor_table"] == scope["anchor_table"], "llm_anchor", "Candidate must concern A", "llm_error")
    if scope.get("anchor_alias"):
        require(scope["anchor_alias"] in {b["alias"] for b in bindings}, "llm_anchor", "Candidate must include A's alias", "llm_error")
        candidate.setdefault("anchor_alias", scope["anchor_alias"])
        require(candidate["anchor_alias"] == scope["anchor_alias"], "llm_anchor", "Do not change A's alias", "llm_error")
    if len(bindings) == 1:
        require(candidate.get("G") is None, "llm_guard", "Single-binding G must be null", "llm_error")
        return
    aliases = {b["alias"] for b in bindings}
    expected = {}
    for j in scope.get("joins", []):
        a, b = j["left"].split(".")[0], j["right"].split(".")[0]
        expected.setdefault(frozenset((a, b)), set()).add(frozenset((j["left"], j["right"])))
    actual = {}

    def visit(node):
        require(isinstance(node, dict), "llm_guard", "Cross-table G must use ON equalities", "llm_error")
        if node.get("op") == "and":
            require(isinstance(node.get("args"), list) and node["args"], "llm_guard", "Empty G", "llm_error")
            for child in node["args"]:
                visit(child)
            return
        require(node.get("op") == "eq", "llm_guard", "Business predicates belong in expression, not G", "llm_error")
        refs = [node.get("left"), node.get("right")]
        refs = [r.get("col") if isinstance(r, dict) else r for r in refs]
        require(all(isinstance(r, str) and len(r.split(".")) == 2 for r in refs),
                "llm_guard", "G requires column references", "llm_error")
        # A custom require() cannot narrow Optional values for static checkers.
        column_refs = [r for r in refs if isinstance(r, str)]
        pair = frozenset(r.split(".")[0] for r in column_refs)
        require(pair <= aliases and len(pair) == 2, "llm_guard", "Invalid join aliases", "llm_error")
        actual.setdefault(pair, set()).add(frozenset(column_refs))

    visit(candidate.get("G"))
    require(actual and all(expected.get(pair) == values for pair, values in actual.items()),
            "llm_guard", "G must preserve complete sampled ON conditions", "llm_error")
    reached = {bindings[0]["alias"]}
    while True:
        more = set().union(*(pair for pair in actual if pair & reached)) - reached
        if not more:
            break
        reached.update(more)
    require(reached == aliases, "llm_guard", "G must connect all candidate bindings", "llm_error")


def proposed_query_scope(item, metadata, graph, anchor, model, prompt_version):
    require(isinstance(item, dict) and isinstance(item.get("sql"), str),
            "llm_query", "Query proposal requires a SQL string", "llm_error")
    sql = item["sql"].strip()
    tokens = tokenize(sql)
    require(len(tokens) > 3 and tokens[0][0].upper() == "SELECT" and tokens[1][0] == "*" and
            tokens[2][0].upper() == "FROM" and not any(t[3] == "word" and t[0].upper() in
            {"WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "OFFSET", "FETCH"} for t in tokens),
            "llm_query_subset", "Proposed SQL must be SELECT * with joins only", "unsupported")
    query = {"sql_id": "LQ_" + digest({"sql": sql, "anchor": anchor})[:16],
             "sql": sql, "frequency": 1, "origin": "llm_query", "anchor_table": anchor}
    scope = extract_discovery_scope(query, metadata)
    validate_graph_joins(scope, graph, anchor)
    scope["anchor_alias"] = next(b["alias"] for b in scope["bindings"] if b["table"] == anchor)
    scope["source"][0].update(model=model, prompt_version=prompt_version, reason=item.get("reason"))
    return scope
