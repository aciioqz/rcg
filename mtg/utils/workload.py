"""Strict SQL subset: SELECT FROM named tables and explicit INNER/LEFT equi-JOIN.

The lexer preserves exact source text, quoted semicolons, and comments. Unsupported
syntax has an explicit outcome; SQL text is never executed to obtain samples.
"""
import csv
import re
import sqlite3
from collections import Counter
from pathlib import Path

from .core import PipelineError, require
from .join_graph import build_join_graph, generate_graph_queries

TOKEN = re.compile(r"(?P<space>\s+)|(?P<line>--[^\n]*(?:\n|$))|(?P<block>/\*[\s\S]*?\*/)|"
                   r"(?P<string>'(?:''|[^'])*')|(?P<quoted>\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`)|"
                   r"(?P<word>[A-Za-z_][A-Za-z_0-9]*)|(?P<number>\d+(?:\.\d+)?)|"
                   r"(?P<symbol><=|>=|<>|!=|[.,;()=*<>+/%-])")


def tokenize(text):
    result, pos = [], 0
    while pos < len(text):
        match = TOKEN.match(text, pos)
        if match is None:
            raise PipelineError("unsupported", "C-10", f"Unsupported SQL token at offset {pos}")
        if match.lastgroup not in {"space", "line", "block"}:
            result.append((match.group(), match.start(), match.end(), match.lastgroup))
        pos = match.end()
    return result


def load_select_workload(text):
    tokens, start, statements = tokenize(text), 0, []
    for token, _, end, kind in tokens:
        if token == ";" and kind == "symbol":
            raw = text[start:end].strip()
            if any(t[0] != ";" for t in tokenize(raw)):
                statements.append(raw)
            start = end
    tail = text[start:].strip()
    if tokenize(tail):
        statements.append(tail)
    # Exact text after stripping only boundary whitespace; comments remain significant.
    return [{"sql_id": f"Q{i + 1}", "sql": sql, "frequency": frequency}
            for i, (sql, frequency) in enumerate(Counter(statements).items())]


def load_workload_directory(path):
    """Load one SQL statement per file and frequencies declared by fre.csv."""
    if path is None:
        return []
    directory = Path(path)
    require(directory.is_dir(), "workload", f"Workload directory not found: {directory}")
    sql_files = sorted((item for item in directory.glob("*.sql") if item.is_file()),
                       key=lambda item: item.name)
    frequency_path = directory / "fre.csv"
    if not sql_files and not frequency_path.exists():
        return []
    require(frequency_path.is_file(), "workload_frequency",
            "constraints/workload/fre.csv is required when SQL files are present")
    with frequency_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == ["sql_name", "num"], "workload_frequency",
                "fre.csv header must be sql_name,num")
        frequencies = {}
        for row in reader:
            name = (row.get("sql_name") or "").strip()
            require(name and name not in frequencies, "workload_frequency",
                    f"Duplicate or empty sql_name: {name}")
            try:
                count = int((row.get("num") or "").strip())
            except ValueError as exc:
                raise PipelineError("input_error", "workload_frequency",
                                    f"Invalid frequency for {name}") from exc
            require(count > 0, "workload_frequency", f"Frequency must be positive: {name}")
            frequencies[name] = count
    names = {item.name for item in sql_files}
    require(set(frequencies) == names, "workload_frequency",
            "fre.csv must contain exactly one row for every .sql file")
    merged = {}
    for sql_file in sql_files:
        parsed = load_select_workload(sql_file.read_text(encoding="utf-8"))
        require(len(parsed) == 1 and parsed[0]["frequency"] == 1, "workload_sql",
                f"{sql_file.name} must contain exactly one SQL statement")
        sql = parsed[0]["sql"]
        record = merged.setdefault(sql, {"sql": sql, "frequency": 0, "sql_names": []})
        record["frequency"] += frequencies[sql_file.name]
        record["sql_names"].append(sql_file.name)
    return [{"sql_id": f"Q{i + 1}", **record}
            for i, record in enumerate(merged.values())]


def _name(token):
    value, _, _, kind = token
    require(kind in {"word", "quoted"}, "sql_identifier", f"Expected identifier, got {value}", "unsupported")
    if kind == "quoted":
        return value[1:-1].replace(value[0] * 2, value[0])
    return value


def _keyword(token, word):
    return token[3] == "word" and token[0].upper() == word


def extract_discovery_scope(query, metadata):
    ts = tokenize(query["sql"])
    require(ts and _keyword(ts[0], "SELECT"), "C-10", "Only SELECT workloads supported", "unsupported")
    require(not any(t[3] == "symbol" and t[0] == ";" for t in ts[:-1]),
            "C-10", "A discovery query must contain exactly one statement", "unsupported")
    # Compile against an empty schema: validate the ignored filter/projection syntax
    # without executing the workload or exposing its predicates to sampling.
    conn = sqlite3.connect(":memory:")
    quoted = lambda name: '"' + name.replace('"', '""') + '"'
    try:
        for table, spec in metadata["tables"].items():
            conn.execute(f"CREATE TABLE {quoted(table)} ({','.join(quoted(c) for c in spec['columns'])})")
        conn.execute("PRAGMA query_only=ON")
        conn.execute("EXPLAIN " + query["sql"])
    except sqlite3.Error as exc:
        raise PipelineError("unsupported", "C-10", f"SQL is outside the SQLite validation dialect: {exc}") from exc
    finally:
        conn.close()
    # TODO[C-10]: CTEs, nested SELECT, implicit WHERE joins, OR joins, and dialect extensions.
    require(sum(_keyword(t, "SELECT") for t in ts) == 1 and
            not any(t[3] == "word" and t[0].upper() in {"UNION", "INTERSECT", "EXCEPT"} for t in ts),
            "C-10", "Nested/set queries are unsupported", "unsupported")
    positions = [i for i, t in enumerate(ts) if _keyword(t, "FROM")]
    require(len(positions) == 1, "C-10", "Exactly one FROM required", "unsupported")
    i, bindings, joins = positions[0] + 1, [], []
    stops = {"WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "OFFSET", "FETCH"}
    reserved = stops | {"JOIN", "INNER", "LEFT", "OUTER", "ON", "RIGHT", "FULL", "CROSS"}

    def table_ref(index):
        require(index < len(ts), "C-10", "Missing relation", "unsupported")
        table = _name(ts[index])
        require(table in metadata["tables"], "unknown_table", table, "unsupported")
        index += 1
        alias = table
        if index < len(ts) and _keyword(ts[index], "AS"):
            index += 1
            require(index < len(ts), "C-10", "Missing alias", "unsupported")
            alias, index = _name(ts[index]), index + 1
        elif index < len(ts) and ts[index][3] in {"word", "quoted"} and ts[index][0].upper() not in reserved:
            alias, index = _name(ts[index]), index + 1
        require(alias not in {b["alias"] for b in bindings}, "alias", "Duplicate SQL alias", "unsupported")
        bindings.append({"alias": alias, "table": table})
        return index

    def column_ref(index):
        require(index + 2 < len(ts) and ts[index + 1][0] == ".", "C-10",
                "JOIN columns must be alias.column", "unsupported")
        alias, column = _name(ts[index]), _name(ts[index + 2])
        table = next((b["table"] for b in bindings if b["alias"] == alias), None)
        require(table is not None and column in metadata["tables"][table]["columns"],
                "join_column", f"Unknown JOIN column {alias}.{column}", "unsupported")
        return f"{alias}.{column}", index + 3

    i = table_ref(i)
    while i < len(ts) and ts[i][0] != ";":
        if ts[i][3] == "word" and ts[i][0].upper() in stops:
            break  # Business filters intentionally do not enter sampling.
        require(ts[i][0] != ",", "C-10", "Implicit FROM/WHERE joins need explicit policy", "unsupported")
        join_type = "inner"
        if _keyword(ts[i], "INNER") or _keyword(ts[i], "LEFT"):
            join_type = ts[i][0].lower()
            i += 1
            if i < len(ts) and _keyword(ts[i], "OUTER"):
                i += 1
        require(i < len(ts) and _keyword(ts[i], "JOIN"), "C-10", "Only INNER/LEFT JOIN supported", "unsupported")
        previous = {b["alias"] for b in bindings}
        i = table_ref(i + 1)
        new_alias = bindings[-1]["alias"]
        require(i < len(ts) and _keyword(ts[i], "ON"), "C-10", "Explicit ON required", "unsupported")
        i += 1
        while True:
            left, i = column_ref(i)
            require(i < len(ts) and ts[i][0] == "=", "C-10", "Only equi-JOIN supported", "unsupported")
            right, i = column_ref(i + 1)
            aliases = {left.split(".")[0], right.split(".")[0]}
            require(new_alias in aliases and bool(aliases & previous), "C-10", "JOIN must connect the new table", "unsupported")
            joins.append({"op": "eq", "left": left, "right": right, "join_type": join_type})
            if i < len(ts) and _keyword(ts[i], "AND"):
                i += 1
            else:
                break
    origin = query.get("origin", "workload")
    return {"scope_id": query["sql_id"], "bindings": bindings, "joins": joins,
            "sql": query["sql"], "query_origin": origin,
            "anchor_table": query.get("anchor_table"), "anchor_alias": query.get("anchor_alias"),
            "source": [{"kind": origin + "_scope", "sql_ids": [query["sql_id"]],
                        "frequency": query["frequency"],
                        "edge_ids": query.get("edge_ids", [])}], "business_filters_applied": False}


def _select_workload_anchor(scope, graph):
    """Prefer bindings[0] when it has an upstream FK parent; else pick the first FK sink child."""
    bindings = scope["bindings"]
    if len(bindings) <= 1 or not scope["joins"]:
        return bindings[0]
    from .dependency import fk_alias_edges
    predicates = [{"op": "eq", "left": j["left"], "right": j["right"]} for j in scope["joins"]]
    guard = predicates[0] if len(predicates) == 1 else {"op": "and", "args": predicates}
    edges = fk_alias_edges(bindings, guard, graph, strict=False)
    if not edges:
        return bindings[0]
    has_parent = {edge["target"] for edge in edges}
    has_child = {edge["source"] for edge in edges}
    first = bindings[0]
    if first["alias"] in has_parent:
        return first
    for binding in bindings:
        if binding["alias"] in has_parent and binding["alias"] not in has_child:
            return binding
    for binding in bindings:
        if binding["alias"] in has_parent:
            return binding
    return first


def extract_discovery_scopes(queries, metadata, join_graph=None, max_join_hops=2):
    """Discover all metadata tables, independently of generation targets."""
    graph = join_graph or build_join_graph(metadata)
    graph_queries = generate_graph_queries(graph, list(metadata["tables"]), max_join_hops)
    scopes, diagnostics = [], []
    for q in graph_queries + queries:
        try:
            scope = extract_discovery_scope(q, metadata)
            if not scope["anchor_table"]:
                chosen = _select_workload_anchor(scope, graph)
                scope["anchor_table"] = chosen["table"]
                scope["anchor_alias"] = chosen["alias"]
            scopes.append(scope)
        except PipelineError as exc:
            diagnostics.append({"sql_id": q["sql_id"], **exc.as_dict()})
    return scopes, diagnostics
