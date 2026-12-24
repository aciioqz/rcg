"""O2: project accepted Analysis constraints into separate table and column DAGs."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from ..constraints import normalize_ir
from ..core import PipelineError, digest, read_json, require
from ..dependency import STRUCTURAL, normalize_business_constraint
from ..join_graph import build_join_graph
from ..single_scm import normalize_table_scm, schema_only_scm, topological_order_or_break_cycles


SCHEMA_VERSION = "3"
BUSINESS_FIELDS = ("anchor_table", "anchor_alias", "anchor_column", "dependencies",
                   "dependency_paths", "direction_source", "dependency_convention",
                   "group", "read_columns", "numeric_scale", "expression")


@dataclass(frozen=True)
class DependencyGraph:
    schema_version: str
    dataset: str
    input_digest: str
    nodes: list
    edges: list
    topological_order: list
    graph_digest: str


@dataclass(frozen=True)
class StaticPlan:
    table_graph: DependencyGraph
    column_graph: DependencyGraph
    table_graph_path: Path
    column_graph_path: Path


def _load_inputs(context):
    """Use the exact Analysis snapshot selected by O1, or schema-only inputs in DP mode."""
    analysis = Path(context.paths["analysis"])
    cfg = getattr(context, "config", None) or {}
    dp_mode = bool(cfg.get("repair", {}).get("dp_postprocess", False))
    inputs = {}
    if dp_mode:
        # Strict DP isolation: always derive schema-only SCM from metadata, never read stale workspace SCM.
        inputs["metadata.normalized.json"] = context.metadata
        inputs["join_graph.json"] = build_join_graph(context.metadata)
        inputs["single_scm.json"] = schema_only_scm(context.metadata)
        inputs["constraints.ir.json"] = read_json(context.paths["constraints"])
    else:
        for name in ("metadata.normalized.json", "join_graph.json", "single_scm.json",
                     "constraints.ir.json"):
            context.budget.check()
            path = context.paths.get("constraints", analysis / name) if name == "constraints.ir.json" else analysis / name
            inputs[name] = read_json(path)
    metadata = inputs["metadata.normalized.json"]
    require(metadata == context.metadata, "optimization_static_metadata",
            "Analysis metadata differs from O1 metadata")
    for table, spec in metadata["tables"].items():
        require(isinstance(table, str) and table and "." not in table
                and all(isinstance(column, str) and column and "." not in column
                        for column in spec["columns"]), "optimization_static_identifier",
                f"Table/column names must be nonempty and cannot contain dots: {table}")

    join_graph = inputs["join_graph.json"]
    expected = build_join_graph(metadata)
    require(isinstance(join_graph, dict) and join_graph.keys() == expected.keys(),
            "optimization_static_join_graph", "Invalid Join Graph structure")
    for graph in (join_graph, expected):
        graph["nodes"] = sorted(graph["nodes"], key=lambda node: node["table"])
        graph["edges"] = sorted(graph["edges"], key=lambda edge: edge["edge_id"])
    require(join_graph == expected, "optimization_static_join_graph",
            "Join Graph differs from the declared metadata FKs")

    scm = inputs["single_scm.json"]
    require(isinstance(scm, dict) and scm.get("schema_version") == "1"
            and scm.get("metadata_digest") == digest(metadata)
            and isinstance(scm.get("tables"), dict)
            and set(scm["tables"]) == set(metadata["tables"])
            and scm.get("scm_digest") == digest(scm["tables"]),
            "optimization_static_scm", "Invalid SCM coverage, version or digest")
    for table, raw in scm["tables"].items():
        context.budget.check()
        checked = normalize_table_scm(raw, metadata, table)
        order = raw.get("topological_order")
        require(isinstance(order, list) and len(order) == len(checked["nodes"])
                and set(order) == set(checked["nodes"]),
                "optimization_static_scm", f"Invalid saved SCM order: {table}")
        positions = {node: index for index, node in enumerate(order)}
        require(all(positions[edge["source"]] < positions[edge["target"]]
                    for edge in checked["edges"]),
                "optimization_static_scm", f"Saved SCM order contradicts edges: {table}")

    rules = inputs["constraints.ir.json"]
    require(isinstance(rules, list), "optimization_static_ir",
            "constraints.ir.json must contain an array")
    seen = set()
    for index, rule in enumerate(rules):
        context.budget.check()
        require(isinstance(rule, dict), "optimization_static_ir", f"Invalid rule at {index}")
        cid = rule.get("id")
        require(isinstance(cid, str) and cid.strip() and cid not in seen,
                "optimization_static_ir", f"Duplicate or missing constraint ID: {cid}")
        seen.add(cid)
    return inputs


def _selected_rules(inputs, budget):
    metadata = inputs["metadata.normalized.json"]
    rules = []
    for raw in inputs["constraints.ir.json"]:
        budget.check()
        if raw.get("status") != "accepted" or raw.get("type") in STRUCTURAL:
            continue
        try:
            require(raw.get("schema_version") == "0.3", "optimization_static_ir",
                    "Expected published IR 0.3")
            rule = normalize_ir(raw, metadata)
            require(all(key in raw for key in BUSINESS_FIELDS), "optimization_static_ir",
                    "Missing published business direction fields")
            require(all(binding["alias"] and "." not in binding["alias"]
                        for binding in rule["bindings"]), "optimization_static_identifier",
                    "Aliases must be nonempty and cannot contain dots")
            scm_for_rule = inputs["single_scm.json"]
            if (rule["type"] == "order"
                    and scm_for_rule.get("semantics", "").startswith("schema_only_dp_postprocess")
                    and rule.get("dependency_paths")):
                path = rule["dependency_paths"][0].get("column_path", [])
                table = rule["anchor_table"]
                scm_for_rule = {
                    **scm_for_rule,
                    "tables": {
                        **scm_for_rule["tables"],
                        table: {
                            **scm_for_rule["tables"][table],
                            "edges": [{"source": a, "target": b} for a, b in zip(path, path[1:])],
                        },
                    },
                }
            checked = normalize_business_constraint(rule, metadata,
                inputs["join_graph.json"], scm_for_rule)
            require(all(raw[key] == checked[key] for key in BUSINESS_FIELDS),
                    "optimization_static_direction",
                    "Published direction/reads disagree with AST, Join Graph or frozen SCM")
            rules.append(rule)
        except PipelineError as exc:
            raise PipelineError(exc.status, exc.code, f"Constraint {raw['id']}: {exc}") from exc
    return sorted(rules, key=lambda rule: rule["id"])


def _edge(source, target, constraint_id):
    return {"name": f"{source}->{target}", "source": source, "target": target,
            "constraint_ids": [constraint_id]}


def _graph(node_ids, edges, dataset, input_digest, label):
    nodes = [{"name": name, "constraint_ids": sorted(ids)}
             for name, ids in sorted(node_ids.items())]
    edges.sort(key=lambda edge: (edge["source"], edge["target"], edge["constraint_ids"]))
    order, _, _ = topological_order_or_break_cycles(
        node_ids, [(edge["source"], edge["target"]) for edge in edges])
    payload = {"schema_version": SCHEMA_VERSION, "dataset": dataset,
               "input_digest": input_digest, "nodes": nodes, "edges": edges,
               "topological_order": order}
    return DependencyGraph(**payload, graph_digest=digest(payload))


def _build_graphs(inputs, context, input_digest):
    tables = {table: set() for table in context.metadata["tables"]}
    columns, table_edges, column_edges = {}, [], []
    for rule in _selected_rules(inputs, context.budget):
        cid = rule["id"]
        for table in rule["scope"]:
            tables[table].add(cid)
        pairs = {(f"{dep['table']}.{dep['column']}", rule["anchor_column"])
                 for dep in rule["dependencies"]}
        # Business operands only; join/group identity reads remain in the original IR.
        refs = {rule["anchor_column"]} | {source for source, _ in pairs}
        for ref in refs:
            columns.setdefault(ref, set()).add(cid)
        for source, target in sorted(pairs):
            column_edges.append(_edge(source, target, cid))
        # One edge per rule and ordered table pair; parallel rules remain distinct.
        table_pairs = {(source.split('.')[0], target.split('.')[0]) for source, target in pairs
                       if source.split('.')[0] != target.split('.')[0]}
        for source, target in sorted(table_pairs):
            table_edges.append(_edge(source, target, cid))
    context.budget.check()
    return (_graph(tables, table_edges, context.dataset, input_digest, "table graph"),
            _graph(columns, column_edges, context.dataset, input_digest, "column graph"))


def _cached(path, dataset, input_digest):
    if not path.exists():
        return None
    raw = read_json(path)
    if (raw.get("schema_version") != SCHEMA_VERSION or raw.get("dataset") != dataset
            or raw.get("input_digest") != input_digest):
        return None
    payload = {key: value for key, value in raw.items() if key != "graph_digest"}
    require(raw.get("graph_digest") == digest(payload), "optimization_static_cache",
            f"Graph checksum mismatch: {path}")
    names = [node["name"] for node in raw["nodes"]]
    require(len(names) == len(set(names)), "optimization_static_cache",
            f"Duplicate graph nodes: {path}")
    expected_order, _, _ = topological_order_or_break_cycles(
        names, [(edge["source"], edge["target"]) for edge in raw["edges"]])
    require(raw["topological_order"] == expected_order,
            "optimization_static_cache", f"Invalid saved DAG order: {path}")
    return DependencyGraph(**raw)


def _persist(graphs, paths, budget):
    """Validate both graphs before replacing either file; stage writes on the same disk."""
    parent = paths[0].parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dependency-graphs-", dir=parent) as directory:
        staged = []
        for graph, path in zip(graphs, paths):
            temporary = Path(directory) / path.name
            temporary.write_text(json.dumps(asdict(graph), ensure_ascii=False, indent=2,
                                            allow_nan=False) + "\n", encoding="utf-8")
            staged.append(temporary)
        budget.check()
        for temporary, path in zip(staged, paths):
            os.replace(temporary, path)


def build_static_dependency_graphs(context) -> StaticPlan:
    """Build/reuse accepted business DAGs; leave O1 hard-rule selection unchanged."""
    try:
        inputs = _load_inputs(context)
        input_digest = digest(inputs)
        parent = Path(context.paths["output"])
        paths = (parent / "table_dependency_graph.json", parent / "column_dependency_graph.json")
        graphs = tuple(_cached(path, context.dataset, input_digest) for path in paths)
        if any(graph is None for graph in graphs):
            graphs = _build_graphs(inputs, context, input_digest)
            _persist(graphs, paths, context.budget)
        context.budget.check()
        return StaticPlan(*graphs, *paths)
    except PipelineError as exc:
        if exc.status == "budget_exhausted":
            raise
        raise PipelineError("blocked_input", exc.code,
                            f"{context.dataset}: {exc}") from exc
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise PipelineError("blocked_input", "optimization_static_input",
                            f"{context.dataset}: {exc}") from exc
