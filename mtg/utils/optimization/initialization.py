"""O1：加载关联产物，冻结数据快照并建立修改权限和键索引。"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ..configuration import load_dataset_config
from ..constraints import extract_schema_constraints, normalize_ir
from ..core import PipelineError, digest, finite_number, read_json, require
from ..data import ORIGIN, ROW_ID, normalize_metadata, table_csv_paths
from ..dependency import (BUSINESS_TYPES, STRUCTURAL, normalize_business_constraint,
                          validate_table_dag)
from ..exact_values import NUMERIC_SCALE, runtime_value
from ..join_graph import build_join_graph
from ..paths import DatasetPaths
from ..single_scm import business_columns, key_columns
from ..validation import verify_database
from .thresholds import load_column_thresholds


def _freeze(value):
    """Make database snapshots and indices recursively read-only."""
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class Cell:
    row_index: int
    dtype: str
    original_value: object
    runtime_value: object
    mutable: bool


@dataclass
class OptimizationBudget:
    started_at: float
    limits: Mapping
    counters: dict = field(default_factory=dict)

    def remaining_seconds(self):
        return self.limits["timeout_seconds"] - (time.monotonic() - self.started_at)

    def check(self):
        require(self.remaining_seconds() >= 0,
                "optimization_timeout", "Optimization run timeout exceeded",
                "budget_exhausted")


@dataclass(frozen=True)
class OptimizationContext:
    dataset: str
    paths: Mapping
    metadata: dict
    column_thresholds: Optional[Mapping]
    join_graph: Mapping
    config: dict
    start_db: Mapping
    D0: Mapping
    candidate_db: dict
    accepted_constraints: tuple
    constraint_selection: tuple
    provenance: Mapping
    cell_registry: Mapping
    mutable_cells: frozenset
    pk_index: Mapping
    fk_forward: Mapping
    fk_reverse: Mapping
    versions: Mapping
    budget: OptimizationBudget


def _file(path):
    require(path.is_file(), "optimization_input_file", f"Required file missing: {path}")
    return path


def _restore_provenance(db, train, metadata, provenance, config):
    require(isinstance(provenance, dict) and set(provenance) == set(db),
            "row_provenance", "row_provenance.json must cover every D0 table")
    targets = set(config["target_tables"])
    for table, rows in db.items():
        entries = provenance[table]
        require(isinstance(entries, list) and len(entries) == len(rows),
                "row_provenance", f"Provenance row count differs from D0: {table}")
        seen_positions, seen_ids = set(), set()
        train_rows = {row[ROW_ID]: row for row in train[table]}
        for entry in entries:
            require(isinstance(entry, dict), "row_provenance", f"Invalid provenance in {table}")
            index, row_id, origin = (entry.get(key) for key in ("export_row", "row_id", "origin"))
            require(type(index) is int and 0 <= index < len(rows) and index not in seen_positions,
                    "row_provenance", f"Duplicate or invalid export_row in {table}: {index}")
            require(isinstance(row_id, str) and row_id and row_id not in seen_ids,
                    "row_provenance", f"Duplicate or invalid row_id in {table}: {row_id}")
            generated = isinstance(origin, str) and origin.startswith("generated:")
            require(origin == "train" or generated and origin[10:].isdigit(),
                    "row_provenance", f"Unknown origin in {table}: {origin}")
            if generated:
                require(table in targets, "row_provenance",
                        f"Generated row outside target_tables: {table}")
            else:
                require(config["generation_mode"] == "partial" and
                        (table not in targets or config["compose_policy"] == "append"),
                        "row_provenance", f"Retained train row forbidden by composition: {table}")
                original = train_rows.get(row_id)
                require(original is not None and all(rows[index][column] == original[column]
                        for column in metadata["tables"][table]["columns"]),
                        "row_provenance", f"Retained row does not match train: {table}/{row_id}")
            rows[index].update({ROW_ID: row_id, ORIGIN: origin})
            seen_positions.add(index)
            seen_ids.add(row_id)


def _select_constraints(raw, metadata, graph, budget):
    """Check published IR using Analysis semantics, without rediscovering rules."""
    require(isinstance(raw, list), "optimization_ir", "constraints.ir.json must contain an array")
    selected, report, seen = [], [], set()
    schema = extract_schema_constraints(metadata)
    derived_fields = ("anchor_alias", "anchor_column", "dependencies", "dependency_paths",
                      "direction_source", "dependency_convention", "group", "read_columns",
                      "numeric_scale", "expression")
    for index, item in enumerate(raw):
        budget.check()
        require(isinstance(item, dict), "optimization_ir", f"IR entry {index} must be an object")
        constraint_id = item.get("id")
        require(isinstance(constraint_id, str) and bool(constraint_id.strip())
                and constraint_id not in seen, "optimization_ir",
                f"Duplicate or missing constraint ID at entry {index}: {constraint_id}")
        seen.add(constraint_id)
        reason = "not_accepted"
        chosen = item.get("status") == "accepted"
        if chosen:
            require(item.get("schema_version") == "0.3", "optimization_ir",
                    f"Invalid accepted IR version at entry {index}")
            c = normalize_ir(item, metadata)
            if c["type"] in STRUCTURAL:
                keys = ("type", "anchor_table", "scope", "columns", "references", "nullable")
                require(any(all(c.get(key) == declared.get(key) for key in keys)
                            for declared in schema), "optimization_structure_ir",
                        f"Structural IR differs from metadata: {c['id']}")
                reason = "structural_from_metadata"
                chosen = False
            else:
                require(c["type"] in BUSINESS_TYPES and all(key in item for key in derived_fields),
                        "optimization_ir", f"Incomplete directional business IR: {c['id']}")
                # Within-table direction evidence is already in the published IR.
                # Check that evidence; do not generate an SCM or require another input file.
                scm = {"tables": {table: {"edges": []} for table in metadata["tables"]}}
                if c["type"] == "order":
                    require(len(c["dependencies"]) == len(c["dependency_paths"]) == 1,
                            "optimization_direction", f"Invalid single-table direction: {c['id']}")
                    dependency = c["dependencies"][0]
                    evidence = c["dependency_paths"][0]
                    table = c["anchor_table"]
                    path = evidence.get("column_path")
                    require(evidence.get("scm_table") == table and isinstance(path, list)
                            and len(path) >= 2 and all(isinstance(node, str) for node in path)
                            and len(set(path)) == len(path)
                            and set(path) <= set(business_columns(metadata, table))
                            and path[0] == f"{dependency['table']}.{dependency['column']}"
                            and path[-1] == c["anchor_column"],
                            "optimization_direction", f"Invalid SCM path evidence: {c['id']}")
                    scm["tables"][table]["edges"] = [
                        {"source": left, "target": right} for left, right in zip(path, path[1:])]
                normalized = normalize_business_constraint(c, metadata, graph, scm)
                require(all(item[key] == normalized[key] for key in derived_fields),
                        "optimization_direction", f"IR direction/expression differs from metadata: {c['id']}")
                selected.append(c)
                reason = "accepted_business"
        report.append({"input_index": index, "id": item.get("id"), "type": item.get("type"),
                       "status": item.get("status"), "hardness": item.get("hardness"),
                       "selected": chosen, "reason": reason})
    return tuple(selected), tuple(report)


def _build_indices(db, metadata, mutable_columns, immutable_columns, budget):
    pk_index, cells, mutable = {}, {}, set()
    for table, rows in db.items():
        spec = metadata["tables"][table]
        keys = key_columns(metadata, table)
        pk_index[table] = {}
        for index, row in enumerate(rows):
            budget.check()
            primary = tuple(row[column] for column in spec["primary_key"])
            pk_index[table][primary] = index
            for column, column_spec in spec["columns"].items():
                qualified = f"{table}.{column}"
                allowed = (row[ORIGIN].startswith("generated:") and qualified in mutable_columns
                           and qualified not in immutable_columns and column not in keys)
                identity = (table, primary, column)
                cells[identity] = Cell(index, column_spec["sdtype"], row[column],
                                       runtime_value(row[column], column_spec["sdtype"]), allowed)
                if allowed:
                    mutable.add(identity)
    forward, reverse = {}, {}
    for table, spec in metadata["tables"].items():
        for index, fk in enumerate(spec["foreign_keys"]):
            edge_id = f"FK:{table}:{index}"
            parent = fk["references"]["table"]
            forward[edge_id] = {}
            reverse[edge_id] = {primary: [] for primary in pk_index[parent]}
            for row in db[table]:
                budget.check()
                child_key = tuple(row[column] for column in spec["primary_key"])
                parent_key = tuple(row[column] for column in fk["columns"])
                parent_key = None if None in parent_key else parent_key
                forward[edge_id][child_key] = parent_key
                if parent_key is not None:
                    reverse[edge_id][parent_key].append(child_key)
    return _freeze(pk_index), MappingProxyType(cells), frozenset(mutable), _freeze(forward), _freeze(reverse)


def _initialize(dataset, started_at, locations, d0_dir, on_phase):
    # 1. Resolve the dataset and the fixed Analysis/Synthesis paths.
    require(locations.dataset == dataset, "dataset_paths", "Configured paths belong to a different dataset")
    base = locations.data_dir
    _file(base / "config.json")
    _file(base / "metadata.json")
    output_base = locations.workspace_dir
    analysis = output_base / "analysis"
    d0_path = Path(d0_dir).expanduser().resolve() if d0_dir is not None else locations.generated_dir
    paths = {"dataset": base, "train": base / "train", "metadata": base / "metadata.json",
             "config": base / "config.json", "column_thresholds": base / "gen" / "column_thresholds.json", "analysis": analysis,
             "constraints": analysis / "constraints.ir.json", "D0": d0_path,
             "provenance": d0_path / "row_provenance.json"}
    if paths["provenance"].exists():
        _file(paths["provenance"])

    # 2. Reuse shared configuration/CSV/metadata loading; Optimization does not need test CSVs.
    config, _ = load_dataset_config(dataset, dataset_dir=base)
    repair = config["repair"]
    disc_dp = config.get("discovery", {}).get("mode") == "dp_postprocess"
    dp_mode = bool(repair.get("dp_postprocess", False))
    require(disc_dp == dp_mode, "dp_config_conflict",
            "Conflicting DP settings: discovery.mode='dp_postprocess' and repair.dp_postprocess must agree",
            "input_error")
    external_constraints = (
        repair.get("external_constraints_path")
        or (config.get("discovery", {}).get("external_constraints_path") if dp_mode else None)
    )
    if external_constraints:
        paths["constraints"] = Path(external_constraints).expanduser().resolve()
    _file(paths["constraints"])
    require(repair["allowed_actions"] == ["set_cell"] and repair["reference_rows_mutable"] is False,
            "optimization_permissions", "Only set_cell on generated rows is supported")
    timeout = finite_number(repair["timeout_seconds"], "repair.timeout_seconds")
    require(timeout > 0, "optimization_budget", "repair.timeout_seconds must be positive")
    limits = {key: value for key, value in repair.items()
              if key.startswith("max_") or key.endswith("timeout_seconds")}
    limits["timeout_seconds"] = timeout
    for key, value in limits.items():
        if key.startswith("max_"):
            require(type(value) is int and value >= 0, "optimization_budget",
                    f"repair.{key} must be a nonnegative integer")
        else:
            require(finite_number(value, f"repair.{key}") > 0, "optimization_budget",
                    f"repair.{key} must be positive")
    budget = OptimizationBudget(started_at, _freeze(limits))
    budget.check()
    if on_phase is not None:
        on_phase('load_metadata')
    raw_metadata = read_json(paths["metadata"])
    d0_paths = table_csv_paths(d0_path, raw_metadata["tables"])
    if dp_mode:
        # Mode 1 (DP-Preserving Post-Processing): physically isolate private train data.
        metadata, d0 = normalize_metadata(raw_metadata, d0_paths, config["csv_null_values"], "generated:0")
        train = {table: [] for table in metadata["tables"]}
        from ..repair_config import validate_repair_configuration
        validate_repair_configuration(repair, metadata)
        column_thresholds = None
    else:
        train_paths = {table: _file(paths["train"] / f"{table}.csv") for table in raw_metadata["tables"]}
        if on_phase is not None:
            on_phase('load_train')
        metadata, train = normalize_metadata(raw_metadata, train_paths, config["csv_null_values"], "train")
        if on_phase is not None:
            on_phase('load_generated')
        d0_metadata, d0 = normalize_metadata(metadata, d0_paths, config["csv_null_values"], "generated:0")
        require(metadata == d0_metadata, "optimization_schema", "D0 schema differs from train metadata")
        from ..repair_config import validate_repair_configuration
        validate_repair_configuration(repair, metadata)
        if on_phase is not None:
            on_phase('thresholds')
        column_thresholds = load_column_thresholds(paths["column_thresholds"], metadata, train, budget)
    if paths["provenance"].exists():
        provenance = read_json(paths["provenance"])
        require(not dp_mode or all(e.get("origin") != "train" for entries in provenance.values() for e in entries),
                "dp_postprocess_provenance", "DP post-processing forbids retained private train rows")
        _restore_provenance(d0, train, metadata, provenance, config)
    else:
        # CSV-only Synthesis output means every row of every D0 table is newly generated.
        # Keep the shared CSV reader's internal identities; do not create a provenance file.
        provenance = {
            table: [{"export_row": index, "row_id": row[ROW_ID], "origin": row[ORIGIN]}
                    for index, row in enumerate(rows)]
            for table, rows in d0.items()}
    budget.check()
    if on_phase is not None:
        on_phase('schema_audit')
    graph = build_join_graph(metadata)
    if not dp_mode:
        validate_table_dag(metadata, graph)
    audit = verify_database(d0, metadata, extract_schema_constraints(metadata), config["validation"])
    require(audit["feasible"], "optimization_structure",
            "D0 PK/FK audit failed: " + str({key: report for key, report in audit["reports"].items()
                                           if report["violated_row_ids"] or report["status"] not in {"ok", "not_applicable"}}))
    budget.check()

    # 3. Select accepted business rules regardless of hardness; O3 detects their violations.
    constraints, selection = _select_constraints(read_json(paths["constraints"]), metadata, graph, budget)

    # 4. Freeze the baseline roles and derive permissions without widening empty whitelists.
    columns = {f"{table}.{column}" for table, spec in metadata["tables"].items()
               for column in spec["columns"]}
    for key in ("mutable_columns", "immutable_columns"):
        require(isinstance(repair[key], list) and all(isinstance(value, str) for value in repair[key])
                and set(repair[key]) <= columns, "optimization_permissions",
                f"repair.{key} must contain existing table.column names")
    if on_phase is not None:
        on_phase('copy_candidate')
    candidate = copy.deepcopy(d0)

    # 5. Register full primary-key cell identities and all forward/reverse FK references.
    if on_phase is not None:
        on_phase('index_cells')
    pk, cells, mutable, forward, reverse = _build_indices(
        d0, metadata, set(repair["mutable_columns"]), set(repair["immutable_columns"]), budget)

    # 6. Fix snapshots and units; O8 creates versions only when saving changed data.
    if on_phase is not None:
        on_phase('version_hashes')
    versions = {"metadata": digest(metadata), "config": digest(config), "start_db": digest(train),
                "D0": digest(d0), "accepted_constraints": digest(constraints), "provenance": digest(provenance),
                "column_thresholds": digest(column_thresholds), "numeric_scale": NUMERIC_SCALE, "datetime_unit": "UTC_microseconds"}
    budget.counters.update(loaded_rows=sum(map(len, train.values())) + sum(map(len, d0.values())),
                           accepted_constraints=len(constraints), instances=0, scope_rows=0,
                           component_cells=0, expansions=0)
    budget.check()
    paths["output"] = output_base / "optimization"
    if on_phase is not None:
        on_phase('freeze_context')
    return OptimizationContext(
        dataset=dataset,
        paths=MappingProxyType(paths), metadata=metadata, column_thresholds=_freeze(column_thresholds), join_graph=_freeze(graph), config=config,
        start_db=_freeze(train), D0=_freeze(d0), candidate_db=candidate,
        accepted_constraints=constraints, constraint_selection=selection, provenance=_freeze(provenance),
        cell_registry=cells, mutable_cells=mutable, pk_index=pk, fk_forward=forward,
        fk_reverse=reverse, versions=_freeze(versions), budget=budget)


def initialize_optimization(dataset, *, paths=None, d0_dir=None, on_phase=None) -> OptimizationContext:
    """Load O1 from conventional paths; invalid input raises PipelineError(blocked_input)."""
    started_at = time.monotonic()
    try:
        locations = paths if paths is not None else DatasetPaths.conventional(dataset)
        return _initialize(dataset, started_at, locations, d0_dir, on_phase)
    except PipelineError as exc:
        if exc.status == "budget_exhausted":
            raise
        raise PipelineError("blocked_input", exc.code, str(exc)) from exc
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise PipelineError("blocked_input", "optimization_input", str(exc)) from exc
