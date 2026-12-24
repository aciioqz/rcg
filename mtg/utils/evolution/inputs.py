"""Read direct datasets or published Optimization results for Evolution."""
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import re
import time

import config as settings

from ..core import PipelineError, digest, finite_number, read_json, require
from ..configuration import load_dataset_config
from ..data import normalize_metadata, ORIGIN, ROW_ID, table_csv_paths
from ..exact_values import NUMERIC_SCALE, runtime_value
from ..join_graph import build_join_graph
from ..paths import output_directory
from ..single_scm import key_columns
from ..optimization.factors import validate_artifact
from ..optimization.initialization import (Cell, OptimizationBudget, initialize_optimization,
                                          _restore_provenance, _select_constraints)
from ..optimization.thresholds import load_column_thresholds
from ..optimization.traceback import _edits
from .evaluation import DatasetCandidate, freeze, plain


@dataclass(frozen=True)
class SavedOptimizationCandidate:
    """Published fields needed for evaluation, without reconstructing a live repair plan."""
    context: object
    status: str
    repaired_db: object
    edit_log: tuple
    objective_value: Fraction
    verification_report: object
    output_path: object
    output_version: object
    input_versions: object
    candidate_digest: str


@dataclass(frozen=True)
class DatasetContext:
    dataset: str
    metadata: object
    config: object
    start_db: object
    D0: object
    accepted_constraints: tuple
    provenance: object
    column_thresholds: object
    cell_registry: object
    mutable_cells: frozenset
    versions: object
    paths: object


def _require(condition, code, message):
    require(condition, code, message, "blocked_input")


def _locations(input_path, paths=None):
    path = Path(input_path).expanduser().resolve()
    _require(path.is_dir(), "evolution_input_path", f"Input directory does not exist: {path}")
    if paths is not None:
        if path == paths.generated_dir:
            return paths.dataset, None, path, "D0", "dataset"
        if path.is_relative_to(paths.data_dir):
            parts = path.relative_to(paths.data_dir).parts
            return paths.dataset, None, path, "/".join(("data", *parts)), "dataset"
        _require(path.is_relative_to(paths.workspace_dir), "evolution_input_path",
                 "Input must be in the configured data, generated or workspace directory")
        parts = (paths.dataset, *path.relative_to(paths.workspace_dir).parts)
    else:
        data_root = Path(settings.DATA_ROOT).resolve()
        if path.is_relative_to(data_root):
            parts = path.relative_to(data_root).parts
            _require(parts, "evolution_input_path", "Select a dataset under DATA_ROOT")
            return parts[0], None, path, "/".join(("data", *parts[1:])), "dataset"
        output_root = Path(settings.OUTPUT_ROOT).resolve()
        _require(path.is_relative_to(output_root), "evolution_input_path", "Input must be under DATA_ROOT or OUTPUT_ROOT")
        parts = path.relative_to(output_root).parts
    if parts[1:] == ("synthesis", "D0"):
        return parts[0], None, path, "D0", "dataset"
    if path.name == "repaired":
        path = path.parent
    if re.fullmatch(r"v[0-9]+", path.name) and path.parent.name == "optimization":
        dataset_root, directory, data, version = path.parent.parent, path, path / "repaired", path.name
    else:
        _require(False, "evolution_input_path", "Use optimization/vN, a Synthesis dataset or a dataset under DATA_ROOT")
    dataset = paths.dataset if paths is not None else dataset_root.name
    workspace = paths.workspace_dir if paths is not None else output_directory(dataset)
    _require(dataset_root == workspace, "evolution_input_path",
             "Input must belong to the configured dataset workspace")
    return dataset, directory, data, version, "optimization"


def _dataset_candidate(dataset, data, version, paths=None):
    """Prepare reference statistics and rules without reading any Optimization files."""
    config, base = load_dataset_config(dataset, dataset_dir=paths.data_dir if paths else None)
    raw_metadata = read_json(base / "metadata.json")
    metadata, train = normalize_metadata(raw_metadata,
        {table: base / "train" / f"{table}.csv" for table in raw_metadata["tables"]},
        config["csv_null_values"], "train")
    reference_input = version == "data" or version.startswith("data/")
    schema, db = normalize_metadata(metadata, table_csv_paths(data, metadata["tables"]),
                                    config["csv_null_values"], "reference" if reference_input else "generated:0")
    _require(schema == metadata, "evolution_input_schema", "Dataset schema differs from TRAIN metadata")
    if not reference_input and (data / "row_provenance.json").exists():
        _restore_provenance(db, train, metadata, read_json(data / "row_provenance.json"), config)
    provenance = {table: [{"export_row": index, "row_id": row[ROW_ID], "origin": row[ORIGIN]}
                         for index, row in enumerate(rows)] for table, rows in db.items()}
    workspace = paths.workspace_dir if paths is not None else output_directory(dataset)
    analysis = workspace / "analysis"
    ir_path = analysis / "constraints.ir.json"
    timeout = finite_number(config["repair"]["timeout_seconds"], "repair.timeout_seconds")
    _require(timeout > 0, "evolution_input_budget", "Input preparation timeout must be positive")
    budget = OptimizationBudget(time.monotonic(), {"timeout_seconds": timeout})
    constraints = _select_constraints(read_json(ir_path), metadata, build_join_graph(metadata), budget)[0] if ir_path.exists() else ()
    thresholds = load_column_thresholds(base / "gen" / "column_thresholds.json", metadata, train, budget)
    registry, mutable = {}, set()
    for table, rows in db.items():
        protected = key_columns(metadata, table)
        for index, row in enumerate(rows):
            primary = tuple(row[column] for column in metadata["tables"][table]["primary_key"])
            for column, spec in metadata["tables"][table]["columns"].items():
                name, cell = f"{table}.{column}", (table, primary, column)
                allowed = (row[ORIGIN].startswith("generated:") and name in config["repair"]["mutable_columns"]
                           and name not in config["repair"]["immutable_columns"] and column not in protected)
                registry[cell] = Cell(index, spec["sdtype"], row[column], runtime_value(row[column], spec["sdtype"]), allowed)
                if allowed:
                    mutable.add(cell)
    versions = {"metadata": digest(metadata), "config": digest(config), "start_db": digest(train),
                "D0": digest(db), "accepted_constraints": digest(constraints), "provenance": digest(provenance),
                "column_thresholds": digest(thresholds), "numeric_scale": NUMERIC_SCALE, "datetime_unit": "UTC_microseconds"}
    paths = {"train": base / "train", "metadata": base / "metadata.json", "analysis": analysis,
             "constraints": ir_path, "D0": data}
    context = DatasetContext(dataset, metadata, config, freeze(train), freeze(db), freeze(constraints),
                             freeze(provenance), freeze(thresholds), freeze(registry), frozenset(mutable), freeze(versions), freeze(paths))
    diagnostic = {"code": "direct_dataset", "input_path": str(data),
                  "constraint_scope": "metadata_and_accepted" if ir_path.exists() else "metadata_only",
                  "constraints_path": str(ir_path) if ir_path.exists() else None,
                  "accepted_business_rules": len(constraints), "optimization_receipt_required": False}
    return DatasetCandidate(context, freeze(db), version, data, (freeze(diagnostic),))


def load_evolution_candidate(input_path, *, paths=None):
    """Direct datasets use an independent audit; Optimization versions require O9."""
    try:
        dataset, directory, data, version, kind = _locations(input_path, paths)
        if kind == "dataset":
            return _dataset_candidate(dataset, data, version, paths)
        receipt = read_json(directory / "result.json")
        _require(receipt["schema_version"] == "1" and receipt["stage"] == "O9"
                 and receipt["status"] in {"verified_optimal", "verified_feasible"}
                 and "O9" in receipt["completed_stages"],
                 "evolution_input_receipt", "Input requires a successfully published O9 result")
        _require(receipt["dataset"] == dataset and receipt["output_version"] == version
                 and Path(receipt["data_source"]).resolve() == data
                 and Path(receipt["output_path"]).resolve() == directory,
                 "evolution_input_receipt", "O9 receipt does not identify the selected input directory")
        verification = read_json(directory / "verification.json")
        scope = read_json(directory / "scope_report.json")
        _require(digest(verification) == receipt["verification_digest"] and digest(scope) == receipt["scope_digest"],
                 "evolution_input_reports", "Verification/scope reports do not match the O9 receipt")
        _require(verification["audit_complete"] is True and verification["feasible"] is True
                 and verification["status"] == receipt["status"]
                 and verification["input_versions"] == receipt["input_versions"]
                 and verification["candidate_digest"] == receipt["candidate_digest"],
                 "evolution_input_reports", "O9 verification is incomplete or belongs to a different candidate")

        # O1 loads TRAIN/D0, schema, accepted rules and permissions without writing files.
        workspace = paths.workspace_dir if paths is not None else output_directory(dataset)
        analysis_root = workspace / "analysis"
        analysis = Path(receipt["source_paths"]["analysis"]).resolve()
        _require(analysis == analysis_root,
                 "evolution_input_analysis", "Analysis source must be the recorded dataset Analysis directory")
        d0 = Path(receipt["source_paths"]["D0"]).resolve()
        _require(d0 == workspace / "synthesis" / "D0"
                 or paths is not None and d0 == paths.generated_dir,
                 "evolution_input_sources", "D0 must be a configured generated input or Synthesis output")
        context = initialize_optimization(dataset, paths=paths, d0_dir=d0)
        _require(dict(context.versions) == receipt["input_versions"], "evolution_input_versions",
                 "Current TRAIN/D0/schema/config/constraints differ from this Optimization input snapshot")
        _require(all(Path(receipt["source_paths"][name]).resolve() == Path(path).resolve()
                     for name, path in context.paths.items()),
                 "evolution_input_sources", "Recorded source paths differ from the loaded dataset")

        tables = context.metadata["tables"]
        _require({path.name for path in data.iterdir()} ==
                 {f"{table}.csv" for table in tables} | {"row_provenance.json"},
                 "evolution_input_tables", "Repaired directory must contain all table CSVs and row provenance")
        metadata, candidate = normalize_metadata(context.metadata,
            {table: data / f"{table}.csv" for table in tables}, context.config["csv_null_values"], "generated:0")
        _require(metadata == context.metadata, "evolution_input_schema", "Candidate schema differs from its input snapshot")
        _restore_provenance(candidate, context.start_db, context.metadata,
                            read_json(data / "row_provenance.json"), context.config)
        edits = [json.loads(line) for line in
                 (directory / "edits.jsonl").read_text(encoding="utf-8").splitlines()]
        manifest = read_json(directory / "dataset_manifest.json")
        _require(manifest["dataset"] == dataset and manifest["output_version"] == version
                 and manifest["input_versions"] == receipt["input_versions"]
                 and manifest["candidate_digest"] == receipt["candidate_digest"]
                 and manifest["edit_count"] == len(edits),
                 "evolution_input_manifest", "Saved candidate manifest differs from the published result")
        _require(digest(candidate) == receipt["candidate_digest"],
                 "evolution_input_candidate", "Candidate CSV/provenance digest differs from the O9 receipt")
        actual_edits, _ = _edits(context, candidate)
        _require(actual_edits == edits and len(edits) == receipt["edit_count"],
                 "evolution_input_edits", "Candidate changes, permissions and saved edits do not agree")

        plan = read_json(directory / "repair_plan.json")
        validate_artifact(plan, receipt["upstream_digest"], "O8")
        payload = plan["payload"]
        _require({key: value for key, value in plan["input_versions"].items() if key != "current"}
                 == receipt["input_versions"] and payload["candidate_digest"] == receipt["candidate_digest"]
                 and payload["edits"] == edits and payload["objective_value"] == receipt["objective_value"]
                 and payload["output_version"] == version,
                 "evolution_input_plan", "O8 repair plan differs from the published candidate")
        cost = receipt["objective_value"]
        _require(type(cost["numerator"]) is int and type(cost["denominator"]) is int and cost["denominator"] > 0,
                 "evolution_input_objective", "Expected an exact rational modification cost")
        objective = Fraction(cost["numerator"], cost["denominator"])
        _require(objective >= 0, "evolution_input_objective", "Modification cost must be nonnegative")
        return SavedOptimizationCandidate(context, receipt["status"], freeze(candidate), freeze(edits),
            objective, freeze(verification), directory, version,
            freeze(receipt["input_versions"]), receipt["candidate_digest"])
    except PipelineError as exc:
        raise PipelineError("blocked_input", exc.code, str(exc)) from exc
    except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise PipelineError("blocked_input", "evolution_disk_input", str(exc)) from exc
