"""O8：回溯一致赋值、生成编辑记录并保存修复数据版本。"""
from collections import defaultdict
import json
import copy
import os
import re
import shutil
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Optional

from ..core import PipelineError, digest, require, write_json
from ..data import ORIGIN, ROW_ID
from ..export import export_tables
from ..run_logging import log_artifact
from ..exact_values import NUMERIC_UNIT, original_value, runtime_value
from .initialization import _freeze
from .selection import compact_optimality_scope, validate_boundary_solution
from .stages import (COMPACT_STAGE_CELL_LIMIT, atomic_json, cell_id, cell_record, cells_sorted,
                     current_value, plain, should_write_stage_artifacts, stream_digest, write_stage)


def save_repaired_version(context) -> Optional[Path]:
    """Export an edited candidate to optimization/v(max+1); unchanged D0 creates nothing.

    O8 calls this after applying recovered assignments in original CSV units.
    Save replayable edits and an O8 manifest along with the complete dataset.
    O9 must still verify the saved candidate before publishing a successful result.
    """
    version = None
    try:
        context.budget.check()
        require(set(context.candidate_db) == set(context.D0), "optimization_candidate",
                "Candidate tables differ from D0", "blocked_input")
        edits = []
        for table, baseline in context.D0.items():
            rows = context.candidate_db[table]
            spec = context.metadata["tables"][table]
            require(len(rows) == len(baseline), "optimization_candidate",
                    f"Candidate row count differs from D0: {table}", "blocked_input")
            for old, row in zip(baseline, rows):
                context.budget.check()
                require(all(row[key] == old[key] for key in (ROW_ID, ORIGIN)),
                        "optimization_candidate", f"Candidate row identity changed: {table}", "blocked_input")
                primary = tuple(old[column] for column in spec["primary_key"])
                for column in spec["columns"]:
                    if row[column] != old[column]:
                        require((table, primary, column) in context.mutable_cells,
                                "optimization_permissions",
                                f"Unauthorized edit: {table}{primary}.{column}", "blocked_input")
                        edits.append({"table": table, "key": list(spec["primary_key"]),
                                      "id": list(primary), "column": column,
                                      "old_value": old[column], "new_value": row[column]})
        if not edits:
            return None
        root = Path(context.paths["output"])
        root.mkdir(parents=True, exist_ok=True)
        while True:
            context.budget.check()
            numbers = [int(path.name[1:]) for path in root.iterdir()
                       if path.is_dir() and re.fullmatch(r"v[0-9]+", path.name)]
            next_path = root / f"v{max(numbers, default=0) + 1}"
            try:
                next_path.mkdir(exist_ok=False)
            except FileExistsError:
                require(next_path.is_dir(), "optimization_version_path",
                        f"Version path is occupied by a file: {next_path}", "blocked_input")
                continue
            version = next_path
            break
        export_tables(context.candidate_db, context.metadata, version / "repaired",
                      null_values=context.config.get("csv_null_values"))
        edit_path = version / "edits.jsonl"
        with edit_path.open("w", encoding="utf-8", newline="") as handle:
            for edit in edits:
                context.budget.check()
                handle.write(json.dumps(edit, ensure_ascii=False, allow_nan=False) + "\n")
        log_artifact(edit_path)
        write_json(version / "dataset_manifest.json", {
            "schema_version": "1", "stage": "O8", "verification_status": "pending",
            "dataset": context.dataset, "output_version": version.name,
            "input_versions": dict(context.versions),
            "source_paths": {name: str(context.paths[name]) for name in
                             ("train", "metadata", "config", "analysis", "constraints", "D0", "provenance")},
            "candidate_digest": digest(context.candidate_db), "edit_count": len(edits),
            "repaired_path": "repaired", "edit_log_path": "edits.jsonl"})
        context.budget.check()
        return version
    except Exception as exc:
        if version is not None:
            shutil.rmtree(version)  # Only the new directory owned by this call.
        if isinstance(exc, PipelineError):
            raise
        if isinstance(exc, (OSError, ValueError, TypeError, KeyError)):
            raise PipelineError("blocked_input", "optimization_output", str(exc)) from exc
        raise


@dataclass(frozen=True)
class RepairPlan:
    detection: object
    boundary_solution: object
    assignments: object
    edits: tuple
    edit_details: tuple
    candidate_db: object
    candidate_digest: str
    objective_value: Fraction
    optimality_scope: object
    optimality_proven: bool
    output_path: object
    output_version: object
    input_versions: object
    upstream_digest: str
    output_digest: str
    stage_artifact: object


def _edits(context, candidate):
    require(set(candidate) == set(context.D0), "optimization_candidate", "Candidate table set changed", "blocked_input")
    edits, edited_cells = [], []
    for table, baseline in context.D0.items():
        rows = candidate[table]
        require(len(rows) == len(baseline), "optimization_candidate", "Candidate row count changed", "blocked_input")
        spec = context.metadata["tables"][table]
        for old, row in zip(baseline, rows):
            context.budget.check()
            require(set(row) == set(old) and all(row[k] == old[k] for k in (ROW_ID, ORIGIN, *spec["primary_key"])),
                    "optimization_candidate", "Candidate columns or row identity changed", "blocked_input")
            primary = tuple(old[k] for k in spec["primary_key"])
            for column in spec["columns"]:
                if row[column] != old[column]:
                    cell = (table, primary, column)
                    require(cell in context.mutable_cells, "optimization_permissions", "Unauthorized candidate edit", "blocked_input")
                    edits.append({**cell_record(context, cell), "old_value": old[column], "new_value": row[column]})
                    edited_cells.append(cell)
    return edits, edited_cells


def _repair_payload(context, plan):
    if len(plan.assignments) > COMPACT_STAGE_CELL_LIMIT:
        assignments_digest = stream_digest(
            f"{cell_id(cell)}|{values['runtime_value']!r}|{values['original_value']!r}"
            for cell, values in plan.assignments.items()
        )
        return plain({
            "compact": True,
            "assignment_count": len(plan.assignments),
            "assignments_digest": assignments_digest,
            "edit_count": len(plan.edits),
            "candidate_digest": plan.candidate_digest,
            "objective_value": plan.objective_value,
            "optimality_scope": compact_optimality_scope(plan.optimality_scope),
            "optimality_proven": plan.optimality_proven,
            "verification_status": "pending",
            "output_path": str(plan.output_path) if plan.output_path else None,
            "output_version": plan.output_version,
            "initial_report": plan.detection.initial_report,
        })
    records = [{**cell_record(context, cell), "runtime_value": values["runtime_value"],
                "original_value": values["original_value"], "dtype": values["dtype"],
                "runtime_unit": values["runtime_unit"]} for cell, values in plan.assignments.items()]
    return plain({"assignments": records, "edits": plan.edits, "edit_details": plan.edit_details,
        "candidate_digest": plan.candidate_digest, "objective_value": plan.objective_value,
        "optimality_scope": plan.optimality_scope, "optimality_proven": plan.optimality_proven,
        "verification_status": "pending", "output_path": str(plan.output_path) if plan.output_path else None,
        "output_version": plan.output_version,
        "initial_report": plan.detection.initial_report})


def _same_stage_file(source, expected_digest):
    if not expected_digest or not source.is_file():
        return False
    size = source.stat().st_size
    with source.open("rb") as handle:
        handle.seek(max(0, size - 256))
        tail = handle.read().decode("utf-8", errors="ignore")
    return f'"output_digest":"{expected_digest}"' in tail


def _archive(context, solution, directory):
    objective = solution.message_plan.objective_plan
    detection = objective.components.detection
    stage_files = {"repair_components.json": objective.components.stage_artifact,
        "objective_plan.json": objective.stage_artifact,
        "message_plan.json": solution.message_plan.stage_artifact,
        "boundary_solution.json": solution.stage_artifact}
    archives = {"table_dependency_graph.json": asdict(detection.static_plan.table_graph),
        "column_dependency_graph.json": asdict(detection.static_plan.column_graph),
        "initial_report.json": detection.initial_report,
        **stage_files,
        "constraints.ir.json": context.accepted_constraints,
        "metadata.json": context.metadata, "config.json": context.config}
    if context.column_thresholds is not None:
        archives["column_thresholds.json"] = context.column_thresholds
    output_root = Path(context.paths["output"])
    directory.mkdir(parents=True, exist_ok=True)
    for filename, value in archives.items():
        context.budget.check()
        target = directory / filename
        source = output_root / filename
        if filename in stage_files and _same_stage_file(source, value.get("output_digest")):
            try:
                os.link(source, target)
                log_artifact(target)
                continue
            except OSError:
                pass
        atomic_json(target, value, context.budget.check)


def traceback_repair(context, boundary_solution) -> RepairPlan:
    """Validate and recover the whole closure before applying and saving one candidate."""
    inputs, upstream = boundary_solution.input_versions, boundary_solution.output_digest
    before, version = copy.deepcopy(context.candidate_db), None
    try:
        complete, chosen, _, _, _, _, _ = validate_boundary_solution(context, boundary_solution)
        message_plan = boundary_solution.message_plan
        objective = message_plan.objective_plan
        detection = objective.components.detection
        recovered = dict(boundary_solution.boundary_assignment)
        by_cell = {strategy.cell: strategy for strategy in chosen.values()}
        for cell in reversed(message_plan.elimination_order):
            context.budget.check()
            require(cell not in recovered and cell in by_cell, "optimization_traceback", "Missing/repeated eliminated cell", "blocked_input")
            strategy = by_cell[cell]
            require(all(c in recovered and recovered[c] == v for c, v in strategy.boundary.items()),
                    "optimization_traceback_boundary", "Reverse elimination boundary is unavailable", "blocked_input")
            message = message_plan.messages[strategy.message_id]
            require(message.entry(recovered).strategy_id == strategy.strategy_id, "optimization_traceback", "Strategy boundary mismatch", "blocked_input")
            recovered[cell] = strategy.value
        require(recovered == complete and set(recovered) == set(objective.domains),
                "optimization_traceback", "Incomplete/conflicting recovered assignment", "blocked_input")
        assignments, candidate = {}, copy.deepcopy(before)
        for cell in cells_sorted(recovered):
            context.budget.check()
            value = recovered[cell]
            domain = objective.domains[cell]
            require(cell in context.mutable_cells and domain.contains(value), "optimization_permissions", "Invalid recovered edit", "blocked_input")
            raw = current_value(context, cell)
            if runtime_value(raw, domain.dtype) != value:
                raw = original_value(value, domain.dtype)
            require(runtime_value(raw, domain.dtype) == value, "optimization_traceback_units", "Candidate conversion is not exact", "blocked_input")
            table, primary, column = cell
            candidate[table][context.pk_index[table][primary]][column] = raw
            unit = "UTC_microseconds" if domain.dtype == "datetime" else (
                NUMERIC_UNIT if domain.dtype in {"integer", "numerical"} else domain.dtype)
            assignments[cell] = {"runtime_value": value, "original_value": raw,
                                 "dtype": domain.dtype, "runtime_unit": unit}
        edits, edited_cells = _edits(context, candidate)
        # Outside the closure is a fixed current boundary, including its business values.
        for cell in context.cell_registry:
            if cell not in recovered:
                table, primary, column = cell
                index = context.pk_index[table][primary]
                require(candidate[table][index][column] == before[table][index][column],
                        "optimization_traceback_scope", "Cell outside closure changed", "blocked_input")
        unary = {f.cell: f for f in objective.unary_factors}
        outside = {(e["table"], tuple(e["id"]), e["column"]): e["cost"] for e in objective.fixed_objective["changed_cells"]}
        strategies_by_cell = defaultdict(list)
        for s in chosen.values():
            strategies_by_cell[s.cell].append(s.strategy_id)
            for boundary_cell in s.boundary:
                strategies_by_cell[boundary_cell].append(s.strategy_id)
        details = []
        for cell in edited_cells:
            context.budget.check()
            instances = detection.instances.for_cell(cell)
            details.append({**cell_record(context, cell), "constraint_ids": sorted({i.constraint_id for i in instances}),
                "instance_ids": sorted(i.id for i in instances),
                "strategy_ids": sorted(set(strategies_by_cell[cell])),
                "cost": unary[cell].evaluate(recovered).cost if cell in unary else outside[cell],
                "factor_id": unary[cell].factor_id if cell in unary else "fixed_objective"})
        context.budget.check()
        context.candidate_db.clear()
        context.candidate_db.update(candidate)
        version = save_repaired_version(context)
        plan = RepairPlan(detection, boundary_solution, _freeze(assignments), _freeze(edits), _freeze(details),
            _freeze(candidate), digest(candidate), boundary_solution.objective_value, boundary_solution.optimality_scope,
            boundary_solution.optimality_proven, version, version.name if version else None, inputs, upstream, "", None)
        if version:
            persisted = [json.loads(line) for line in (version / "edits.jsonl").read_text(encoding="utf-8").splitlines()]
            require(persisted == plain(edits), "optimization_edit_log", "Saved edits disagree with the plan", "blocked_input")
            if should_write_stage_artifacts(context):
                _archive(context, boundary_solution, version / "stages")
        artifact = write_stage(context, "O8", _repair_payload(context, plan), inputs, upstream, directory=version)
        context.budget.check()
        return replace(plan, output_digest=artifact["output_digest"], stage_artifact=artifact)
    except Exception as exc:
        context.candidate_db.clear()
        context.candidate_db.update(before)
        if version is not None:
            shutil.rmtree(version)
        error = exc if isinstance(exc, PipelineError) else PipelineError("blocked_input", "optimization_traceback", str(exc))
        write_stage(context, "O8", {}, inputs, upstream, failure=error)
        if error is exc:
            raise
        raise error from exc


def unchanged_repair(context, detection) -> RepairPlan:
    """O3's explicit no-violation shortcut has no solver or optimality proof."""
    context.budget.check()
    for name, value in (("metadata", context.metadata), ("config", context.config),
                        ("accepted_constraints", context.accepted_constraints), ("column_thresholds", context.column_thresholds)):
        require(digest(plain(value)) == context.versions[name], "optimization_unchanged_source", "Changed no-op input", "blocked_input")
    require(not detection.violated_instance_ids and detection.initial_report["input_versions"] == dict(context.versions) and
            digest(context.candidate_db) == context.versions["D0"], "optimization_unchanged_source",
            "No-violation shortcut requires the unchanged D0 snapshot", "blocked_input")
    inputs = _freeze({**dict(context.versions), "current": digest(context.candidate_db)})
    upstream = digest(plain(detection.initial_report))
    plan = RepairPlan(detection, None, _freeze({}), (), (), _freeze(context.candidate_db), digest(context.candidate_db),
                      Fraction(0), _freeze({"reason": "already_satisfied", "solver_executed": False}), False,
                      None, None, inputs, upstream, "", None)
    artifact = write_stage(context, "O8", _repair_payload(context, plan), inputs, upstream)
    return replace(plan, output_digest=artifact["output_digest"], stage_artifact=artifact)
