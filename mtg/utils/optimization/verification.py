"""O9: audit every accepted instance and publish the existing O8 version."""
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from ..constraints import extract_schema_constraints
from ..core import PipelineError, digest, require
from ..data import ORIGIN, ROW_ID, read_csv_table
from ..exact_values import runtime_value
from ..repair_config import normalize_domain_spec
from ..single_scm import key_columns
from ..validation import Validator
from .detection import RuntimeColumnCache, audit_rule_instances
from .factors import check_problem, origins, sum_factors, validate_artifact
from .initialization import _freeze
from .messages import validate_message_evidence
from .objective import _column_cost, _distance
from .selection import boundary_payload, compact_optimality_scope, evaluate_assignment
from .solving import partition_problem
from .stages import (COMPACT_STAGE_CELL_LIMIT, atomic_json, cell_record, cell_records, cells_sorted,
                     current_value, instance_record, plain, plain_digest, plain_equal,
                     should_write_stage_artifacts, should_write_verification_artifacts, value_records)
from .traceback import _edits, _repair_payload


@dataclass(frozen=True)
class OptimizationResult:
    context: object
    repair: object
    status: str
    repaired_db: object
    edit_log: tuple
    objective_value: Fraction
    optimality_scope: object
    verification_report: object
    scope_report: object
    diagnostics: tuple
    output_path: object
    output_version: object
    source_paths: object
    input_versions: object
    candidate_digest: str


def _evidence_values(context, records, cells):
    values = {(record["table"], tuple(record["id"]), record["column"]): record["value"] for record in records}
    require(len(values) == len(records) and set(values) == set(cells) and
            plain(records) == plain(value_records(context, values)),
            "optimization_verification_identity", "Invalid solver current-value coverage/order", "blocked_input")
    return values


def _solver_evidence(context, solution, complete, cost):
    """Recheck each independent proof and its exact pre-O7 change baseline."""
    messages, evidence = solution.message_plan, solution.optimality_scope["solver"]
    objective = messages.objective_plan
    problems = partition_problem(context, messages)
    records = evidence["components"]
    require(len(records) == len(problems) and
            [record["component_id"] for record in records] == [problem.component_id for problem in problems],
            "optimization_verification_identity", "Missing, repeated or reordered component evidence", "blocked_input")
    before, total_cost, total_changes, proven = plain(context.candidate_db), Fraction(0), 0, []
    for problem, record in zip(problems, records):
        context.budget.check()
        require(plain(record["cell_order"]) == cell_records(context, problem.cells) and
                record["status"] in {"sat", "unknown"} and type(record["optimality_proven"]) is bool and
                (record["status"] == "sat" or not record["optimality_proven"]),
                "optimization_verification_identity", "Invalid component objective order/status", "blocked_input")
        current = _evidence_values(context, record["current_values"], problem.cells)
        raw = _evidence_values(context, record["current_raw_values"], problem.cells)
        for cell in problem.cells:
            dtype, value, initial = objective.domains[cell].dtype, current[cell], raw[cell]
            valid_raw = initial is None or {
                "integer": type(initial) is int,
                "numerical": type(initial) in {int, float},
                "boolean": type(initial) in {int, bool} and initial in (0, 1),
                "datetime": isinstance(initial, str),
                "categorical": isinstance(initial, str),
            }[dtype]
            valid_runtime = value is None or (isinstance(value, str) if dtype == "categorical" else
                type(value) in ({int, bool} if dtype == "boolean" else {int}))
            require(valid_raw and valid_runtime and runtime_value(initial, dtype) == value,
                    "optimization_verification_identity", "Invalid solver current-value type/encoding", "blocked_input")
            table, primary, column = cell
            before[table][context.pk_index[table][primary]][column] = initial
        local_cost = sum_factors(problem.active_factors, solution.boundary_assignment, context.budget.check)
        local_originals = [problem.original_factors[factor_id] for factor in problem.active_factors
                           for factor_id in sorted(origins(factor))]
        require(local_cost is not None and
                sum_factors(local_originals, complete, context.budget.check) == local_cost,
                "optimization_verification_identity", "Component original/residual objective differs", "blocked_input")
        changes = sum(complete[cell] != current[cell] for cell in problem.cells)
        scores = [local_cost, changes, *(objective.domains[cell].runtime_values.index(complete[cell])
                                       for cell in problem.cells)]
        bounds = record["objective_bounds"]
        require(record["status"] != "sat" or len(bounds) in {2, len(scores)},
                "optimization_verification_identity", "Incomplete component objective bounds", "blocked_input")
        if record["optimality_proven"]:
            require(all(Fraction(bound["lower"]) == Fraction(bound["upper"]) == score
                        for bound, score in zip(bounds, scores[:len(bounds)])),
                    "optimization_verification_identity", "Component bounds do not prove recovered objectives", "blocked_input")
        total_cost += local_cost
        total_changes += changes
        proven.append(record["optimality_proven"])
    all_proven = all(proven)
    require(digest(before) == messages.input_versions["current"] and
            total_cost + objective.fixed_objective["cost"] == cost and
            type(solution.changed_cells) is int and total_changes == solution.changed_cells and
            evidence["status"] == ("sat" if all(record["status"] == "sat" for record in records) else "unknown") and
            type(evidence["optimality_proven"]) is bool and evidence["optimality_proven"] == all_proven and
            solution.optimality_proven == (messages.exact and all_proven),
            "optimization_verification_identity", "Component proof aggregate or pre-O7 baseline differs", "blocked_input")


def _identity(context, plan):
    """Check the same-call chain; O5's current digest predates O8's edits."""
    for name in ("metadata", "config", "accepted_constraints", "column_thresholds", "D0", "start_db", "provenance"):
        context.budget.check()
        require(plain_digest(getattr(context, name)) == context.versions[name],
                "optimization_verification_identity", f"Changed input: {name}", "blocked_input")
    require({k: v for k, v in plan.input_versions.items() if k != "current"} == dict(context.versions),
            "optimization_verification_identity", "O8 input versions differ", "blocked_input")
    validate_artifact(plan.stage_artifact, plan.output_digest, "O8")
    require(plain_equal(_repair_payload(context, plan), plan.stage_artifact["payload"]) and
            dict(plan.stage_artifact["input_versions"]) == dict(plan.input_versions) and
            plan.stage_artifact["upstream_digest"] == plan.upstream_digest and
            digest(context.candidate_db) == plan.candidate_digest == plain_digest(plan.candidate_db),
            "optimization_verification_identity", "O8 artifact or candidate digest differs", "blocked_input")
    require(plain(plan.detection.initial_report["input_versions"]) == dict(context.versions),
            "optimization_verification_identity", "O3 input versions differ", "blocked_input")
    solution = plan.boundary_solution
    if solution is None:
        require(not plan.detection.violated_instance_ids and not plan.assignments and not plan.edits and
                not plan.optimality_proven and plan.candidate_digest == context.versions["D0"] and
                plan.upstream_digest == digest(plain(plan.detection.initial_report)),
                "optimization_verification_identity", "Invalid unchanged repair plan", "blocked_input")
        return None
    messages, objective = solution.message_plan, solution.message_plan.objective_plan
    check_problem(context, objective)
    validate_message_evidence(context, messages)
    validate_artifact(solution.stage_artifact, solution.output_digest, "O7")
    require(objective.components.detection is plan.detection and solution.feasible and
            plan.upstream_digest == solution.output_digest and solution.upstream_digest == messages.output_digest and
            dict(plan.input_versions) == dict(solution.input_versions) == dict(messages.input_versions) and
            plain_equal(boundary_payload(context, solution), solution.stage_artifact["payload"]) and
            plan.optimality_proven == solution.optimality_proven and
            plain_equal(plan.optimality_scope, solution.optimality_scope),
            "optimization_verification_identity", "O4–O8 chain differs", "blocked_input")
    complete, _, selected, cost, _, components, breakdown = evaluate_assignment(
        context, messages, solution.boundary_assignment)
    require(selected == dict(solution.selected_strategies) and cost == solution.objective_value == plan.objective_value and
            plain_equal(components, solution.component_solutions) and plain_equal(breakdown, solution.objective_breakdown) and
            complete == {c: v["runtime_value"] for c, v in plan.assignments.items()},
            "optimization_verification_identity", "Selected factors, strategies or recovered values differ", "blocked_input")
    return objective


def _candidate(context, plan, objective):
    """Check structure, types, permissions, exact domains and D0 log replay."""
    require(set(context.candidate_db) == set(context.D0), "optimization_verification_structure",
            "Candidate table set changed", "verification_failed")
    for table, spec in context.metadata["tables"].items():
        rows, baseline = context.candidate_db[table], context.D0[table]
        require(len(rows) == len(baseline), "optimization_verification_structure", "Candidate row count changed", "verification_failed")
        protected = key_columns(context.metadata, table) | {ROW_ID, ORIGIN}
        declarations = {c: normalize_domain_spec(m["domain"], m["sdtype"], f"{table}.{c}")
                        for c, m in spec["columns"].items() if "domain" in m}
        for row, old in zip(rows, baseline):
            context.budget.check()
            require(set(row) == set(old) and all(row[c] == old[c] for c in protected),
                    "optimization_verification_structure", f"Keys, columns or provenance changed: {table}", "verification_failed")
            for column, meta in spec["columns"].items():
                value, dtype = row[column], meta["sdtype"]
                valid = (value is None or {"integer": type(value) is int, "numerical": type(value) in {int, float},
                    "boolean": type(value) in {int, bool} and value in (0, 1),
                    "datetime": isinstance(value, str), "categorical": isinstance(value, str)}[dtype])
                require(valid, "optimization_verification_type", f"Invalid {dtype} value: {table}.{column}", "verification_failed")
                runtime = runtime_value(value, dtype)
                if column in declarations:
                    domain = declarations[column]
                    allowed = runtime in domain["values"] if "values" in domain else (
                        runtime is not None and domain["lower"] <= runtime <= domain["upper"] and
                        (runtime - domain["lower"]) % domain["step"] == 0)
                    require(allowed, "optimization_verification_domain", f"Outside metadata domain: {table}.{column}", "verification_failed")
    try:
        actual, edited = _edits(context, context.candidate_db)
    except PipelineError as exc:
        if exc.status == "budget_exhausted":
            raise
        raise PipelineError("verification_failed", exc.code, str(exc)) from exc
    require(actual == plain(plan.edits), "optimization_verification_edits", "Candidate differences and edits disagree", "verification_failed")
    replay, seen = plain(context.D0), set()
    repair = context.config["repair"]
    for edit in plan.edits:
        context.budget.check()
        table, primary, column = edit["table"], tuple(edit["id"]), edit["column"]
        cell = (table, primary, column)
        row = replay[table][context.pk_index[table][primary]]
        name = f"{table}.{column}"
        require(cell not in seen and cell in context.mutable_cells and row[ORIGIN].startswith("generated:") and
                name in repair["mutable_columns"] and name not in repair["immutable_columns"] and
                plain(edit["key"]) == context.metadata["tables"][table]["primary_key"] and row[column] == edit["old_value"],
                "optimization_verification_edits", "Duplicate, unauthorized or inconsistent edit", "verification_failed")
        seen.add(cell)
        row[column] = edit["new_value"]
    require(replay == context.candidate_db, "optimization_verification_replay", "Edit replay differs from candidate", "verification_failed")
    if objective is None:
        require(not edited and plan.objective_value == 0, "optimization_verification_cost", "Unchanged plan has edits/cost", "verification_failed")
        return Fraction(0)
    require(set(plan.assignments) == set(objective.domains), "optimization_verification_assignment", "Incomplete closure assignment", "verification_failed")
    for cell, assignment in plan.assignments.items():
        context.budget.check()
        domain = objective.domains[cell]
        value = current_value(context, cell)
        require(domain.contains(assignment["runtime_value"]) and runtime_value(value, domain.dtype) == assignment["runtime_value"] and
                assignment["dtype"] == domain.dtype and assignment["original_value"] == value,
                "optimization_verification_domain", "Applied value differs from O5 domain/assignment", "verification_failed")
    outside = {(e["table"], tuple(e["id"]), e["column"]) for e in objective.fixed_objective["changed_cells"]}
    require(set(edited) - set(objective.domains) == outside, "optimization_verification_scope", "Unrecorded edit outside closure", "verification_failed")
    unary_map = {f.cell: f for f in objective.unary_factors}
    cost = Fraction(0)
    for cell in context.mutable_cells:
        context.budget.check()
        dtype = context.cell_registry[cell].dtype
        value, baseline = runtime_value(current_value(context, cell), dtype), context.cell_registry[cell].runtime_value
        if cell in unary_map:
            cost += unary_map[cell].evaluate({cell: value}).cost
        else:
            weight, scale = _column_cost(objective.parameters, cell, dtype)
            cost += weight * (objective.parameters["alpha"] * int(value != baseline) +
                              objective.parameters["beta"] * _distance(value, baseline, dtype, scale))
    require(cost == plan.objective_value, "optimization_verification_cost", "D0 objective recomputation differs", "verification_failed")
    _solver_evidence(context, plan.boundary_solution,
                     {cell: assignment["runtime_value"] for cell, assignment in plan.assignments.items()}, cost)
    return cost


def _audit(context, objective, report):
    """Instantiate afresh, retaining full counts and only capped counterexamples."""
    report["structural_constraints"] = []
    report["business_constraints"] = [{"constraint_id": r["id"], "type": r["type"], "hardness": r["hardness"],
        "status": "not_evaluated", "total_instances": 0, "violated_instances": 0, "witnesses": []}
        for r in context.accepted_constraints]
    report["scope_omissions"] = []
    report["independent_audit_skipped"] = []
    report["independent_audit_complete"] = True
    cap = context.config["validation"]["max_witnesses"]
    factors = {f.instance_id: f for f in objective.constraint_factors} if objective is not None else {}
    closure = set(objective.domains) if objective is not None else set()
    audit_val_policy = {
        **context.config["validation"],
        "max_binding_product": max(int(context.config["validation"].get("max_binding_product", 1000000)), 10000000),
        "max_group_rows": max(int(context.config["validation"].get("max_group_rows", 1000000)), 10000000),
    }
    validator = Validator(context.candidate_db, context.metadata, audit_val_policy)
    try:
        for rule in extract_schema_constraints(context.metadata):
            context.budget.check()
            result = validator.validate_constraint(rule)
            report["structural_constraints"].append(result)
            require(result["status"] in {"ok", "not_applicable"} and not result["violated_row_ids"],
                    "optimization_verification_structure", f"PK/FK audit failed: {rule['id']}", "verification_failed")
        validator.conn.set_progress_handler(lambda: int(context.budget.remaining_seconds() < 0), 1000)
        runtime_cache = RuntimeColumnCache(context.candidate_db, context.metadata)
        for rule, result in zip(context.accepted_constraints, report["business_constraints"]):
            try:
                context.budget.check()
                result["status"] = "evaluating"
                total, relevant_instances = audit_rule_instances(
                    context, rule, runtime_cache, context.budget.check,
                    closure=closure, materialize_all=False)
                result["total_instances"] = total
                for instance in relevant_instances:
                    if not instance.satisfied:
                        result["violated_instances"] += 1
                        if len(result["witnesses"]) < cap:
                            result["witnesses"].append(instance_record(context, instance))
                    if instance.business_cells & closure:
                        factor = factors.get(instance.id)
                        if factor is None or factor.business_scope != instance.business_cells or factor.members != instance.members:
                            report["scope_omissions"].append({"constraint_id": rule["id"], "instance_id": instance.id,
                                "factor_id": "F_" + instance.id, "business_cells": [cell_record(context, c) for c in
                                cells_sorted(instance.business_cells)], "reason": "missing_instance_or_incomplete_scope"})
                        elif any(runtime_value(current_value(context, c), context.cell_registry[c].dtype) != v
                                 for c, v in {**dict(factor.fixed_values), **dict(factor.fixed_read_values)}.items()):
                            report["scope_omissions"].append({"constraint_id": rule["id"], "instance_id": instance.id,
                                "factor_id": factor.factor_id, "reason": "fixed_boundary_changed"})
                result["status"] = "ok"
                # Independent cross-check via SQLite/Python Validator to prevent shared-enumeration blind spots.
                independent = validator.validate_constraint(rule)
                ind_status = independent.get("status")
                if ind_status == "ok":
                    ind_total = independent.get("total_instances")
                    ind_viol = independent.get("violated_instances")
                    if ind_viol is None:
                        ind_viol = len(independent.get("violated_row_ids") or ())
                    if ind_viol > 0 and result["violated_instances"] == 0:
                        result["violated_instances"] = ind_viol
                        report["scope_omissions"].append({
                            "constraint_id": rule["id"],
                            "reason": f"independent_validator_found_{ind_viol}_violations",
                        })
                    elif ind_total is not None and ind_total != total:
                        report["scope_omissions"].append({
                            "constraint_id": rule["id"],
                            "reason": f"independent_validator_instance_count_mismatch({ind_total}!={total})",
                        })
                elif ind_status == "execution_error":
                    raise PipelineError(
                        "verification_failed", "optimization_independent_audit_error",
                        f"Independent validator execution_error on {rule['id']}: {independent.get('message')}",
                    )
                elif ind_status != "not_applicable":
                    report["independent_audit_complete"] = False
                    report["independent_audit_skipped"].append({
                        "constraint_id": rule["id"],
                        "status": ind_status,
                        "code": independent.get("code"),
                        "message": independent.get("message"),
                    })
            except (PipelineError, KeyError, TypeError, ValueError, sqlite3.Error) as exc:
                result["status"] = "execution_error"
                result["error"] = str(exc)
                context.budget.check()
                raise
        report["total_instances"] = sum(r["total_instances"] for r in report["business_constraints"])
        report["violated_instances"] = sum(r["violated_instances"] for r in report["business_constraints"])
        report["audit_complete"] = True
        require(not report["scope_omissions"], "optimization_verification_scope", "Fresh audit found closure/factor omissions", "verification_failed")
        require(report["violated_instances"] == 0, "optimization_verification_constraints",
                f"{report['violated_instances']} accepted business instances still violate constraints", "verification_failed")
    finally:
        validator.close()


def _disk(context, plan):
    """Check the saved dataset, source receipt, replay log and same-call archive."""
    if plan.output_path is None:
        require(not plan.edits and plan.output_version is None, "optimization_verification_export", "Edited plan has no version", "verification_failed")
        return {"status": "not_applicable", "reason": "no_repair_version", "data_source": str(context.paths["D0"])}
    path = Path(plan.output_path)
    load = lambda filename: json.loads((path / filename).read_text(encoding="utf-8"))
    manifest = load("dataset_manifest.json")
    expected = {"schema_version": "1", "stage": "O8", "verification_status": "pending", "dataset": context.dataset,
        "output_version": plan.output_version, "input_versions": dict(context.versions),
        "source_paths": {n: str(context.paths[n]) for n in ("train", "metadata", "config", "analysis", "constraints", "D0", "provenance")},
        "candidate_digest": plan.candidate_digest, "edit_count": len(plan.edits), "repaired_path": "repaired", "edit_log_path": "edits.jsonl"}
    write_stages = should_write_stage_artifacts(context)
    require(manifest == expected and (not write_stages or plain_equal(load("repair_plan.json"), plan.stage_artifact)),
            "optimization_verification_export", "Saved manifest/plan differs", "verification_failed")
    with (path / "edits.jsonl").open("r", encoding="utf-8") as handle:
        count = 0
        for idx, line in enumerate(handle):
            context.budget.check()
            require(idx < len(plan.edits) and plain_equal(json.loads(line), plan.edits[idx]),
                    "optimization_verification_export", "Saved edit log differs", "verification_failed")
            count = idx + 1
    require(count == len(plan.edits), "optimization_verification_export", "Saved edit log differs", "verification_failed")
    directory = path / "repaired"
    require({p.name for p in directory.iterdir()} == {f"{t}.csv" for t in context.metadata["tables"]} | {"row_provenance.json"},
            "optimization_verification_export", "Saved dataset table files differ", "verification_failed")
    provenance = {}
    for table, spec in context.metadata["tables"].items():
        context.budget.check()
        rows, columns = read_csv_table(directory / f"{table}.csv", spec["columns"], table=table,
                                       null_values=context.config["csv_null_values"])
        expected_rows = context.candidate_db[table]
        require(set(columns) == set(spec["columns"]) and len(rows) == len(expected_rows) and
                all(all(row[c] == expected_row[c] for c in spec["columns"]) for row, expected_row in zip(rows, expected_rows)),
                "optimization_verification_export", f"Saved CSV differs from candidate: {table}", "verification_failed")
        provenance[table] = [{"export_row": i, "row_id": row[ROW_ID], "origin": row[ORIGIN]} for i, row in enumerate(expected_rows)]
    require(load("repaired/row_provenance.json") == provenance, "optimization_verification_export", "Saved provenance differs", "verification_failed")
    if plan.boundary_solution is not None and write_stages:
        from dataclasses import asdict
        solution = plan.boundary_solution
        objective = solution.message_plan.objective_plan
        archives = {"table_dependency_graph.json": asdict(plan.detection.static_plan.table_graph),
            "column_dependency_graph.json": asdict(plan.detection.static_plan.column_graph),
            "initial_report.json": plan.detection.initial_report, "repair_components.json": objective.components.stage_artifact,
            "objective_plan.json": objective.stage_artifact, "message_plan.json": solution.message_plan.stage_artifact,
            "boundary_solution.json": solution.stage_artifact, "constraints.ir.json": context.accepted_constraints,
            "metadata.json": context.metadata, "config.json": context.config}
        if context.column_thresholds is not None:
            archives["column_thresholds.json"] = context.column_thresholds
        for name, data in archives.items():
            context.budget.check()
            require(plain_equal(load(f"stages/{name}"), data), "optimization_verification_export", f"Changed stage archive: {name}", "verification_failed")
    return {"status": "ok", "candidate_digest": plan.candidate_digest, "table_count": len(context.metadata["tables"])}


def _scope(context, plan, objective):
    from .metrics import compute_o6_elimination_metrics
    solution = plan.boundary_solution if objective is not None else None
    messages = solution.message_plan if solution is not None else None
    o6_metrics = compute_o6_elimination_metrics(messages) if messages else None
    compact_o7 = objective is not None and len(objective.domains) > COMPACT_STAGE_CELL_LIMIT
    o7_scope = (compact_optimality_scope(solution.optimality_scope) if compact_o7 else solution.optimality_scope) if solution else None
    return plain({"O4": objective.components.scope_report if objective else None,
        "O5": {"domain_version": objective.domain_version, "objective_version": objective.objective_version,
               "variable_count": len(objective.domains)} if objective else None,
        "O6": {"exact": messages.exact, "eliminated_cells": len(messages.elimination_order),
               "remaining_cells": len(messages.remaining_variables), "stop_reasons": messages.stop_reasons,
               "elimination_coverage": o6_metrics["o6_elimination_coverage"],
               "prefix_sum_groups_eliminated": o6_metrics["prefix_sum_groups_eliminated"],
               "prefix_sum_compression_ratio": o6_metrics["prefix_sum_compression_ratio"]} if messages else None,
        "O7": o7_scope,
        "O8": {"candidate_digest": plan.candidate_digest, "edit_count": len(plan.edits)},
        "resources": {**context.budget.counters, "elapsed_seconds": time.monotonic() - context.budget.started_at,
                      "remaining_seconds": context.budget.remaining_seconds()}})


def verify_and_commit(context, repair_plan) -> OptimizationResult:
    """Return usable data only after full verification and the final atomic receipt."""
    plan, root = repair_plan, Path(context.paths["output"])
    directory, objective, cost, repaired = root, None, plan.objective_value, None
    status, diagnostics = "verification_failed", []
    write_verification = should_write_verification_artifacts(context)
    report = {"schema_version": "1", "stage": "O9", "dataset": context.dataset, "candidate_digest": plan.candidate_digest,
              "feasible": False, "audit_complete": False, "checks": {}}
    try:
        if plan.output_path is not None:
            path = Path(plan.output_path)
            require(path.parent.resolve() == root.resolve() and path.name == plan.output_version and
                    re.fullmatch(r"v[0-9]+", path.name) and path.is_dir() and not path.is_symlink(),
                    "optimization_verification_path", "O9 requires the existing O8 numeric version", "blocked_input")
            directory = path
        if write_verification:
            # Invalidate any old success receipt before starting a new audit of this candidate.
            atomic_json(directory / "result.json", {"schema_version": "1", "stage": "O9", "dataset": context.dataset,
                        "status": "pending_verification", "candidate_digest": plan.candidate_digest})
        context.budget.check()
        objective = _identity(context, plan)
        report["checks"]["identity"] = "ok"
        cost = _candidate(context, plan, objective)
        report["checks"]["candidate_and_log_replay"] = "ok"
        _audit(context, objective, report)
        report["checks"]["full_accepted_audit"] = "ok"
        report["export"] = _disk(context, plan)
        report["checks"]["export"] = report["export"]["status"]
        context.budget.check()
        repaired = _freeze(plain(context.candidate_db))
        status = "verified_optimal" if objective is not None and plan.optimality_proven else "verified_feasible"
        report["feasible"] = True
    except PipelineError as exc:
        status = exc.status if exc.status in {"blocked_input", "budget_exhausted", "infeasible_candidate_domain", "verification_failed"} else "verification_failed"
        diagnostics.append(exc.as_dict())
    except (OSError, KeyError, TypeError, ValueError, OverflowError, sqlite3.Error) as exc:
        diagnostics.append(PipelineError("verification_failed", "optimization_verification", str(exc)).as_dict())
    scope = _scope(context, plan, objective)
    sources = {name: str(path) for name, path in context.paths.items()}
    stages = ["O1", "O2", "O3"] + (["O4", "O5", "O6", "O7"] if plan.boundary_solution is not None else []) + ["O8"]
    report.update(status=status, diagnostics=diagnostics, input_versions=dict(context.versions))
    if write_verification:
        compact_o7 = objective is not None and len(objective.domains) > COMPACT_STAGE_CELL_LIMIT
        receipt_scope = compact_optimality_scope(plan.optimality_scope) if compact_o7 else plan.optimality_scope
        receipt = {"schema_version": "1", "stage": "O9", "dataset": context.dataset, "status": status,
            "completed_stages": stages + (["O9"] if report["feasible"] else []), "input_versions": dict(context.versions),
            "upstream_digest": plan.output_digest, "candidate_digest": plan.candidate_digest, "objective_value": cost,
            "edit_count": len(plan.edits), "optimality_proven": status == "verified_optimal", "optimality_scope": receipt_scope,
            "output_path": str(plan.output_path) if plan.output_path else None, "output_version": plan.output_version,
            "data_source": str(Path(plan.output_path) / "repaired" if plan.output_path else context.paths["D0"]),
            "source_paths": sources, "verification_digest": digest(report), "scope_digest": digest(scope), "diagnostics": diagnostics}
        try:
            check = context.budget.check if report["feasible"] else None
            atomic_json(directory / "verification.json", report, check)
            atomic_json(directory / "scope_report.json", scope, check)
            # Publishing result.json last is the sole success commit, not a multi-file transaction.
            atomic_json(directory / "result.json", receipt, check)
        except (PipelineError, OSError, TypeError, ValueError) as exc:
            error = exc if isinstance(exc, PipelineError) else PipelineError("blocked_input", "optimization_verification_output", str(exc))
            status = error.status
            diagnostics.append(error.as_dict())
            report.update(status=status, feasible=False, diagnostics=diagnostics)
            receipt.update(status=status, optimality_proven=False, completed_stages=stages, diagnostics=diagnostics,
                           verification_digest=digest(report))
            # A failed receipt supersedes success even if the report could not be persisted.
            atomic_json(directory / "result.json", receipt)
            atomic_json(directory / "verification.json", report)
    return OptimizationResult(context, plan, status, repaired if status.startswith("verified_") else None,
        plan.edits, cost, plan.optimality_scope, _freeze(report), _freeze(scope), _freeze(diagnostics),
        plan.output_path, plan.output_version, _freeze(sources), _freeze(dict(context.versions)), plan.candidate_digest)
