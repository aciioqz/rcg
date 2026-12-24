"""E1: independently audit candidates and measure quality on a fixed TRAIN protocol.

Distances are descriptive empirical statistics, with no hypothesis tests or test-data
access. All metric scores use fixed [0, 1] scales; candidate sets never set the scale.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from fractions import Fraction
from itertools import combinations
import math
from pathlib import Path
import re
import sqlite3
from statistics import fmean
from types import MappingProxyType

from ..constraints import extract_schema_constraints
from ..core import PipelineError, digest, require
from ..data import ORIGIN, ROW_ID
from ..exact_values import NUMERIC_SCALE, NUMERIC_UNIT, runtime_value
from ..single_scm import key_columns
from ..validation import verify_database


def freeze(value):
    """Copy nested collections into immutable snapshots."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze(item) for item in value)
    return value


def plain(value):
    """Convert stage records and snapshots into their ordinary Python representation."""
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((plain(item) for item in value), key=repr)
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return {item.name: plain(getattr(value, item.name)) for item in fields(value)}
    return value


@dataclass(frozen=True)
class EvaluationProtocol:
    weights: tuple = (("shapes", 1.0), ("trends", 1.0), ("relations", 1.0))
    utility_id: object = None
    improvement_tolerance: float = 1e-9
    bins: int = 4


@dataclass(frozen=True)
class EvolutionRequest:
    optimization_results: tuple
    previous_best: object = None
    protocol: EvaluationProtocol = field(default_factory=EvaluationProtocol)
    validation_db: object = None
    utility_evaluator: object = None
    round_id: str = "1"


@dataclass(frozen=True)
class DatasetCandidate:
    """A directly loaded dataset, whose feasibility is established by E1."""
    context: object
    db: object
    source_version: str
    input_path: Path
    diagnostics: tuple = ()


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate_id: str
    candidate_digest: str
    db: object
    status: str
    metrics: object
    diagnostics: tuple
    edit_log: tuple
    objective_value: object
    input_identity: object
    context: object
    feasible: bool
    source_version: str


@dataclass(frozen=True)
class EvaluationReport:
    protocol: EvaluationProtocol
    protocol_digest: str
    input_identity: object
    candidates: tuple
    baseline: object
    previous_best: object
    diagnostics: tuple
    round_id: str
    context: object


def _require(condition, code, message):
    require(condition, code, message, "blocked_input")


def _validate_protocol(protocol):
    _require(isinstance(protocol, EvaluationProtocol), "evolution_protocol", "Expected EvaluationProtocol")
    _require(isinstance(protocol.weights, tuple) and protocol.weights,
             "evolution_protocol", "Metric weights must be a nonempty tuple of (name, weight)")
    names = []
    for pair in protocol.weights:
        _require(isinstance(pair, tuple) and len(pair) == 2,
                 "evolution_protocol", "Metric weights require (name, weight) tuples")
        name, weight = pair
        _require(name in {"shapes", "trends", "relations", "utility"} and name not in names,
                 "evolution_protocol", "Unknown or repeated quality metric")
        _require(type(weight) in {int, float} and math.isfinite(weight) and weight > 0,
                 "evolution_protocol", "Metric weights must be finite and positive")
        names.append(name)
    _require({"shapes", "trends", "relations"} <= set(names),
             "evolution_protocol", "Statistical shapes, trends and relations are required")
    _require(math.isfinite(sum(weight for _, weight in protocol.weights)),
             "evolution_protocol", "Total metric weight must be finite")
    _require(("utility" in names) == (isinstance(protocol.utility_id, str) and bool(protocol.utility_id.strip())),
             "evolution_protocol", "Utility requires both an explicit utility_id and a utility weight")
    _require(protocol.utility_id is None or isinstance(protocol.utility_id, str) and protocol.utility_id.strip(),
             "evolution_protocol", "utility_id must be a nonempty string or None")
    _require(type(protocol.bins) is int and protocol.bins >= 2,
             "evolution_protocol", "bins must be an integer of at least two")
    tolerance = protocol.improvement_tolerance
    _require(type(tolerance) in {int, float} and math.isfinite(tolerance) and tolerance >= 0,
             "evolution_protocol", "Improvement tolerance must be finite and nonnegative")


def _input_identity(context):
    """Validate actual inputs first, then omit only modification-cost parameters."""
    for name in ("metadata", "config", "accepted_constraints", "column_thresholds", "D0", "start_db", "provenance"):
        _require(digest(plain(getattr(context, name))) == context.versions[name],
                 "evolution_input_identity", f"Optimization input changed: {name}")
    config = plain(context.config)
    for name in ("alpha", "beta", "base_weights", "field_scales"):
        config["repair"].pop(name, None)
    cells = sorted(([table, list(primary), column] for table, primary, column in context.mutable_cells), key=repr)
    return freeze({"dataset": context.dataset,
        "metadata": context.versions["metadata"], "TRAIN": context.versions["start_db"],
        "D0": context.versions["D0"], "accepted_constraints": context.versions["accepted_constraints"],
        "provenance": context.versions["provenance"], "column_thresholds": context.versions["column_thresholds"],
        "configuration_without_cost": digest(config), "mutable_cells": digest(cells),
        "numeric_scale": context.versions["numeric_scale"], "datetime_unit": context.versions["datetime_unit"]})


def _check_schema(db, context, label):
    _require(isinstance(db, Mapping) and set(db) == set(context.metadata["tables"]),
             "evolution_schema", f"{label} must contain exactly the metadata tables")
    for table, spec in context.metadata["tables"].items():
        _require(isinstance(db[table], (tuple, list)), "evolution_schema", f"Invalid rows: {label}/{table}")
        for row in db[table]:
            _require(isinstance(row, Mapping) and set(row) == set(spec["columns"]) | {ROW_ID, ORIGIN},
                     "evolution_schema", f"Columns differ: {label}/{table}")
            _require(isinstance(row[ROW_ID], str) and row[ROW_ID] and isinstance(row[ORIGIN], str),
                     "evolution_schema", f"Missing internal identity: {label}/{table}")
            for column, meta in spec["columns"].items():
                value, dtype = row[column], meta["sdtype"]
                valid = value is None or {"integer": type(value) is int,
                    "numerical": type(value) in {int, float} and math.isfinite(value),
                    "boolean": type(value) in {int, bool} and value in (0, 1),
                    "datetime": isinstance(value, str), "categorical": isinstance(value, str)}[dtype]
                _require(valid, "evolution_schema", f"Invalid {dtype} value: {label}/{table}.{column}")
                runtime_value(value, dtype)


def _audit(db, context):
    """verify_database supplies reports; inspect every accepted rule, not its hard subset."""
    rules = extract_schema_constraints(context.metadata) + plain(context.accepted_constraints)
    audit = verify_database(plain(db), context.metadata, rules, context.config["validation"])
    reports = audit["reports"]
    feasible = len(reports) == len(rules) and all(
        report["status"] in {"ok", "not_applicable"} and not report["violated_row_ids"]
        and not report.get("violated_group_ids") and report.get("violated_instances", 0) == 0
        for report in reports.values())
    audit.update(feasible=feasible, status="ok" if feasible else "accepted_audit_failed")
    return audit


def _ks(left, right):
    """Empirical CDF supremum, without p-values or a hypothesis-test dependency."""
    left, right = sorted(left), sorted(right)
    i = j = 0
    distance = 0.0
    for value in sorted(set(left + right)):
        while i < len(left) and left[i] <= value:
            i += 1
        while j < len(right) and right[j] <= value:
            j += 1
        distance = max(distance, abs(i / len(left) - j / len(right)))
    return distance


def _tv(left, right):
    counts_left, counts_right = Counter(left), Counter(right)
    return sum(abs(counts_left[value] / len(left) - counts_right[value] / len(right))
               for value in counts_left.keys() | counts_right.keys()) / 2


def _summary(values):
    return {"rows": len(values), "nonnull": sum(value is not None for value in values),
            "null_rate": sum(value is None for value in values) / len(values) if values else None}


def _distribution(left, right, numeric):
    if not left or not right:
        return None, {"reason": "empty_reference_or_candidate"}
    info = {"reference": _summary(left), "candidate": _summary(right)}
    if not numeric:
        return _tv(left, right), info
    clean_left = [value for value in left if value is not None]
    clean_right = [value for value in right if value is not None]
    null_distance = abs(info["reference"]["null_rate"] - info["candidate"]["null_rate"])
    non_null_distance = _ks(clean_left, clean_right) if clean_left and clean_right else None
    info.update(non_null_distance=non_null_distance, null_distance=null_distance)
    # Two all-NULL distributions agree; no nonexistent non-NULL KS is recorded.
    distance = max(null_distance, non_null_distance or 0.0)
    if bool(clean_left) != bool(clean_right):
        distance = 1.0
    return distance, info


def _quantiles(values, bins):
    values = sorted(value for value in values if value is not None)
    return tuple(sorted({values[math.ceil(len(values) * index / bins) - 1]
                         for index in range(1, bins)})) if values else ()


def _number(value, dtype):
    # Pearson uses original numeric units; datetime alone uses its canonical ordering.
    return runtime_value(value, dtype) if dtype == "datetime" else value


def _pearson(pairs):
    if len(pairs) < 2:
        return None
    left, right = zip(*pairs)
    mean_left, mean_right = fmean(left), fmean(right)
    delta_left = [value - mean_left for value in left]
    delta_right = [value - mean_right for value in right]
    scale = math.sqrt(sum(value * value for value in delta_left) * sum(value * value for value in delta_right))
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(delta_left, delta_right)) / scale)) if scale else None


def _pair_distance(left, right, dtypes, bins):
    if not left or not right:
        return None, {"kind": "pair", "reason": "empty_reference_or_candidate"}
    numeric = all(dtype in {"integer", "numerical"} for dtype in dtypes)
    details = {"reference": {"rows": len(left)}, "candidate": {"rows": len(right)}}
    if numeric:
        corr_left = _pearson([pair for pair in left if None not in pair])
        corr_right = _pearson([pair for pair in right if None not in pair])
        if corr_left is not None and corr_right is not None:
            masks_left = [(a is None, b is None) for a, b in left]
            masks_right = [(a is None, b is None) for a, b in right]
            details.update(kind="pearson", reference_correlation=corr_left,
                           candidate_correlation=corr_right, null_pattern_distance=_tv(masks_left, masks_right))
            return max(abs(corr_left - corr_right) / 2, details["null_pattern_distance"]), details
        details["reason"] = "undefined_pearson"
    cuts = [_quantiles([pair[index] for pair in left], bins)
            if dtype in {"integer", "numerical", "datetime"} else None
            for index, dtype in enumerate(dtypes)]

    def encode(pairs):
        return [tuple(("null",) if value is None else ("bin", bisect_right(cuts[index], value))
                      if cuts[index] is not None else ("value", value)
                      for index, value in enumerate(pair)) for pair in pairs]

    details.update(kind="binned_joint_tv", bins=bins, reference_cuts=cuts)
    return _tv(encode(left), encode(right)), details


def _metric(entries):
    if not entries:
        return {"status": "not_applicable", "score": None, "details": []}
    missing = any(entry["distance"] is None for entry in entries)
    return {"status": "missing" if missing else "ok",
            "score": None if missing else max(0.0, min(1.0, 1 - fmean(entry["distance"] for entry in entries))),
            "details": entries}


def _statistics(db, context, protocol):
    reference, metadata = context.start_db, context.metadata
    shapes, trends, relations = [], [], []
    columns = {table: [column for column in spec["columns"] if column not in key_columns(metadata, table)]
               for table, spec in metadata["tables"].items()}
    for table, business in columns.items():
        for column in business:
            dtype = metadata["tables"][table]["columns"][column]["sdtype"]
            left = [_number(row[column], dtype) for row in reference[table]]
            right = [_number(row[column], dtype) for row in db[table]]
            numeric = dtype in {"integer", "numerical", "datetime"}
            distance, details = _distribution(left, right, numeric)
            shapes.append({"columns": [f"{table}.{column}"], "scope": table,
                           "kind": "ks" if numeric else "tv", "distance": distance, **details})
        for first, second in combinations(business, 2):
            dtypes = tuple(metadata["tables"][table]["columns"][column]["sdtype"] for column in (first, second))
            left = [tuple(_number(row[column], dtype) for column, dtype in zip((first, second), dtypes))
                    for row in reference[table]]
            right = [tuple(_number(row[column], dtype) for column, dtype in zip((first, second), dtypes)) for row in db[table]]
            distance, details = _pair_distance(left, right, dtypes, protocol.bins)
            trends.append({"columns": [f"{table}.{first}", f"{table}.{second}"], "scope": table,
                           "distance": distance, **details})
    for child, spec in metadata["tables"].items():
        for index, fk in enumerate(spec["foreign_keys"]):
            parent = fk["references"]["table"]
            parent_columns, child_columns = fk["references"]["columns"], fk["columns"]
            edge = f"FK:{child}:{index}"

            def joined(database):
                parents = {tuple(row[column] for column in parent_columns): row for row in database[parent]}
                return [(parents[key], row) for row in database[child]
                        for key in [tuple(row[column] for column in child_columns)]
                        if None not in key and key in parents]

            left_join, right_join = joined(reference), joined(db)
            for pcolumn in columns[parent]:
                for ccolumn in columns[child]:
                    dtypes = (metadata["tables"][parent]["columns"][pcolumn]["sdtype"],
                              metadata["tables"][child]["columns"][ccolumn]["sdtype"])
                    left = [(_number(p[pcolumn], dtypes[0]), _number(c[ccolumn], dtypes[1])) for p, c in left_join]
                    right = [(_number(p[pcolumn], dtypes[0]), _number(c[ccolumn], dtypes[1])) for p, c in right_join]
                    distance, details = _pair_distance(left, right, dtypes, protocol.bins)
                    relations.append({"columns": [f"{parent}.{pcolumn}", f"{child}.{ccolumn}"],
                                      "scope": edge, "distance": distance, **details})
            for column in columns[child]:
                dtype = spec["columns"][column]["sdtype"]
                if dtype not in {"integer", "numerical"}:
                    continue

                def sums(database):
                    groups = defaultdict(list)
                    for row in database[child]:
                        key = tuple(row[name] for name in child_columns)
                        if None not in key:
                            groups[key].append(runtime_value(row[column], dtype))
                    return [None if any(value is None for value in values) else sum(values)
                            for row in database[parent]
                            for values in [groups[tuple(row[name] for name in parent_columns)]]]

                distance, details = _distribution(sums(reference), sums(db), True)
                relations.append({"columns": [f"{child}.{column}"], "scope": edge,
                                  "kind": "group_sum_ks", "distance": distance,
                                  "numeric_scale": NUMERIC_SCALE, "sum_unit": NUMERIC_UNIT, **details})
    return {"shapes": _metric(shapes), "trends": _metric(trends), "relations": _metric(relations)}


def _validation(request, context):
    if request.validation_db is None:
        return None
    database = freeze(request.validation_db)
    _check_schema(database, context, "validation")
    structural = verify_database(plain(database), context.metadata, extract_schema_constraints(context.metadata),
                                 context.config["validation"])
    _require(structural["feasible"], "evolution_validation", "Validation PK/FK audit failed")
    for table in context.config["target_tables"]:
        columns = context.metadata["tables"][table]["primary_key"]
        keys = {tuple(row[column] for column in columns) for row in context.start_db[table]}
        valid_keys = {tuple(row[column] for column in columns) for row in database[table]}
        _require(valid_keys and not keys & valid_keys, "evolution_validation",
                 f"Validation target entities must be nonempty and disjoint from TRAIN: {table}")
    return database


def _evaluate(db, context, identity, protocol, validation, evaluator, candidate_id,
              edit_log=(), objective_value=None, feasible=True, diagnostics=(), source_version="D0"):
    metrics = _statistics(db, context, protocol)
    diagnostics = list(diagnostics)
    if protocol.utility_id is not None:
        utility = {"status": "missing", "score": None, "details": []}
        if validation is None or evaluator is None:
            diagnostics.append({"code": "utility_missing", "message": "Utility requires independent validation and a callable evaluator"})
        else:
            try:
                score = evaluator(db, validation)
                _require(type(score) in {int, float} and math.isfinite(score) and 0 <= score <= 1,
                         "evolution_utility", "Utility evaluator must return a finite score in [0,1]")
                utility.update(status="ok", score=float(score), details=[{"kind": "utility", "utility_id": protocol.utility_id}])
            except Exception as exc:
                diagnostics.append({"code": "utility_evaluation_failed", "message": str(exc)})
        metrics["utility"] = utility
    enabled = [metrics[name] for name, _ in protocol.weights]
    missing = any(metric["status"] == "missing" for metric in enabled)
    if not any(metric["status"] == "ok" for metric in enabled):
        missing = True
        diagnostics.append({"code": "no_applicable_metrics", "message": "No enabled quality metric can be evaluated"})
    return CandidateEvaluation(candidate_id, digest(plain(db)), freeze(db),
        "missing_metrics" if missing else "evaluated", freeze(metrics), freeze(diagnostics),
        freeze(edit_log), objective_value, identity, context, feasible, source_version)


def _rejected(candidate_id, context, identity, code, message, candidate_digest="", source_version="D0"):
    return CandidateEvaluation(candidate_id, candidate_digest, None, "rejected", freeze({}),
        freeze([{"code": code, "message": message}]), (), None, identity, context, False, source_version)


def _source_version(result):
    """Use the Optimization version, or its fixed synthesis/D0 no-edit source."""
    if isinstance(result, DatasetCandidate):
        _require(valid_source_version(result.source_version), "evolution_source_version", "Invalid dataset source version")
        return result.source_version
    version = result.output_version
    _require(version is None or isinstance(version, str) and re.fullmatch(r"v[0-9]+", version),
             "evolution_source_version", "Optimization output_version must be vN or None for D0")
    return "D0" if version is None else version


def valid_source_version(version):
    if not isinstance(version, str):
        return False
    if version == "D0" or re.fullmatch(r"v[0-9]+", version):
        return True
    parts = version.split("/")
    return parts[0] == "data" and all(
        part not in {"", ".", ".."} and re.fullmatch(r"[\w.-]+", part) for part in parts)


def _candidate(result, candidate_id, expected, request, validation):
    context = result.context
    source_version = _source_version(result)
    identity = _input_identity(context)
    _require(plain(identity) == plain(expected), "evolution_input_identity", "Candidate belongs to different Optimization inputs")
    if isinstance(result, DatasetCandidate):
        db = freeze(result.db)
        _check_schema(db, context, candidate_id)
        audit = _audit(db, context)
        return _evaluate(db, context, identity, request.protocol, validation, request.utility_evaluator, candidate_id,
                         feasible=audit["feasible"],
                         diagnostics=(*result.diagnostics, {"code": "independent_audit", "audit": audit}),
                         source_version=source_version)
    _require(result.status in {"verified_optimal", "verified_feasible"} and result.repaired_db is not None,
             "evolution_admission", "Candidate has no verified repaired database")
    _require(plain(result.input_versions) == plain(context.versions),
             "evolution_input_identity", "Candidate input versions differ from its Optimization context")
    receipt = result.verification_report
    _require(receipt["audit_complete"] is True and receipt["feasible"] is True
             and receipt["status"] == result.status
             and plain(receipt["input_versions"]) == plain(result.input_versions)
             and receipt["candidate_digest"] == result.candidate_digest,
             "evolution_admission", "Candidate lacks a complete matching O9 receipt")
    db = freeze(result.repaired_db)
    _require(digest(plain(db)) == result.candidate_digest, "evolution_candidate_digest", "Candidate snapshot digest differs")
    _check_schema(db, context, candidate_id)
    audit = _audit(db, context)
    _require(audit["feasible"], "evolution_candidate_audit", "Candidate fails PK/FK or accepted business rules")
    return _evaluate(db, context, identity, request.protocol, validation, request.utility_evaluator, candidate_id,
                     result.edit_log, result.objective_value, diagnostics=[{"code": "independent_audit", "audit": audit}],
                     source_version=source_version)


def evaluate_candidates(request) -> EvaluationReport:
    """Return E1 evaluations; rejected candidates never become usable datasets."""
    try:
        _require(isinstance(request, EvolutionRequest), "evolution_request", "Expected EvolutionRequest")
        _validate_protocol(request.protocol)
        _require(isinstance(request.optimization_results, tuple), "evolution_request", "optimization_results must be a tuple")
        _require(isinstance(request.round_id, str) and bool(request.round_id.strip()),
                 "evolution_request", "round_id must be a nonempty string")
        _require(request.utility_evaluator is None or callable(request.utility_evaluator),
                 "evolution_request", "utility_evaluator must be callable or None")
        _require(request.protocol.utility_id is not None or request.validation_db is None and request.utility_evaluator is None,
                 "evolution_request", "Enable utility explicitly before providing its inputs")
        for result in request.optimization_results:
            _source_version(result)
        context = (request.optimization_results[0].context if request.optimization_results
                   else request.previous_best.context if request.previous_best is not None else None)
        _require(context is not None, "evolution_request", "Provide an Optimization result or a previous best with context")
        identity = _input_identity(context)
        validation = _validation(request, context)
        protocol_digest = digest({"version": "evolution-quality-v1", "protocol": plain(request.protocol),
                                  "validation_digest": digest(plain(validation)) if validation is not None else None})
        baseline_db = freeze(context.D0)
        _check_schema(baseline_db, context, "D0")
        baseline_audit = _audit(baseline_db, context)
        baseline = _evaluate(baseline_db, context, identity, request.protocol, validation,
            request.utility_evaluator, "D0", feasible=baseline_audit["feasible"],
            diagnostics=[{"code": "baseline_audit", "audit": baseline_audit}])
        candidates, diagnostics = [], []
        for index, result in enumerate(request.optimization_results):
            candidate_id = f"{request.round_id}:{index + 1}"
            try:
                candidates.append(_candidate(result, candidate_id, identity, request, validation))
            except (PipelineError, KeyError, TypeError, ValueError, AttributeError, OverflowError, sqlite3.Error) as exc:
                code = exc.code if isinstance(exc, PipelineError) else "evolution_candidate_input"
                version = result.source_version if isinstance(result, DatasetCandidate) else getattr(result, "output_version", None)
                candidates.append(_rejected(candidate_id, getattr(result, "context", None), identity,
                                            code, str(exc), getattr(result, "candidate_digest", ""),
                                            "D0" if version is None else version))
        previous = None
        if request.previous_best is not None:
            old = request.previous_best
            try:
                _require(old.protocol_digest == protocol_digest and plain(old.input_identity) == plain(identity),
                         "evolution_history_identity", "Previous best uses a different protocol or input identity")
                _require(plain(_input_identity(old.context)) == plain(identity),
                         "evolution_history_identity", "Previous best context changed")
                db = freeze(old.db)
                _require(digest(plain(db)) == old.candidate_digest, "evolution_history_digest", "Previous best snapshot changed")
                _check_schema(db, old.context, "previous_best")
                audit = _audit(db, old.context)
                _require(audit["feasible"], "evolution_history_audit", "Previous best fails the current accepted audit")
                previous = _evaluate(db, old.context, identity, request.protocol, validation,
                    request.utility_evaluator, old.candidate_id, old.edit_log, old.objective_value,
                    diagnostics=[{"code": "history_re_evaluated", "audit": audit}], source_version=old.source_version)
            except (PipelineError, KeyError, TypeError, ValueError, AttributeError, OverflowError, sqlite3.Error) as exc:
                code = exc.code if isinstance(exc, PipelineError) else "evolution_history_input"
                diagnostics.append({"code": code, "message": str(exc)})
        return EvaluationReport(request.protocol, protocol_digest, identity, tuple(candidates), baseline,
                                previous, freeze(diagnostics), request.round_id, context)
    except PipelineError as exc:
        raise PipelineError("blocked_input", exc.code, str(exc)) from exc
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError, sqlite3.Error) as exc:
        raise PipelineError("blocked_input", "evolution_input", str(exc)) from exc
