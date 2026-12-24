"""Explicit identities and atomic outputs shared by optimization preparation stages."""
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from fractions import Fraction
from types import MappingProxyType

from ..core import digest, require
from ..run_logging import log_artifact
from .initialization import _freeze

# Large closures keep every candidate and factor, but omit per-value provenance
# and use summaries with streaming SHA-256 digests for stage JSON files.
COMPACT_STAGE_CELL_LIMIT = 5000


def should_write_stage_artifacts(context) -> bool:
    """Master switch controlling whether O4-O8 intermediate stage JSONs & vN/stages/ archives are written to disk.

    Controlled by env var MTG_WRITE_STAGE_ARTIFACTS (0/false/no/off vs 1/true/yes/on),
    falling back to repair.write_stage_artifacts in config.py / dataset config.json (default False).
    """
    env_val = os.environ.get("MTG_WRITE_STAGE_ARTIFACTS")
    if env_val is not None and env_val.strip() != "":
        return env_val.strip().lower() not in {"0", "false", "no", "off"}
    return bool(context.config.get("repair", {}).get("write_stage_artifacts", False))


def should_write_verification_artifacts(context) -> bool:
    """Master switch controlling whether O9 verification JSONs (verification.json, scope_report.json, result.json) are written to disk.

    Controlled by env var MTG_WRITE_VERIFICATION_ARTIFACTS (0/false/no/off vs 1/true/yes/on),
    falling back to repair.write_verification_artifacts in config.py / dataset config.json (default False).
    """
    env_val = os.environ.get("MTG_WRITE_VERIFICATION_ARTIFACTS")
    if env_val is not None and env_val.strip() != "":
        return env_val.strip().lower() not in {"0", "false", "no", "off"}
    return bool(context.config.get("repair", {}).get("write_verification_artifacts", False))


def stream_digest(chunks):
    """Incrementally hash an iterable of repr/JSON chunks without building a giant in-memory string."""
    hasher = hashlib.sha256()
    for chunk in chunks:
        hasher.update(chunk.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def cell_id(cell):
    return json.dumps([cell[0], list(cell[1]), cell[2]], ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def cells_sorted(cells):
    return tuple(sorted(cells, key=cell_id))


def cell_record(context, cell):
    table, primary, column = cell
    return {"table": table, "key": list(context.metadata["tables"][table]["primary_key"]),
            "id": list(primary), "column": column}


def cell_records(context, cells):
    return [cell_record(context, cell) for cell in cells_sorted(cells)]


def value_records(context, values):
    return [{**cell_record(context, cell), "value": values[cell]}
            for cell in cells_sorted(values)]


def binding_record(context, binding):
    return {"alias": binding.alias, "table": binding.table,
            "key": list(context.metadata["tables"][binding.table]["primary_key"]),
            "id": list(binding.primary_key)}


def instance_record(context, instance):
    return {"instance_id": instance.id, "constraint_id": instance.constraint_id,
            "bindings": [binding_record(context, b) for b in instance.bindings],
            "members": [binding_record(context, b) for b in instance.members],
            "fk_edge_ids": list(instance.fk_edge_ids),
            "business_cells": cell_records(context, instance.business_cells),
            "read_cells": cell_records(context, instance.read_cells),
            "actual_values": value_records(context, instance.actual_values),
            "satisfied": instance.satisfied,
            "group_evaluation": dict(instance.group_evaluation) if instance.group_evaluation is not None else None}


def _check_mapping_keys(value):
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, Mapping):
            for key, item in current.items():
                require(isinstance(key, str), "optimization_serialization",
                        "Serialize physical cell keys as explicit records", "blocked_input")
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append(item)
        elif isinstance(current, (list, tuple)):
            for item in current:
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append(item)


def _json_default(value):
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


_PLAIN_DIGEST_ENCODER = json.JSONEncoder(
    sort_keys=True, ensure_ascii=False, allow_nan=False, default=_json_default)
_ATOMIC_JSON_ENCODER = json.JSONEncoder(
    ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=_json_default)


def plain(value):
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    if isinstance(value, Mapping):
        require(all(isinstance(key, str) for key in value), "optimization_serialization",
                "Serialize physical cell keys as explicit records", "blocked_input")
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def _freeze_plain(value):
    if isinstance(value, Fraction):
        return MappingProxyType({"numerator": value.numerator, "denominator": value.denominator})
    if isinstance(value, Mapping):
        require(all(isinstance(key, str) for key in value), "optimization_serialization",
                "Serialize physical cell keys as explicit records", "blocked_input")
        return MappingProxyType({key: _freeze_plain(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_plain(item) for item in value)
    return value


def plain_digest(value):
    _check_mapping_keys(value)
    hasher = hashlib.sha256()
    for chunk in _PLAIN_DIGEST_ENCODER.iterencode(value):
        hasher.update(chunk.encode("utf-8"))
    return hasher.hexdigest()


def plain_equal(left, right):
    if isinstance(left, Fraction):
        left = {"numerator": left.numerator, "denominator": left.denominator}
    if isinstance(right, Fraction):
        right = {"numerator": right.numerator, "denominator": right.denominator}
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return len(left) == len(right) and all(
            key in right and plain_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(plain_equal(a, b) for a, b in zip(left, right))
    return left == right


def atomic_json(path, value, check=None):
    _check_mapping_keys(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=path.parent) as directory:
        from pathlib import Path
        staged = Path(directory) / path.name
        with staged.open("w", encoding="utf-8") as handle:
            for idx, chunk in enumerate(_ATOMIC_JSON_ENCODER.iterencode(value)):
                if check and (idx & 4095) == 0:
                    check()
                handle.write(chunk)
        if check:
            check()
        os.replace(staged, path)
    log_artifact(path)


def write_stage(context, stage, payload, input_versions, upstream_digest,
                *, failure=None, directory=None):
    if failure is None:
        context.budget.check()
    envelope = {"schema_version": "1", "stage": stage, "dataset": context.dataset,
        "input_versions": dict(input_versions), "upstream_digest": upstream_digest,
        "stage_status": "failed" if failure else "complete", "payload": payload,
        "diagnostics": [failure.as_dict()] if failure else []}
    envelope["output_digest"] = plain_digest(envelope)
    if should_write_stage_artifacts(context):
        filename = {"O4": "repair_components.json", "O5": "objective_plan.json",
                    "O6": "message_plan.json", "O7": "boundary_solution.json", "O8": "repair_plan.json"}[stage]
        atomic_json((directory or context.paths["output"]) / filename, envelope,
                    context.budget.check if failure is None else None)
    return _freeze_plain(envelope)


def current_value(context, cell):
    table, primary, column = cell
    return context.candidate_db[table][context.pk_index[table][primary]][column]
