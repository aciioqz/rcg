from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


class PipelineError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code

    def as_dict(self):
        return {"status": self.status, "code": self.code, "message": str(self)}


def require(condition, code, message, status="spec_missing"):
    if not condition:
        raise PipelineError(status, code, message)


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    from .run_logging import log_artifact
    log_artifact(path)


_DIGEST_ENCODER = json.JSONEncoder(sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(value):
    hasher = hashlib.sha256()
    for chunk in _DIGEST_ENCODER.iterencode(value):
        hasher.update(chunk.encode("utf-8"))
    return hasher.hexdigest()


def finite_number(value, name):
    require(not isinstance(value, bool), "invalid_number", name)
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise PipelineError("spec_missing", "invalid_number", name) from exc
    require(math.isfinite(value), "invalid_number", name)
    return value


def confidence_number(value):
    if value is None:
        return None
    value = finite_number(value, "confidence must be finite and in [0,1]")
    require(0 <= value <= 1, "invalid_confidence", "confidence outside [0,1]")
    return value


def columns(value):
    value = [value] if isinstance(value, str) else value
    require(isinstance(value, list) and value and all(isinstance(c, str) for c in value),
            "columns", "Keys must be a column name or a nonempty list")
    require(len(set(value)) == len(value), "columns", "Duplicate key columns")
    return value
