"""CSV input contract, metadata normalization, stable physical row identities."""
from __future__ import annotations

import copy
import csv
from decimal import Decimal, InvalidOperation
import math
from datetime import datetime, timezone
from pathlib import Path

from .core import PipelineError, columns, require

ROW_ID = "__rg_row_id"
ORIGIN = "__rg_origin"
RESERVED = {ROW_ID, ORIGIN}


def table_csv_paths(directory, tables, *, strict=True):
    """Resolve plain or ClavaDDPM filenames, rejecting missing or ambiguous tables."""
    directory = Path(directory)
    paths = {}
    for table in tables:
        candidates = [directory / f"{table}.csv", directory / f"{table}_synthetic.csv"]
        matches = [path for path in candidates if path.is_file()]
        require(matches, "optimization_input_file",
                f"Missing table {table}; expected one of: {candidates[0]}, {candidates[1]}")
        require(len(matches) == 1, "optimization_table_files",
                f"Ambiguous table {table}; both filenames exist: {matches}")
        paths[table] = matches[0]
    require(len(set(paths.values())) == len(paths), "optimization_table_files",
            "One CSV cannot represent multiple metadata tables")
    if strict:
        extra = set(directory.glob("*.csv")) - set(paths.values())
        require(not extra, "optimization_tables",
                "CSV files outside metadata: " + str(sorted(str(path) for path in extra)))
    return paths


def iso_time(value):
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    require(parsed.tzinfo is not None, "C-05", "Time values must include timezone offsets")
    return parsed.astimezone(timezone.utc).isoformat()


def _parse_int(value):
    try:
        return int(value)
    except ValueError:
        try:
            number = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError(f"invalid literal for int(): {value!r}") from exc
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError(f"invalid literal for int(): {value!r}")
        return int(number)


def _infer(values):
    values = [v for v in values if v is not None]
    if not values:
        return "categorical"
    try:
        for v in values:
            int(v)
        return "integer"
    except (ValueError, TypeError):
        try:
            if all(math.isfinite(float(v)) for v in values):
                return "numerical"
        except (ValueError, TypeError):
            pass
    return "categorical"


def read_csv_table(path, column_meta=None, namespace="real", table="table", null_values=None):
    require(null_values is not None, "C-04", "Explicit csv_null_values required, e.g. [\"\"]")
    null_markers = set(null_values or [])
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        require(names and len(names) == len(set(names)) and not (set(names) & RESERVED),
                "csv_columns", f"Invalid or reserved columns in {table}")
        rows = list(reader)
    require(all(None not in r and all(v is not None for v in r.values()) for r in rows),
            "csv_shape", f"Malformed CSV rows in {table}")
    for row in rows:
        for c, v in row.items():
            row[c] = None if v in null_markers else v
    column_meta = copy.deepcopy(column_meta or {})
    require(set(column_meta) <= set(names), "metadata_columns", f"Unknown columns in {table}")
    for c in names:
        m = column_meta.setdefault(c, {})
        require(isinstance(m, dict), "metadata_columns", f"Bad metadata for {table}.{c}")
        if "sdtype" not in m:
            m.update(sdtype=_infer([r[c] for r in rows]), type_source="csv_inferred")
        else:
            m["type_source"] = m.get("type_source", "declared")
        sdtype = m["sdtype"]
        require(sdtype in {"integer", "numerical", "categorical", "datetime", "boolean"},
                "column_type", f"Unsupported sdtype: {sdtype}", "unsupported")
        scaled_number = None
        if sdtype == "numerical":
            from .exact_values import scaled_number
        for row_index, r in enumerate(rows, start=2):
            raw_value = r[c]
            if raw_value is None:
                continue
            try:
                if sdtype == "integer":
                    r[c] = _parse_int(raw_value)
                elif sdtype == "numerical":
                    exact = scaled_number(raw_value)
                    numeric_value = float(raw_value)
                    require(scaled_number(numeric_value) == exact, "numeric_precision",
                            f"Value cannot be represented in original units: {table}.{c}")
                    require(math.isfinite(numeric_value), "column_value", f"Nonfinite value: {table}.{c}")
                    r[c] = numeric_value
                elif sdtype == "datetime":
                    r[c] = iso_time(raw_value)
                elif sdtype == "boolean":
                    require(str(raw_value).lower() in {"true", "false", "0", "1"}, "column_value", c)
                    r[c] = int(str(raw_value).lower() in {"true", "1"})
            except ValueError as exc:
                raise ValueError(
                    f"Invalid {sdtype} value in {table}.{c} "
                    f"(file={path}, line={row_index}, value={raw_value!r}): {exc}"
                ) from exc
            except PipelineError as exc:
                raise PipelineError(
                    exc.status, exc.code,
                    f"{exc} (table={table}, column={c}, file={path}, line={row_index}, value={raw_value!r})"
                ) from exc
    for i, row in enumerate(rows):
        row.update({ROW_ID: f"{namespace}:{table}:{i}", ORIGIN: namespace})
    return rows, column_meta


def normalize_metadata(raw, paths, null_values, namespace="real"):
    meta = copy.deepcopy(raw)
    require(isinstance(meta.get("tables"), dict) and meta["tables"], "metadata", "metadata.tables required")
    require(set(paths) == set(meta["tables"]), "table_files", "Provide exactly one CSV for each table")
    db = {}
    for table, spec in meta["tables"].items():
        require(isinstance(table, str) and table.isidentifier(), "table_name", "Table names must be identifiers")
        require("primary_key" in spec and "foreign_keys" in spec, "keys", f"PK/FK declarations required: {table}")
        # TODO[C-10]: DDL parsing is intentionally unsupported until its format is selected.
        require(spec.get("ddl") is None, "C-10", "ddl is not implemented; declare rules explicitly", "unsupported")
        db[table], spec["columns"] = read_csv_table(
            paths[table], spec.get("columns"), namespace=namespace,
            table=table, null_values=null_values)
        spec["primary_key"] = columns(spec["primary_key"])
        require(set(spec["primary_key"]) <= set(spec["columns"]), "primary_key", table)
        require(isinstance(spec["foreign_keys"], list), "foreign_keys", table)
    for table, spec in meta["tables"].items():
        for fk in spec["foreign_keys"]:
            fk["columns"] = columns(fk.get("columns"))
            ref = fk.get("references", {})
            require(ref.get("table") in meta["tables"], "foreign_key", f"Unknown parent in {table}")
            ref["columns"] = columns(ref.get("columns"))
            parent = meta["tables"][ref["table"]]
            require(set(fk["columns"]) <= set(spec["columns"]) and
                    ref["columns"] == parent["primary_key"] and
                    len(fk["columns"]) == len(ref["columns"]), "foreign_key", f"Bad FK in {table}")
            require(type(fk.get("nullable")) is bool, "C-04", "Each FK needs explicit nullable=true/false")
            require(all(spec["columns"][c]["sdtype"] == parent["columns"][p]["sdtype"]
                        for c, p in zip(fk["columns"], ref["columns"])), "foreign_key_type", table)
    meta["schema_version"] = "0.2"
    return meta, db


def require_disjoint_targets(train, test, metadata, target_tables):
    """Reject train/test overlap for tables that the generator is asked to model."""
    for table in target_tables:
        key_columns = metadata["tables"][table]["primary_key"]
        train_keys = {tuple(row[c] for c in key_columns) for row in train[table]}
        test_keys = {tuple(row[c] for c in key_columns) for row in test[table]}
        overlap = train_keys & test_keys
        require(not overlap, "data_split_overlap",
                f"train/test primary keys overlap in target table {table}")
