"""Append a generated/repaired database to real TRAIN, preserving PK/FK links.

Read metadata.json beside the real train/ directory. Match each table.csv or
table_synthetic.csv. If any primary-key tuple overlaps, remap key columns in
ALL generated tables together, including columns that are both PKs and FKs.
Integer/numerical IDs become consecutive integers beyond the existing maximum;
categorical IDs receive unique strings. Non-key CSV values are preserved.

Default output: config.OUTPUT_ROOT/<dataset>/evolution_utility/train_<D0|vN>/.
The generated copy is written to tmp/ first; merged table.csv files go in the
output directory. Inputs are read-only and existing outputs are never replaced.
"""
from __future__ import annotations

import argparse
import copy
import csv
import re
from decimal import Decimal
from pathlib import Path

import config as settings
from ...core import columns, read_json


def _metadata(dataset_dir):
    metadata = copy.deepcopy(read_json(dataset_dir / "metadata.json"))
    tables = metadata["tables"]
    if not tables or any(not table.isidentifier() for table in tables):
        raise ValueError("Metadata requires named tables")
    for table, spec in tables.items():
        spec["primary_key"] = columns(spec["primary_key"])
        if not set(spec["primary_key"]) <= set(spec["columns"]):
            raise ValueError(f"Unknown primary-key columns: {table}")
        for fk in spec["foreign_keys"]:
            fk["columns"] = columns(fk["columns"])
            ref = fk["references"]
            ref["columns"] = columns(ref["columns"])
            if (ref["table"] not in tables or
                    ref["columns"] != columns(tables[ref["table"]]["primary_key"]) or
                    len(fk["columns"]) != len(ref["columns"]) or
                    not set(fk["columns"]) <= set(spec["columns"])):
                raise ValueError(f"Invalid foreign-key metadata: {table}")
            for child, parent in zip(fk["columns"], ref["columns"]):
                if spec["columns"][child]["sdtype"] != tables[ref["table"]]["columns"][parent]["sdtype"]:
                    raise ValueError(f"Different PK/FK types: {table}.{child}")
    return metadata


def _read_tables(directory, metadata):
    db, paths = {}, set()
    for table, spec in metadata["tables"].items():
        matches = [path for path in (directory / f"{table}.csv",
                                     directory / f"{table}_synthetic.csv") if path.is_file()]
        if len(matches) != 1 or matches[0] in paths:
            raise ValueError(f"Expected exactly one CSV for {table} in {directory}")
        paths.add(matches[0])
        with matches[0].open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            names = reader.fieldnames or []
            if len(names) != len(set(names)) or set(names) != set(spec["columns"]):
                raise ValueError(f"CSV columns differ from metadata: {matches[0]}")
            db[table] = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in db[table]):
            raise ValueError(f"Malformed CSV rows: {matches[0]}")
    if set(directory.glob("*.csv")) != paths:
        raise ValueError(f"Unexpected CSV files outside metadata: {directory}")
    return db


def _value(row, column, spec, null_values):
    value = row[column]
    if value in null_values:
        return None
    dtype = spec["columns"][column]["sdtype"]
    if dtype == "integer":
        return int(value)
    if dtype == "numerical":
        value = Decimal(value)
        if not value.is_finite():
            raise ValueError(f"Non-finite key: {column}")
    return value


def _primary_keys(db, metadata, null_values):
    keys = {}
    for table, spec in metadata["tables"].items():
        values = [tuple(_value(row, col, spec, null_values) for col in spec["primary_key"])
                  for row in db[table]]
        if any(None in value for value in values) or len(values) != len(set(values)):
            raise ValueError(f"Primary keys must be unique and non-null: {table}")
        keys[table] = set(values)
    return keys


def _validate_foreign_keys(db, metadata, keys, null_values):
    for table, spec in metadata["tables"].items():
        for fk in spec["foreign_keys"]:
            for row in db[table]:
                value = tuple(_value(row, col, spec, null_values) for col in fk["columns"])
                if None in value and fk["nullable"]:
                    continue  # SQL MATCH SIMPLE: any NULL exempts the tuple.
                if value not in keys[fk["references"]["table"]]:
                    raise ValueError(f"Unresolved foreign key in {table}: {fk['columns']}={value}")


def _remap_generated(train, generated, metadata, null_values):
    # Equal-ID columns form connected components along each FK -> PK link.
    # One mapping per component also preserves shared PK/FK columns and cycles.
    graph = {}
    for table, spec in metadata["tables"].items():
        for col in spec["primary_key"]:
            graph.setdefault((table, col), set())
        for fk in spec["foreign_keys"]:
            for child, parent in zip(fk["columns"], fk["references"]["columns"]):
                left, right = (table, child), (fk["references"]["table"], parent)
                graph.setdefault(left, set()).add(right)
                graph.setdefault(right, set()).add(left)
    seen, mappings = set(), {}
    for start in sorted(graph):
        if start in seen:
            continue
        group, pending = set(), [start]
        while pending:
            node = pending.pop()
            if node in group:
                continue
            group.add(node)
            pending.extend(graph[node] - group)
        seen.update(group)
        used, old = set(), set()
        for table, col in sorted(group):
            spec = metadata["tables"][table]
            for db, values in ((train, used), (generated, old)):
                values.update(_value(row, col, spec, null_values) for row in db[table])
        used.discard(None)
        old.discard(None)
        used.update(old)
        dtype = metadata["tables"][start[0]]["columns"][start[1]]["sdtype"]
        if not old:
            mapping = {}
        elif dtype in {"integer", "numerical"}:
            number = int(max(used, default=0)) + 1
            mapping = {}
            for value in sorted(old):
                while str(number) in null_values:
                    number += 1
                mapping[value] = str(number)
                number += 1
        elif dtype == "categorical":
            mapping, number = {}, 1
            for value in sorted(old):
                while f"__utility_generated_{number}" in used or f"__utility_generated_{number}" in null_values:
                    number += 1
                mapping[value] = f"__utility_generated_{number}"
                number += 1
        else:
            raise ValueError(f"Cannot allocate fresh IDs of type {dtype}: {start}")
        for node in group:
            mappings[node] = mapping
    result = copy.deepcopy(generated)
    for (table, col), mapping in mappings.items():
        spec = metadata["tables"][table]
        for row in result[table]:
            value = _value(row, col, spec, null_values)
            if value is not None:
                row[col] = mapping[value]
    return result


def _write_tables(db, metadata, directory):
    for table, rows in db.items():
        with (directory / f"{table}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metadata["tables"][table]["columns"]))
            writer.writeheader()
            writer.writerows(rows)


def merge_datasets(train_dir, generated_dir, output_dir=None):
    """Merge two complete databases; return output paths and per-table counts.

    train_dir must be data/<dataset>/train, with metadata.json in its parent.
    generated_dir accepts CSV directories or a current vN export containing
    repaired/. Default naming takes the nearest D0/vN input path component.
    Existing PK duplicates or dangling FKs are rejected before any files are
    written: their original relationships cannot be remapped unambiguously.
    """
    train_path = Path(train_dir).expanduser().resolve()
    source = Path(generated_dir).expanduser().resolve()
    if train_path.name != "train" or not train_path.is_dir() or not source.is_dir():
        raise ValueError("Provide an existing real train/ directory and generated directory")
    dataset = train_path.parent.name
    version = next((part for part in reversed(source.parts)
                    if part == "D0" or re.fullmatch(r"v[0-9]+", part)), None)
    if output_dir is None and version is None:
        raise ValueError("Default output requires a D0/vN input path; otherwise specify output_dir")
    output = (Path(output_dir).expanduser() if output_dir is not None else
              Path(settings.OUTPUT_ROOT) / dataset / "evolution_utility" / f"train_{version}").resolve()
    csv_source = source / "repaired" if source.name != "repaired" and (source / "repaired").is_dir() else source
    if output.exists() or output.is_relative_to(train_path) or output.is_relative_to(source):
        raise ValueError("Output must be new and outside both input directories")
    metadata = _metadata(train_path.parent)
    null_values = set(settings.DEFAULTS["csv_null_values"])
    config_path = train_path.parent / "config.json"
    if config_path.is_file():
        null_values = set(read_json(config_path).get("csv_null_values", null_values))
    train, generated = _read_tables(train_path, metadata), _read_tables(csv_source, metadata)
    train_keys = _primary_keys(train, metadata, null_values)
    generated_keys = _primary_keys(generated, metadata, null_values)
    _validate_foreign_keys(train, metadata, train_keys, null_values)
    _validate_foreign_keys(generated, metadata, generated_keys, null_values)
    overlap = [table for table in metadata["tables"] if train_keys[table] & generated_keys[table]]
    if overlap:
        generated = _remap_generated(train, generated, metadata, null_values)
    merged = {table: train[table] + generated[table] for table in metadata["tables"]}
    merged_keys = _primary_keys(merged, metadata, null_values)
    _validate_foreign_keys(merged, metadata, merged_keys, null_values)
    output.mkdir(parents=True, exist_ok=False)
    temporary = output / "tmp"
    temporary.mkdir()
    _write_tables(generated, metadata, temporary)
    _write_tables(merged, metadata, output)
    return {"dataset": dataset, "version": version, "output_dir": str(output),
            "temporary_dir": str(temporary), "ids_remapped": bool(overlap),
            "overlapping_tables": overlap,
            "tables": {table: {"real": len(train[table]), "generated": len(generated[table]),
                               "merged": len(merged[table])} for table in merged}}


def run_with_local_config():
    """Merge without CLI arguments; edit all input paths in this method."""
    import json

    # 在本方法内修改全部运行参数。
    dataset_name = "trade"
    train_dir = settings.DATA_ROOT / dataset_name / "train"
    generated_dir = settings.OUTPUT_ROOT / dataset_name / "synthesis" / "D0"
    # 修复数据示例：settings.OUTPUT_ROOT / dataset_name / "optimization" / "v1"
    output_dir = settings.OUTPUT_ROOT / dataset_name / "evolution_utility" / "train_D0" / "train" # 使用默认 train_D0/train_vN；也可设为自定义的新目录 Path。
    summary = merge_datasets(train_dir, generated_dir, output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main(argv=None):
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Default: OUTPUT_ROOT/dataset/evolution_utility/train_D0|vN/train")
    args = parser.parse_args(argv)
    print(json.dumps(merge_datasets(args.train_dir, args.generated_dir, args.output_dir),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    # main()
    run_with_local_config()
