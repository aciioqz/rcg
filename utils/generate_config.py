"""Generate a full-table dataset config from metadata, without reading CSVs."""
import argparse
from pathlib import Path

import config as settings
from mtg.utils.core import PipelineError, columns, read_json, require, write_json
from mtg.utils.single_scm import business_columns


def generate_config(data_dir):
    """Write a full config, evaluating each table's first non-key numeric column."""
    data_dir = Path(data_dir).expanduser().resolve()
    metadata = read_json(data_dir / "metadata.json")
    require(isinstance(metadata, dict) and isinstance(metadata.get("tables"), dict)
            and metadata["tables"], "metadata", "metadata.tables must be a nonempty object", "input_error")
    mutable_columns, evaluation_columns = [], []
    for table, spec in metadata["tables"].items():
        require(isinstance(table, str) and table.isidentifier() and isinstance(spec, dict)
                and isinstance(spec.get("columns"), dict) and spec["columns"],
                "metadata_columns", f"Invalid table/columns: {table}", "input_error")
        require(set(columns(spec.get("primary_key"))) <= set(spec["columns"]),
                "primary_key", f"Unknown primary-key columns: {table}", "input_error")
        require(isinstance(spec.get("foreign_keys"), list), "foreign_keys",
                f"foreign_keys must be a list: {table}", "input_error")
        for fk in spec["foreign_keys"]:
            require(isinstance(fk, dict) and set(columns(fk.get("columns"))) <= set(spec["columns"]),
                    "foreign_key", f"Unknown foreign-key columns: {table}", "input_error")
        table_columns = business_columns(metadata, table)
        mutable_columns.extend(table_columns)
        for column, column_spec in spec["columns"].items():
            name = f"{table}.{column}"
            if name in table_columns and column_spec.get("sdtype") in {"numerical", "integer"}:
                evaluation_columns.append(name)
                break
    config = {
        "generation_mode": "full",
        "target_tables": list(metadata["tables"]),
        "generator": dict(settings.DEFAULTS["generator"]),
        "evaluation": {"columns": evaluation_columns},
        "repair": {"mutable_columns": mutable_columns},
    }
    write_json(data_dir / "config.json", config)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate config.json from dataset metadata.json")
    parser.add_argument("data_dir", type=Path, help="Dataset directory; replaces its config.json")
    args = parser.parse_args(argv)
    try:
        config = generate_config(args.data_dir)
    except (PipelineError, OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Generated {args.data_dir.expanduser().resolve() / 'config.json'}: "
          f"{len(config['target_tables'])} tables, {len(config['evaluation']['columns'])} evaluation columns")


if __name__ == "__main__":
    main()
