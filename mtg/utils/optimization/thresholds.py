"""Validate the train threshold artifact and turn it into default search domains."""
from ..core import columns, read_json, require
from ..repair_config import typed_runtime


def load_column_thresholds(path, metadata, train, budget):
    """Load only dataset/gen/column_thresholds.json when supplied."""
    if not path.exists():
        return None
    require(path.is_file(), "optimization_thresholds", f"Threshold path must be a file: {path}")
    data = read_json(path)
    require(isinstance(data, dict) and data.get("schema_version") == "1" and data.get("source") == "train"
            and data.get("semantics") == "observed_train_thresholds" and isinstance(data.get("tables"), dict)
            and set(data["tables"]) == set(metadata["tables"]),
            "optimization_thresholds", "Invalid train threshold schema/table coverage")
    for table, spec in metadata["tables"].items():
        budget.check()
        observed = data["tables"][table]
        expected = set(spec["columns"]) - set(columns(spec["primary_key"]))
        require(isinstance(observed, dict) and type(observed.get("row_count")) is int
                and observed["row_count"] == len(train[table]) and isinstance(observed.get("columns"), dict)
                and set(observed["columns"]) == expected,
                "optimization_thresholds", f"Threshold rows/non-PK columns differ from train metadata: {table}")
        for column, record in observed["columns"].items():
            budget.check()
            name = f"{table}.{column}"
            dtype = spec["columns"][column]["sdtype"]
            require(isinstance(record, dict) and record.get("sdtype") == dtype
                    and all(type(record.get(key)) is int and record[key] >= 0 for key in ("non_null_count", "null_count"))
                    and record["non_null_count"] + record["null_count"] == observed["row_count"],
                    "optimization_thresholds", f"Invalid threshold type/counts: {name}")
            if dtype in {"categorical", "boolean"}:
                require(record.get("op") == "in" and isinstance(record.get("values"), list),
                        "optimization_thresholds", f"Threshold must contain an IN set: {name}")
                values = []
                for value in record["values"]:
                    budget.check()
                    values.append(typed_runtime(value, dtype, name))
                require(len(values) == len(set(values)) and len(values) <= record["non_null_count"]
                        and bool(values) == bool(record["non_null_count"]),
                        "optimization_thresholds", f"Invalid threshold IN values: {name}")
            else:
                require("lower" in record and "upper" in record, "optimization_thresholds", f"Missing threshold bounds: {name}")
                if record["non_null_count"] == 0:
                    require(record["lower"] is None and record["upper"] is None,
                            "optimization_thresholds", f"Empty observations need null bounds: {name}")
                else:
                    require(typed_runtime(record["lower"], dtype, name) <= typed_runtime(record["upper"], dtype, name),
                            "optimization_thresholds", f"Reversed threshold bounds: {name}")
    return data

