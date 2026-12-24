"""Independently check supplied CSVs with the same O3/O9 constraint semantics.

Run from the repository root::

    python -m mtg.utils.optimization.check_constraints \
        --data-path data/trade \
        --constraints-path output/trade/analysis/constraints.ir.json \
        --repaired-path output/trade/optimization/v1

The data path contains metadata.json and config.json. The repaired path may be
a version directory with repaired/ or the CSV directory itself. This module
never solves, edits CSVs, or publishes a version. Only --output writes a report.
"""
import argparse
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

from ..configuration import load_dataset_config
from ..constraints import extract_schema_constraints
from ..core import PipelineError, read_json, require
from ..data import ROW_ID, normalize_metadata, table_csv_paths
from ..exact_values import runtime_value
from ..join_graph import build_join_graph
from ..repair_config import normalize_domain_spec
from ..validation import Validator
from .initialization import OptimizationBudget, _build_indices, _select_constraints
from .verification import _audit


def check_constraints(data_path, constraints_path, repaired_path):
    """Return a JSON-safe full constraint report for an explicitly supplied dataset.

    Declared column domains and all accepted business rules are checked,
    regardless of hardness. Candidate and rejected rules are listed in
    constraint_selection and are not enforced,
    matching Optimization. A structural violation prevents business enumeration
    because invalid PK/FK indices cannot identify physical instances reliably.
    """
    started = time.monotonic()
    data = Path(data_path).expanduser().resolve()
    constraints = Path(constraints_path).expanduser().resolve()
    repaired = Path(repaired_path).expanduser().resolve()
    csv_path = repaired / "repaired" if (repaired / "repaired").is_dir() else repaired
    try:
        require(data.is_dir() and csv_path.is_dir() and constraints.is_file(),
                "constraint_check_input", "Provide a dataset directory, IR JSON file and repaired CSV directory", "blocked_input")
        config, _ = load_dataset_config(data.name, data_root=data.parent)
        policy = config["validation"]
        budget = OptimizationBudget(started, {"timeout_seconds": policy["timeout_seconds"]})
        budget.check()
        raw_metadata = read_json(data / "metadata.json")
        paths = table_csv_paths(csv_path, raw_metadata["tables"])
        metadata, db = normalize_metadata(raw_metadata, paths, config["csv_null_values"], namespace="manual")
        graph = build_join_graph(metadata)
        rules, selection = _select_constraints(read_json(constraints), metadata, graph, budget)
    except PipelineError:
        raise
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise PipelineError("blocked_input", "constraint_check_input", str(exc)) from exc

    report = {"status": "error", "feasible": False, "audit_complete": False,
        "total_instances": 0, "violated_instances": 0, "violated_structural_rows": 0, "violated_domain_rows": 0,
        "paths": {"data": str(data), "constraints": str(constraints), "repaired": str(repaired),
                  "csv_directory": str(csv_path)},
        "table_rows": {table: len(rows) for table, rows in db.items()},
        "constraint_selection": list(selection), "structural_constraints": [], "domain_constraints": [],
        "business_constraints": [{"constraint_id": rule["id"], "type": rule["type"],
            "hardness": rule["hardness"], "status": "not_evaluated", "total_instances": 0,
            "violated_instances": 0, "witnesses": []} for rule in rules],
        "diagnostics": []}
    try:
        # Check all declared keys before constructing the PK/FK instance indices.
        validator = Validator(db, metadata, policy)
        try:
            for rule in extract_schema_constraints(metadata):
                budget.check()
                report["structural_constraints"].append(validator.validate_constraint(rule))
        finally:
            validator.close()
        structure = report["structural_constraints"]
        report["violated_structural_rows"] = sum(len(r["violated_row_ids"]) for r in structure)
        for table, spec in metadata["tables"].items():
            for column, meta in spec["columns"].items():
                if "domain" not in meta:
                    continue
                domain = normalize_domain_spec(meta["domain"], meta["sdtype"], f"{table}.{column}")
                result = {"constraint_id": f"DOMAIN:{table}.{column}", "table": table, "column": column,
                    "domain": meta["domain"],
                    "status": "ok" if db[table] else "not_applicable", "total_instances": len(db[table]),
                    "violated_instances": 0, "witnesses": []}
                report["domain_constraints"].append(result)
                for row in db[table]:
                    budget.check()
                    value = runtime_value(row[column], meta["sdtype"])
                    allowed = value in domain["values"] if "values" in domain else (
                        value is not None and domain["lower"] <= value <= domain["upper"] and
                        (value - domain["lower"]) % domain["step"] == 0)
                    if not allowed:
                        result["violated_instances"] += 1
                        report["violated_domain_rows"] += 1
                        if len(result["witnesses"]) < policy["max_witnesses"]:
                            result["witnesses"].append({"row_id": row[ROW_ID], "key": spec["primary_key"],
                                "id": [row[c] for c in spec["primary_key"]], "value": row[column]})
        if any(r["status"] not in {"ok", "not_applicable"} for r in structure):
            report["diagnostics"].append({"code": "constraint_check_structure", "message": "Structural audit could not complete"})
        elif report["violated_structural_rows"]:
            report["status"] = "violations"
            report["diagnostics"].append({"code": "constraint_check_structure",
                "message": "PK/FK violations found; business rules were not evaluated against invalid keys"})
        else:
            pk_index, cells, _, forward, reverse = _build_indices(db, metadata, (), (), budget)
            context = SimpleNamespace(candidate_db=db, metadata=metadata, config=config, budget=budget,
                join_graph=graph, accepted_constraints=rules, pk_index=pk_index,
                cell_registry=cells, fk_forward=forward, fk_reverse=reverse)
            # This also uses O3's _instances_for_rule, including full FK SUM groups.
            _audit(context, None, report)
            report["feasible"] = report["violated_domain_rows"] == 0
            report["status"] = "passed" if report["feasible"] else "violations"
    except PipelineError as exc:
        report["diagnostics"].append(exc.as_dict())
        if exc.code == "optimization_verification_constraints" and report["audit_complete"]:
            report["status"] = "violations"
    except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as exc:
        report["diagnostics"].append({"code": "constraint_check_execution", "message": str(exc)})
    from ..dependency import GROUP_TYPES
    for result in report["business_constraints"]:
        result["violation_unit"] = "parent_group" if result["type"] in GROUP_TYPES else "row_binding"
        result["witnesses_truncated"] = result["violated_instances"] > len(result["witnesses"])
    for result in report["domain_constraints"]:
        result["witnesses_truncated"] = result["violated_instances"] > len(result["witnesses"])
    report["elapsed_seconds"] = time.monotonic() - started
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read-only PK/FK, metadata domains and accepted IR check; no solver required")
    parser.add_argument("--data-path", required=True, help="Dataset folder containing metadata.json and config.json")
    parser.add_argument("--constraints-path", required=True, help="Explicit constraints.ir.json file")
    parser.add_argument("--repaired-path", required=True, help="Optimization v1 directory or repaired table CSV directory")
    parser.add_argument("--output", type=Path, help="Optional JSON report file; stdout always contains the report")
    args = parser.parse_args(argv)
    try:
        report = check_constraints(args.data_path, args.constraints_path, args.repaired_path)
        encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded + "\n", encoding="utf-8")
    except (PipelineError, OSError, TypeError, ValueError) as exc:
        diagnostic = exc.as_dict() if isinstance(exc, PipelineError) else {
            "code": "constraint_check_input", "message": str(exc)}
        report = {"status": "error", "feasible": False, "audit_complete": False, "diagnostics": [diagnostic]}
        encoded = json.dumps(report, ensure_ascii=False, indent=2)
    print(encoded)
    return {"passed": 0, "violations": 1, "error": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())


"""
python -m mtg.utils.optimization.check_constraints \
  --data-path data/trade \
  --constraints-path output/trade/analysis/constraints.ir.json \
  --repaired-path output/trade/optimization/v1 \
  --output /tmp/v1_constraint_check.json
"""
