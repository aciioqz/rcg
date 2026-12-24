import csv
from pathlib import Path

from .configuration import validate_mode
from .core import require, write_json
from .data import ROW_ID, ORIGIN
from .run_logging import log_artifact


def _copy_rows(rows):
    return [dict(row) for row in rows]


def compose_database(generated, reference, metadata, config, *, copy_generated=True):
    validate_mode(config, metadata)
    targets = set(config["target_tables"])
    require(set(generated) == targets, "compose_tables", "Generated tables must match target_tables")
    gen_table = (lambda rows: _copy_rows(rows)) if copy_generated else (lambda rows: list(rows))
    if config["generation_mode"] == "full":
        return {t: gen_table(rows) for t, rows in generated.items()}
    result = {}
    for t in metadata["tables"]:
        if t not in targets:
            result[t] = _copy_rows(reference[t])
        elif config["compose_policy"] == "append":
            result[t] = _copy_rows(reference[t]) + gen_table(generated[t])
        else:
            result[t] = gen_table(generated[t])
    # New PKs must not collide with retained rows; actual FK feasibility is checked by the audit.
    for t, rows in result.items():
        cols = metadata["tables"][t]["primary_key"]
        retained_keys = {tuple(r[c] for c in cols) for r in rows if not str(r[ORIGIN]).startswith("generated:")}
        require(all(tuple(r[c] for c in cols) not in retained_keys for r in rows
                    if str(r[ORIGIN]).startswith("generated:")), "pk_collision",
                f"New keys collide with retained reference rows in {t}", "generation_failed")
    return result


def export_tables(db, metadata, directory, *, overwrite=False, null_values=None):
    if null_values is None:
        null_marker = ""
    else:
        require(isinstance(null_values, (list, tuple)) and null_values
                and all(isinstance(v, str) for v in null_values),
                "csv_null_values", "csv_null_values must be a nonempty list of strings")
        null_marker = null_values[0]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=overwrite)
    if overwrite:
        expected = {f"{table}.csv" for table in db}
        for path in directory.glob("*.csv"):
            if path.name not in expected:
                path.unlink()
    provenance = {}
    for table, rows in db.items():
        cols = list(metadata["tables"][table]["columns"])
        path = directory / f"{table}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            for r in rows:
                writer.writerow([null_marker if r[c] is None else r[c] for c in cols])
        log_artifact(path)
        provenance[table] = [{"export_row": i, "row_id": r[ROW_ID], "origin": r[ORIGIN]}
                             for i, r in enumerate(rows)]
    write_json(directory / "row_provenance.json", provenance)
