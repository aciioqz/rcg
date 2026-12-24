"""Supervised column completion with separate TRAIN and original data paths.

Only TRAIN target entities are split, 3:1, before any JOIN. Other TRAIN tables
are shared context for training and validation. TEST is never split or tuned on.
Metadata and fixed TEST come exclusively from origin_data_dir under DATA_ROOT;
TRAIN can be original, generated, repaired, or merged CSVs without these files.
JOINs are ordered left joins rooted at the target table; PK/FK columns are not
model features. One-to-many rows stay together and receive inverse-multiplicity
weights. Final predictions are averaged per target entity (class probabilities
for classification), so each entity contributes once to the reported metrics.

Python API: prepare_tasks(train_dir, targets, origin_data_dir, joins=...) then
train_and_evaluate(task, output_dir). The CLI accepts a JSON specification:
{"targets": [{"table": "users", "label": "gender",
              "task_type": "classification"}],
 "joins": [{"left_table": "users", "right_table": "orders",
            "left_on": ["users_id"], "right_on": ["users_id"]},
           {"left_table": "orders", "right_table": "product",
            "left_on": ["product_id"], "right_on": ["product_id"]}]}
Omit joins for independent, unjoined tasks (one target per selected table).
Input: train_dir/<table>.csv (or <table>_synthetic.csv), and
origin_data_dir/metadata.json, origin_data_dir/test/<table>.csv.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import config as settings
from ...core import read_json, write_json
from ...data import ORIGIN, ROW_ID, normalize_metadata, require_disjoint_targets


LABEL = "__utility_label"
WEIGHT = "__utility_weight"


@dataclass(frozen=True)
class Target:
    table: str
    label: str
    task_type: str  # classification or regression; explicitly chosen by user


@dataclass(frozen=True)
class Join:
    left_table: str
    right_table: str
    left_on: tuple[str, ...]
    right_on: tuple[str, ...]


@dataclass
class PreparedTask:
    target: Target
    data: dict
    entities: dict
    seed: int
    joins: tuple[Join, ...]


def _table_paths(directory, tables):
    if not directory.is_dir():
        raise ValueError(f"CSV directory does not exist: {directory}")
    paths = {}
    for table in tables:
        matches = [path for path in (directory / f"{table}.csv",
                                     directory / f"{table}_synthetic.csv") if path.is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one CSV for {table} in {directory}")
        paths[table] = matches[0]
    if len(set(paths.values())) != len(paths) or set(directory.glob("*.csv")) != set(paths.values()):
        raise ValueError(f"CSV files must match the metadata tables exactly: {directory}")
    return paths


def _load_tables(train_dir, origin_data_dir, null_values):
    import pandas as pd

    origin = Path(origin_data_dir).expanduser().resolve()
    if not origin.is_dir() or origin.parent != Path(settings.DATA_ROOT).expanduser().resolve():
        raise ValueError("origin_data_dir must be an original dataset under config.DATA_ROOT")
    train_path = Path(train_dir).expanduser().resolve()
    if train_path.name != "repaired" and (train_path / "repaired").is_dir():
        train_path = train_path / "repaired"
    raw = read_json(origin / "metadata.json")
    metadata, train = normalize_metadata(
        raw, _table_paths(train_path, raw["tables"]),
        null_values, namespace="train")
    _, test = normalize_metadata(
        metadata, _table_paths(origin / "test", metadata["tables"]),
        null_values, namespace="test")
    require_disjoint_targets(train, test, metadata, list(metadata["tables"]))
    frames = {}
    for split, db in (("train", train), ("test", test)):
        frames[split] = {}
        for table, rows in db.items():
            spec = metadata["tables"][table]
            frame = pd.DataFrame(rows, columns=list(spec["columns"]) + [ROW_ID, ORIGIN])
            keys = spec["primary_key"]
            if not keys or frame[keys].isna().any().any() or frame.duplicated(keys).any():
                raise ValueError(f"{split}.{table} requires unique, non-null primary keys")
            frames[split][table] = frame.drop(columns=[ROW_ID, ORIGIN])
    return metadata, frames


def _validate_joins(metadata, target, joins):
    if not joins:
        return
    edges = []
    for table, spec in metadata["tables"].items():
        for fk in spec["foreign_keys"]:
            edges.append((table, fk["references"]["table"],
                          tuple(fk["columns"]), tuple(fk["references"]["columns"])))
    seen = {target.table}
    for join in joins:
        if join.left_table not in seen or join.right_table in seen:
            raise ValueError("JOIN order must extend the target table with a new table each step")
        if join.right_table not in metadata["tables"]:
            raise ValueError(f"Unknown JOIN table: {join.right_table}")
        if not join.left_on or len(join.left_on) != len(join.right_on):
            raise ValueError("JOIN columns must be nonempty and have matching lengths")
        forward = (join.left_table, join.right_table, tuple(join.left_on), tuple(join.right_on))
        reverse = (join.right_table, join.left_table, tuple(join.right_on), tuple(join.left_on))
        if forward not in edges and reverse not in edges:
            raise ValueError(f"JOIN must follow a declared FK: {forward}")
        seen.add(join.right_table)
    if seen != set(metadata["tables"]):
        raise ValueError("JOIN mode requires an explicit order covering all tables")


def _features(tables, root, metadata, target, joins):
    key_cols = metadata["tables"][target.table]["primary_key"]
    frame = root.rename(columns=lambda c: f"{target.table}.{c}")
    for join in joins:
        left_on = [f"{join.left_table}.{c}" for c in join.left_on]
        right_on = [f"{join.right_table}.{c}" for c in join.right_on]
        right = tables[join.right_table].rename(columns=lambda c: f"{join.right_table}.{c}")
        # SQL NULLs do not match each other; pandas merge otherwise matches them.
        right = right.dropna(subset=right_on)
        frame = frame.merge(right, how="left", left_on=left_on, right_on=right_on, sort=False)
    entities = [tuple(row) for row in frame[[f"{target.table}.{c}" for c in key_cols]]
                .itertuples(index=False, name=None)]
    label_col = f"{target.table}.{target.label}"
    exclude = set()
    for table, spec in metadata["tables"].items():
        keys = set(spec["primary_key"])
        keys.update(c for fk in spec["foreign_keys"] for c in fk["columns"])
        exclude.update(f"{table}.{c}" for c in keys)
    frame = frame.drop(columns=list(exclude & set(frame.columns))).rename(columns={label_col: LABEL})
    if len(frame.columns) < 2:
        raise ValueError(f"No non-key features for {target.table}.{target.label}")
    return frame.reset_index(drop=True), entities


def prepare_tasks(train_dir, targets, origin_data_dir, *, joins=(), seed=42, null_values=("",)):
    """Read TRAIN CSVs and original metadata/TEST; split TRAIN targets 75:25.

    origin_data_dir must be config.DATA_ROOT/<dataset>. TRAIN has no requirement
    to contain metadata or TEST; generated, repaired, and merged CSVs are allowed.
    Classification uses stratification. Tiny/rare classes that cannot support
    it produce an error rather than a different policy. Missing labels are
    excluded from supervised samples, while context tables remain available.
    """
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    metadata, tables = _load_tables(train_dir, origin_data_dir, null_values)
    targets, joins = tuple(targets), tuple(joins)
    if not targets or len({t.table for t in targets}) != len(targets):
        raise ValueError("Specify one target per selected table")
    if joins and len(targets) != 1:
        raise ValueError("JOIN mode accepts exactly one target")
    prepared = []
    for target in targets:
        spec = metadata["tables"].get(target.table)
        if spec is None or target.label not in spec["columns"]:
            raise ValueError(f"Unknown target: {target.table}.{target.label}")
        keys = set(spec["primary_key"])
        keys.update(c for fk in spec["foreign_keys"] for c in fk["columns"])
        if target.label in keys:
            raise ValueError("Target labels must be non-key columns")
        if target.task_type not in {"classification", "regression"}:
            raise ValueError("task_type must be classification or regression")
        _validate_joins(metadata, target, joins)
        roots = {split: db[target.table].dropna(subset=[target.label]).copy()
                 for split, db in tables.items()}
        if any(frame.empty for frame in roots.values()):
            raise ValueError(f"No labeled TRAIN/TEST rows for {target}")
        if target.task_type == "regression":
            for frame in roots.values():
                frame[target.label] = pd.to_numeric(frame[target.label], errors="raise")
                if not np.isfinite(frame[target.label]).all():
                    raise ValueError("Regression labels must be finite numbers")
        elif roots["train"][target.label].nunique() < 2:
            raise ValueError("Classification TRAIN requires at least two classes")
        train_root, val_root = train_test_split(
            roots["train"], test_size=0.25, random_state=seed,
            stratify=roots["train"][target.label] if target.task_type == "classification" else None)
        if target.task_type == "classification":
            classes = set(train_root[target.label])
            if not set(val_root[target.label]) <= classes or not set(roots["test"][target.label]) <= classes:
                raise ValueError("VAL/TEST contains a class absent from the training targets")
        data, entities = {}, {}
        for split, root in (("train", train_root), ("val", val_root), ("test", roots["test"])):
            context = tables["test" if split == "test" else "train"]
            data[split], entities[split] = _features(context, root, metadata, target, joins)
        prepared.append(PreparedTask(target, data, entities, seed, joins))
    return prepared


def _weighted_data(task, split):
    from collections import Counter

    frame = task.data[split].copy()
    counts = Counter(task.entities[split])
    scale = len(frame) / len(counts)
    frame[WEIGHT] = [scale / counts[key] for key in task.entities[split]]
    return frame


def _score(predictor, task, split, model):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

    frame = task.data[split]
    groups, _ = pd.factorize(task.entities[split])
    labels = frame[LABEL].groupby(groups, sort=True).first()
    features = frame.drop(columns=LABEL)
    if task.target.task_type == "regression":
        predictions = pd.Series(np.asarray(predictor.predict(features, model=model)))
        predictions = predictions.groupby(groups, sort=True).mean()
        return {"mae": float(mean_absolute_error(labels, predictions)),
                "rmse": float(np.sqrt(mean_squared_error(labels, predictions))),
                "r2": float(r2_score(labels, predictions)) if len(labels) > 1 else None}
    probabilities = predictor.predict_proba(features, model=model, as_multiclass=True)
    probabilities = probabilities.reset_index(drop=True).groupby(groups, sort=True).mean()
    predictions = probabilities.idxmax(axis=1)
    result = {"accuracy": float(accuracy_score(labels, predictions)),
              "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
              "auroc": None}
    classes = list(probabilities.columns)
    if len(classes) == 2 and labels.nunique() == 2:
        result["auroc"] = float(roc_auc_score(labels == classes[1], probabilities.iloc[:, 1]))
    elif len(classes) > 2 and set(labels) == set(classes):
        result["auroc"] = float(roc_auc_score(labels, probabilities, labels=classes,
                                               multi_class="ovr", average="macro"))
    return result


def train_and_evaluate(task, output_dir, *, time_limit=None, keep_model_artifacts=False):
    """Fit XGB and GBM with explicit VAL; report per-entity VAL/TEST metrics.

    time_limit is per family in seconds. Missing/failed families raise instead of
    returning a silently incomplete comparison. Output directories must be new.
    Only metrics.json is retained unless keep_model_artifacts is True.
    """
    from autogluon.tabular import TabularPredictor

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    if task.target.task_type == "regression":
        problem_type, metric = "regression", "root_mean_squared_error"
    else:
        problem_type = "binary" if task.data["train"][LABEL].nunique() == 2 else "multiclass"
        metric = "roc_auc" if problem_type == "binary" else "f1_macro"
    report = {"target": vars(task.target), "seed": task.seed, "metric_unit": "target_entity",
              "train_val_ratio": [3, 1], "joins": [vars(join) for join in task.joins],
              "splits": {}, "models": {}}
    for split, frame in task.data.items():
        ids = list(dict.fromkeys(task.entities[split]))
        report["splits"][split] = {"rows": len(frame), "entities": len(ids), "primary_keys": ids}
    model_storage = (nullcontext(output) if keep_model_artifacts else
                     TemporaryDirectory(prefix="utility_models_", dir=output))
    with model_storage as model_root:
        for family in ("XGB", "GBM"):
            predictor = TabularPredictor(
                label=LABEL, problem_type=problem_type, eval_metric=metric,
                path=str(Path(model_root) / family), sample_weight=WEIGHT, weight_evaluation=True)
            parameters = {"random_state": task.seed} if family == "XGB" else {"seed": task.seed}
            predictor.fit(
                train_data=_weighted_data(task, "train"), tuning_data=_weighted_data(task, "val"),
                hyperparameters={family: parameters}, time_limit=time_limit, num_bag_folds=0,
                num_stack_levels=0, fit_weighted_ensemble=False, dynamic_stacking=False,
                calibrate_decision_threshold=False, refit_full=False)
            models = predictor.model_names()
            if len(models) != 1:
                raise RuntimeError(f"Expected one trained {family} model, received {models}")
            report["models"][family] = {"model": models[0],
                                         "val": _score(predictor, task, "val", models[0]),
                                         "test": _score(predictor, task, "test", models[0])}
    write_json(output / "metrics.json", report)
    return report


def run_with_local_config():
    """Run without CLI arguments or a JSON spec; edit the parameters below."""
    # 在本方法内修改全部运行参数。
    dataset_name = "trade"
    origin_data_dir = settings.DATA_ROOT / dataset_name
    train_dir = origin_data_dir / "train"  # 也可指定生成、修复或合并后的 CSV 目录。
    output_dir = settings.OUTPUT_ROOT / dataset_name / "evolution_utility" / "column_completion_run2"
    seed = 42
    time_limit = 30000  # 每个模型家族的秒数；None 表示不限时。
    keep_model_artifacts = False  # Set to True to retain all AutoGluon model artifacts.
    null_values = ("",)
    targets = [Target(table="users", label="gender", task_type="classification")]
    joins = [
        Join("users", "orders", ("users_id",), ("users_id",)),
        Join("orders", "product", ("product_id",), ("product_id",)),
    ]  # 不 JOIN 时设为 []，targets 可为不同表分别指定目标。

    tasks = prepare_tasks(train_dir, targets, origin_data_dir,
                          joins=joins, seed=seed, null_values=null_values)
    reports = []
    for task in tasks:
        reports.append(train_and_evaluate(
            task, output_dir / f"{task.target.table}.{task.target.label}", time_limit=time_limit,
            keep_model_artifacts=keep_model_artifacts))
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True,
                        help="Original, generated, repaired, or merged training CSV directory")
    parser.add_argument("--origin-data-dir", type=Path, required=True,
                        help="Original DATA_ROOT/dataset containing metadata.json and test/")
    parser.add_argument("--spec", type=Path, required=True, help="JSON targets and ordered joins")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--time-limit", type=float, help="Seconds per model family")
    parser.add_argument("--keep-model-artifacts", action="store_true",
                        help="Retain AutoGluon models; otherwise save only metrics.json")
    args = parser.parse_args(argv)
    spec = read_json(args.spec)
    tasks = prepare_tasks(args.train_dir, [Target(**item) for item in spec["targets"]], args.origin_data_dir,
                          joins=[Join(**item) for item in spec.get("joins", [])], seed=args.seed)
    for task in tasks:
        train_and_evaluate(task, args.output_dir / f"{task.target.table}.{task.target.label}",
                           time_limit=args.time_limit, keep_model_artifacts=args.keep_model_artifacts)


if __name__ == "__main__":
    # main()
    run_with_local_config()
