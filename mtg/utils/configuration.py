from pathlib import Path

from .core import require


def validate_mode(config, metadata):
    names = set(metadata["tables"])
    mode, targets = config.get("generation_mode"), config.get("target_tables")
    require(mode in {"full", "partial"}, "C-01", "generation_mode must be full or partial")
    require(isinstance(targets, list) and targets and set(targets) <= names,
            "target_tables", "target_tables must name existing tables")
    require(len(set(targets)) == len(targets), "target_tables", "Duplicate targets")
    if mode == "full":
        require(set(targets) == names, "C-01", "full mode must target every table")
    else:
        # TODO[C-01]: Other composition/snapshot semantics need a research decision.
        require(config.get("compose_policy") in {"append", "replace"}, "C-01",
                "partial needs compose_policy=append or replace")
        require(config.get("reference_snapshot_policy") == "provided_read_only", "C-01",
                "partial requires an explicitly provided, read-only reference snapshot")
        require(config.get("non_target_export") == "copy_reference", "C-01",
                "Only explicit non_target_export=copy_reference is implemented")


def dataset_workload_files(dataset_dir):
    """Return workload files when the dataset folder has fre.csv and at least one .sql."""
    workload_dir = Path(dataset_dir) / "constraints" / "workload"
    if not workload_dir.is_dir():
        return []
    files = [path for path in workload_dir.iterdir() if path.is_file()]
    has_frequency = any(path.name == "fre.csv" for path in files)
    has_sql = any(path.suffix == ".sql" for path in files)
    if not (has_frequency and has_sql):
        return []
    return sorted(files, key=lambda path: path.name)


# Dataset files may override business choices, not common engineering settings.
DATASET_KEYS = {"generation_mode", "target_tables", "compose_policy", "generator",
                "evaluation", "repair", "operators", "discovery", "csv_null_values",
                "constraint_weight"}
DATASET_NESTED_KEYS = {
    "discovery": {"acceptance_policy", "include_schema_constraints",
                  "max_violation_rate", "include_group_evidence",
                  "mode", "external_constraints_path"},
    "repair": {"mutable_columns", "immutable_columns", "max_scope_rows",
               "max_instances", "max_component_cells", "max_expansions",
               "max_message_entries", "max_elimination_combinations",
               "max_prefix_states", "enable_prefix_sum",
               "solver", "write_stage_artifacts", "write_verification_artifacts",
               "dp_postprocess", "external_constraints_path",
               "timeout_seconds", "binding_timeout_seconds",
               "solver_timeout_seconds", "elimination_timeout_seconds",
               "numeric_precision", "datetime_precision",
               "numeric_scale_floor", "datetime_scale_floor",
               "domains", "base_weights", "field_scales",
               "alpha", "beta", "gamma",
               "density_bins", "density_smoothing", "density_precision",
               "interior_candidates"},
    "evaluation": {"object", "required_metrics", "columns", "table_aggregation"},
}


def _merge(defaults, overrides):
    import copy
    result = copy.deepcopy(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_dataset_config(dataset, data_root=None, *, dataset_dir=None):
    """Resolve conventional input files and merge independent copies of defaults."""
    import config as settings
    from .core import read_json
    from .paths import dataset_directory

    base = dataset_directory(dataset, data_root, directory=dataset_dir)
    user = read_json(base / "config.json")
    require(isinstance(user, dict), "dataset_config", "config.json must contain an object")
    require(set(user) <= DATASET_KEYS, "dataset_config",
            "Unknown/shared/preprocessing settings in dataset config: " + str(sorted(set(user) - DATASET_KEYS)))
    for section, keys in DATASET_NESTED_KEYS.items():
        if section in user:
            require(isinstance(user[section], dict) and set(user[section]) <= keys,
                    "dataset_config", f"Only dataset-specific {section} keys are allowed: {sorted(keys)}")
    merged = _merge(settings.DEFAULTS, user)
    # Each column's domain is a complete declaration, not a recursive patch.
    import copy
    require(isinstance(user.get("repair", {}).get("domains", {}), dict), "repair_config", "repair.domains must be an object")
    merged["repair"]["domains"] = copy.deepcopy(settings.DEFAULTS["repair"]["domains"])
    merged["repair"]["domains"].update(copy.deepcopy(user.get("repair", {}).get("domains", {})))
    merged["discovery"]["sampling_seed"] = settings.SEED
    require(type(merged["discovery"].get("include_schema_constraints", True)) is bool,
            "discovery_schema_constraints", "discovery.include_schema_constraints must be a boolean")
    metadata = read_json(base / "metadata.json")
    require(isinstance(metadata.get("tables"), dict) and metadata["tables"], "metadata", "metadata.tables required")
    require(all(isinstance(t, str) and t.isidentifier() for t in metadata["tables"]),
            "table_name", "Metadata table names must be identifiers")
    from .repair_config import validate_repair_configuration
    validate_repair_configuration(merged["repair"], metadata)
    merged["metadata"] = "metadata.json"
    merged["table_files"] = {
        view: {t: f"{view}/{t}.csv" for t in metadata["tables"]}
        for view in ("train", "test")
    }
    workload_dir = base / "constraints/workload"
    require(not workload_dir.exists() or workload_dir.is_dir(), "workload",
            "constraints/workload must be a directory")
    merged["workload"] = "constraints/workload" if dataset_workload_files(base) else None
    # TODO: Feed optional inequality-only user_constraints.txt to discovery LLM.
    validate_mode(merged, metadata)
    return merged, base
