"""Project-wide MTG defaults. Paths are relative to this file, never the shell cwd.

Dataset config.json contains only dataset-specific generation choices. Train/test
CSV files are prepared offline under each dataset directory. Never store API keys
here. Defaults describe the offline prototype, not a claim that every planned
evaluation metric or generation backend is implemented.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "output"
SEED = 42

# Shared engineering defaults; each load uses a deep copy.
# The partial-mode reference is the offline train view.
# Zero-violation constraints are accepted; hardness promotion is explicitly configured.
DEFAULTS = {
    "csv_null_values": [
        ""
    ],
    "non_target_export": "copy_reference",
    "reference_snapshot_policy": "provided_read_only",
    "reference_source": "train_view",
    "discovery": {
        "workload_role": "relation_scope",
        "frequency_mode": "exact_sql_text",
        "use_where_business_filters": False,
        "sample_target_rows": 100,
        "max_table_rows": 2000,
        "group_sample_max_single_group": 200,
        "prompt_max_rows_per_table": 50,
        "max_prompt_table_chars": 60000,
        "prompt_max_feedback_witnesses": 5,
        "llm_enabled": True,
        "assess_anomalies": False,
        "max_rounds": 3,
        "max_join_hops": 2,
        "max_llm_queries": 4,
        "join_preview_rows": 20,
        "join_preview_timeout_seconds": 10,
        "acceptance_policy": None,
        "max_violation_rate": 0.0,
        "include_schema_constraints": True,
        "include_group_evidence": True,
        "mode": "standard",
        "external_constraints_path": None
    },
    "confidence": {
        "provider": "llm_self_report",
        "model": None,
        "prompt_version": "mtg-graph-ir-v0.3-direction-4"
    },
    "validation": {
        "null_policy": "violation",
        "comparison": "exact",
        "timeout_seconds": 50,
        "max_witnesses": 20,
        "max_binding_product": 1000000
    },
    "constraint_weight": {
        "a": None,
        "b": None,
        "c": None,
        "source_trust": {}
    },
    "generator": {
        "name": "clavaddpm",
        "size_policy": "backend_default"
    },
    "repair": {
        "allowed_actions": [
            "set_cell"
        ],
        "mutable_columns": [],
        "immutable_columns": [],
        "reference_rows_mutable": False,
        "dp_postprocess": False,
        "external_constraints_path": None,
        "solver": "auto",
        "write_stage_artifacts": False,
        "write_verification_artifacts": False,
        "mip_rel_gap": 0.0,
        "max_scope_rows": 2000000,
        "max_instances": 5000000,
        "max_component_cells": 20000,  # Largest component still requiring joint optimization after reduction.
        "max_message_entries": 10000,
        "max_elimination_combinations": 1000000,
        "max_prefix_states": 5000,
        "enable_prefix_sum": True,
        "elimination_timeout_seconds": 10,
        "solver_timeout_seconds": 172800,
        "max_expansions": 2,
        "timeout_seconds": 172800,
        "binding_timeout_seconds": 300,
        # Default candidate steps: numeric values in CSV units, datetime in seconds.
        # The Analysis representation remains millionths and UTC microseconds.
        "numeric_precision": "1",
        "datetime_precision": "1",
        "numeric_scale_floor": 1e-09,
        "datetime_scale_floor": 1e-06,
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": 0.0,
        "density_bins": 32,
        "density_smoothing": 1.0,
        "density_precision": 10000,
        "interior_candidates": 0,
        "base_weights": {},
        "field_scales": {},
        "domains": {}
    },
    "operators": [],
    "evaluation": {
        "object": "new_rows",
        "required_metrics": [
            "shape"
        ],
        "columns": [],
        "table_aggregation": "equal_columns"
    },
    "evolution": {
        "max_iters": 2,
        "patience": 2,
        "min_delta": 0,
        "candidate_count": 1,
        "quality_tolerance": 1e-09,
        "metric_aggregation": {
            "method": "fixed_bounds_weighted_sum",
            "metrics": {
                "shape": {
                    "lower": 0,
                    "upper": 1,
                    "weight": 1,
                    "direction": "maximize"
                }
            }
        }
    }
}
