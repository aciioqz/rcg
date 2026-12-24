"""Generation adapters and the explicit pre-generated CSV replay boundary."""
from dataclasses import dataclass
from pathlib import Path

from .utils.core import PipelineError, require, write_json
from .utils.data import read_csv_table
from .utils.export import compose_database, export_tables
from .utils.run_logging import log_step


@dataclass
class GenerationResult:
    tables: dict
    reference_boundary: dict
    actual_row_counts: dict
    key_maps: dict
    provenance: dict
    backend_version: str


class GeneratorAdapter:
    def capabilities(self):
        raise NotImplementedError

    def fit(self, train_db, metadata):
        raise NotImplementedError

    def resolve_sizes(self, request):
        policy = request.get("size_policy")
        require(policy in {"backend_default", "explicit"}, "row_counts", "Choose size_policy")
        if policy == "backend_default":
            require(self.capabilities().get("default_sizes"), "row_counts",
                    "Backend has no default size")
            return None
        counts = request.get("requested_rows")
        require(isinstance(counts, dict) and set(counts) == set(request["target_tables"]),
                "row_counts", "Provide requested_rows for every target")
        require(all(type(n) is int and n >= 0 for n in counts.values()),
                "row_counts", "Counts must be nonnegative integers")
        return counts

    def generate(self, request):
        raise NotImplementedError


class ClavaDDPMAdapter(GeneratorAdapter):
    """Capability declaration only; the normalized-data bridge is not implemented."""

    def __init__(self, repository=None):
        self.repository = repository

    def capabilities(self):
        return {
            "backend": "clavaddpm", "adapter_ready": False,
            "native_full_generation": True,
            "native_size_policy": "root_sample_scale_child_group_sampling",
            "partial": False, "fixed_parent": False,
            "explicit_per_table_sizes": False, "column_conditions": False,
            "group_resampling": False, "cyclic_schema": False,
            "default_sizes": False, "feedback_consumed": False,
            "evidence": "complex_pipeline.py:clava_training/clava_synthesizing; relation_order traversal",
            "capability_note": "False means not exposed by this adapter, not impossible in the model",
        }

    def fit(self, train_db, metadata):
        raise PipelineError("backend_not_supported", "C-03",
                            "ClavaDDPM normalized metadata/training bridge is not implemented")

    def generate(self, request):
        raise PipelineError("backend_not_supported", "C-03",
                            "No verified ClavaDDPM generation bridge")


class ProvidedCSVAdapter(GeneratorAdapter):
    """Replay pre-generated candidate CSVs; this adapter does not train or synthesize."""

    def __init__(self, batches, null_values):
        self.batches = batches
        self.null_values = null_values
        self.metadata = None

    def capabilities(self):
        return {
            "backend": "provided_csv", "adapter_ready": True,
            "default_sizes": True, "training": False, "generation": False,
            "partial": True, "fixed_parent": True,
            "column_conditions": False, "group_resampling": False,
            "cyclic_schema": True, "feedback_consumed": False,
        }

    def fit(self, train_db, metadata):
        self.metadata = metadata

    def generate(self, request):
        require(not request.get("conditions"), "C-03",
                "Replay cannot enforce generation conditions", "backend_not_supported")
        if self.metadata is None:
            raise PipelineError("input_error", "adapter_state", "Call fit before generate")
        index = request["candidate_index"]
        require(0 <= index < len(self.batches), "candidate_budget",
                "No more supplied candidates", "partial_results")
        files = self.batches[index]
        require(set(files) == set(request["target_tables"]), "candidate_tables",
                "Candidate tables differ from targets")
        tables = {}
        for table, path in files.items():
            rows, cols = read_csv_table(
                path, self.metadata["tables"][table]["columns"],
                namespace=f"generated:{index}", table=table,
                null_values=self.null_values)
            require(set(cols) == set(self.metadata["tables"][table]["columns"]),
                    "candidate_columns", table)
            tables[table] = rows
        expected = self.resolve_sizes(request)
        counts = {table: len(rows) for table, rows in tables.items()}
        require(expected is None or expected == counts, "row_counts",
                "Provided sizes differ from requested_rows", "generation_failed")
        return GenerationResult(
            tables=tables,
            reference_boundary={"policy": request.get("reference_snapshot_policy")},
            actual_row_counts=counts,
            key_maps={},
            provenance={"source": "pre_generated_csv", "files": files,
                        "training_performed": False, "feedback_consumed": False,
                        "key_maps_status": "not_supplied"},
            backend_version="provided-csv-2",
        )


def configured_adapter(config, dataset_dir):
    generator = config.get("generator", {})
    if generator.get("name") == "provided_csv":
        batches = [
            {table: str((dataset_dir / relative).resolve())
             for table, relative in files.items()}
            for files in generator.get("candidate_files", [])
        ]
        return ProvidedCSVAdapter(batches, config["csv_null_values"])
    require(generator.get("name") == "clavaddpm", "generator",
            f"Unsupported generator: {generator.get('name')}", "backend_not_supported")
    return ClavaDDPMAdapter(generator.get("repository"))


def generation_request(config, candidate_index=0, feedback=None, iteration=0, trial=0):
    return {
        **config.get("generator", {}),
        "target_tables": config["target_tables"],
        "generation_mode": config["generation_mode"],
        "reference_snapshot_policy": config.get("reference_snapshot_policy"),
        "candidate_index": candidate_index, "iteration": iteration, "trial": trial,
        "feedback": feedback or {},
    }


def _validate_disjoint_output_dir(files, directory):
    require(all(not Path(path).resolve().is_relative_to(directory)
                for path in (files or {}).values()),
            "synthesis_output_path",
            "Synthetic input CSVs must be outside the Synthesis D0 output directory",
            "input_error")


def run_synthesis_module(config, dataset_dir, train, metadata, artifacts, candidate_index=0,
                         *, source_files=None):
    """Produce one auditable D0 for a stage that stops after Synthesis."""
    directory = artifacts.path("D0").resolve()
    with log_step("synthesis.initialize_adapter"):
        adapter = (ProvidedCSVAdapter([source_files], config["csv_null_values"])
                   if source_files is not None else configured_adapter(config, dataset_dir))
        if isinstance(adapter, ProvidedCSVAdapter) and 0 <= candidate_index < len(adapter.batches):
            _validate_disjoint_output_dir(adapter.batches[candidate_index], directory)
        write_json(artifacts.path("backend_capabilities.json"), adapter.capabilities())
        adapter.fit(train, metadata)
    with log_step("synthesis.generate_candidate"):
        generated = adapter.generate(generation_request(config, candidate_index))
        _validate_disjoint_output_dir(generated.provenance.get("files"), directory)
        d0 = compose_database(generated.tables, train, metadata, config, copy_generated=False)
        export_tables(d0, metadata, directory, overwrite=True,
                      null_values=config["csv_null_values"])
    return {"adapter": adapter, "generation": generated, "D0": d0}
