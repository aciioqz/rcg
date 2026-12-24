"""Shared MTG input preparation for public stages."""
from __future__ import annotations

from pathlib import Path

from . import __version__
from .utils.configuration import dataset_workload_files, load_dataset_config
from .utils.core import digest, read_json, require, write_json
from .utils.data import normalize_metadata, require_disjoint_targets
from .utils.join_graph import build_join_graph
from .utils.paths import RunArtifacts
from .utils.run_logging import RunLog


# Executable stages retained while the new repair/evaluation flows are specified.
STAGES = ("analysis", "synthesis")


class MTGOrchestrator:
    """Prepare shared state for Analysis and Synthesis."""

    def __init__(self, dataset, stage, data_root=None, output_root=None, *, paths=None):
        require(stage in STAGES, "stage", f"Unknown stage: {stage}")
        self.dataset = dataset
        self.stage = stage
        self.data_root = data_root
        self.output_root = output_root
        self.paths = paths
        require(paths is None or paths.dataset == dataset,
                "dataset_paths", "Configured paths belong to a different dataset")
        self.artifacts = RunArtifacts(
            dataset, output_root, workspace_dir=paths.workspace_dir if paths else None)
        self.log = RunLog(self.artifacts.path("pipeline.log"))
        self.manifest = {
            "status": "running", "stage": stage, "dataset": dataset,
            "engine_version": __version__, "diagnostics": [],
            "log_path": str(self.log.path)}

    def prepare_inputs(self, *, dp_mode=False):
        """Load offline train/test CSV views and build the join graph (or schema-only in DP mode)."""
        print("prepare_inputs.load_dataset_config")
        self.config, self.dataset_dir = load_dataset_config(
            self.dataset, self.data_root,
            dataset_dir=self.paths.data_dir if self.paths else None)
        disc_dp = self.config.get("discovery", {}).get("mode") == "dp_postprocess"
        rep_dp = bool(self.config.get("repair", {}).get("dp_postprocess", False))
        require(disc_dp == rep_dp or (not dp_mode and not disc_dp and not rep_dp),
                "dp_config_conflict",
                "Conflicting DP settings: discovery.mode='dp_postprocess' and repair.dp_postprocess must agree",
                "input_error")
        if dp_mode or disc_dp or rep_dp:
            config_path = self.dataset_dir / "config.json"
            metadata_path = (self.dataset_dir / self.config["metadata"]).resolve()
            raw_metadata = read_json(metadata_path)
            fingerprints = {
                str(config_path): digest(read_json(config_path)),
                str(metadata_path): digest(raw_metadata),
            }
            self.metadata = raw_metadata
            self.views = {}
            self.join_graph = build_join_graph(self.metadata)
            self.manifest.update(
                input_fingerprints=fingerprints,
                config=self.config,
                data_view_digests={},
                discovery_data_view="none_dp_postprocess",
                evaluation_data_view="none_dp_postprocess",
            )
            write_json(self.artifacts.path("metadata.normalized.json"), self.metadata)
            write_json(self.artifacts.path("join_graph.json"), self.join_graph)
            return

        print("prepare_inputs.resolve_paths")
        table_paths = {
            view: {
                table: str((self.dataset_dir / relative).resolve())
                for table, relative in files.items()
            }
            for view, files in self.config["table_files"].items()
        }
        for view, paths in table_paths.items():
            require(all(Path(path).is_file() for path in paths.values()),
                    "missing_data_split",
                    f"Prepare every metadata table under {self.dataset_dir / view}/")

        print("prepare_inputs.fingerprint_files")
        config_path = self.dataset_dir / "config.json"
        fingerprints = {
            str(config_path): digest(read_json(config_path)),
            **{path: digest(Path(path).read_text(encoding="utf-8"))
               for paths in table_paths.values() for path in paths.values()}}
        constraint_files = dataset_workload_files(self.dataset_dir)
        for path in constraint_files:
            fingerprints[str(path)] = digest(path.read_text(encoding="utf-8"))

        # todo 这地方的代码代码功能过于冗余，train和test不能有交集需要提前处理好，不需要写到这里
        print("prepare_inputs.normalize_train_test")
        raw_metadata = read_json(self.dataset_dir / self.config["metadata"])
        metadata_path = (self.dataset_dir / self.config["metadata"]).resolve()
        fingerprints[str(metadata_path)] = digest(raw_metadata)
        self.metadata, train = normalize_metadata(
            raw_metadata, table_paths["train"], self.config["csv_null_values"], "train")
        test_metadata, test = normalize_metadata(
            raw_metadata, table_paths["test"], self.config["csv_null_values"], "test")
        require(test_metadata == self.metadata, "data_split_schema",
                "train and test must use the same metadata schema")
        self.views = {"train": train, "test": test}

        print("prepare_inputs.validate_split")
        # todo 去掉主键重叠的检测
        # require_disjoint_targets(train, test, self.metadata, self.config["target_tables"])

        print("prepare_inputs.build_join_graph")
        self.join_graph = build_join_graph(self.metadata)

        
        self.manifest.update(input_fingerprints=fingerprints, config=self.config,
                             data_view_digests={name: digest(db) for name, db in self.views.items()},
                             discovery_data_view="train",
                             evaluation_data_view="test")
        
        write_json(self.artifacts.path("metadata.normalized.json"), self.metadata)
        write_json(self.artifacts.path("join_graph.json"), self.join_graph)
