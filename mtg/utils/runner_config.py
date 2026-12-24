"""Dataset execution configuration, independent of the shell working directory."""
from dataclasses import dataclass
from pathlib import Path

from .core import read_json, require
from .paths import DatasetPaths, dataset_directory

STAGES = ("analysis", "synthesis", "optimization", "evolution")


def selected_stages(stages):
    require(isinstance(stages, (list, tuple)) and stages
            and all(isinstance(stage, str) and stage in STAGES for stage in stages),
            "runner_stages", f"stages must be a nonempty list drawn from {STAGES}", "input_error")
    require(list(stages) == [stage for stage in STAGES if stage in stages],
            "runner_stages", "stages must follow pipeline order without duplicates", "input_error")
    return tuple(stages)


@dataclass(frozen=True)
class RunnerConfig:
    path: Path
    paths: DatasetPaths
    stages: tuple
    generated_files: object

    def as_dict(self):
        return {"config_path": str(self.path), "dataset": self.paths.dataset,
                "data_dir": str(self.paths.data_dir),
                "generated_dir": str(self.paths.generated_dir),
                "workspace_dir": str(self.paths.workspace_dir),
                "stages": list(self.stages),
                "generated_files": self.generated_files}


def load_runner_config(config_path):
    """Resolve relative directories against the JSON file, never against cwd."""
    path = Path(config_path).expanduser().resolve()
    raw = read_json(path)
    keys = {"dataset", "data_dir", "generated_dir", "workspace_dir", "stages", "generated_files"}
    require(isinstance(raw, dict) and not set(raw) - keys,
            "runner_config", f"Runner config must be an object with keys from {sorted(keys)}", "input_error")
    directories = {}
    for name in ("data_dir", "generated_dir", "workspace_dir"):
        value = raw.get(name)
        require(isinstance(value, str) and value.strip(),
                "runner_config", f"{name} must be a nonempty path", "input_error")
        directories[name] = (path.parent / Path(value).expanduser()).resolve()
    dataset = raw.get("dataset")
    dataset_directory(dataset, directory=directories["data_dir"])
    files = raw.get("generated_files")
    require(files is None or isinstance(files, dict) and files
            and all(isinstance(table, str) and table.isidentifier()
                    and isinstance(value, str) and value.strip() for table, value in files.items()),
            "generated_files", "generated_files must map table names to CSV paths", "input_error")
    resolved_files = (None if files is None else {
        table: str((directories["generated_dir"] / Path(value).expanduser()).resolve())
        for table, value in files.items()})
    return RunnerConfig(path, DatasetPaths(dataset, **directories),
                        selected_stages(raw.get("stages", STAGES)), resolved_files)
