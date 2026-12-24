"""Dataset routing and fixed stage artifact directories."""
from dataclasses import dataclass
from pathlib import Path

import config as settings
from .core import require


def dataset_directory(dataset, data_root=None, *, directory=None):
    require(isinstance(dataset, str) and dataset not in {"", ".", ".."} and
            all(x.isalnum() or x in "_-" for x in dataset),
            "dataset_name", "Use a dataset name, not a path (letters, digits, _ and -)")
    root = Path(data_root if data_root is not None else settings.DATA_ROOT).resolve()
    path = (Path(directory).expanduser().resolve() if directory is not None
            else (root / dataset).resolve())
    require(directory is not None or path.parent == root,
            "dataset_path", "Dataset must stay inside DATA_ROOT")
    require(path.is_dir(), "dataset_missing", f"Dataset directory not found: {path}")
    return path


def output_directory(dataset, output_root=None):
    root = Path(output_root if output_root is not None else settings.OUTPUT_ROOT).resolve()
    path = (root / dataset).resolve()
    require(path.parent == root, "output_path", "Dataset output must stay inside OUTPUT_ROOT")
    return path


@dataclass(frozen=True)
class DatasetPaths:
    """Explicit input and workspace directories shared by every pipeline stage."""
    dataset: str
    data_dir: Path
    generated_dir: Path
    workspace_dir: Path

    def __post_init__(self):
        for name in ("data_dir", "generated_dir", "workspace_dir"):
            object.__setattr__(self, name, Path(getattr(self, name)).expanduser().resolve())

    @classmethod
    def conventional(cls, dataset, data_root=None, output_root=None):
        workspace = output_directory(dataset, output_root)
        return cls(dataset, dataset_directory(dataset, data_root),
                   workspace / "synthesis" / "D0", workspace)


class RunArtifacts:
    """Route each artifact to its dataset's fixed stage directory."""
    GROUPS = {
        "run_manifest.json": "run",
        "pipeline.log": "run",
        "backend_capabilities.json": "synthesis",
        "D0": "synthesis",
    }

    def __init__(self, dataset, output_root=None, *, workspace_dir=None):
        self.root = (Path(workspace_dir).expanduser().resolve() if workspace_dir is not None
                     else output_directory(dataset, output_root))
        self.path("run_manifest.json").parent.mkdir(parents=True, exist_ok=True)


    def path(self, name):
        return self.root / self.GROUPS.get(name, "analysis") / name

    def directories(self):
        return {group: str(self.root / group)
                for group in ("run", "analysis", "synthesis")
                if (self.root / group).exists()}
