# Relational Constraints Generation (Anonymous Artifact)

This repository contains the core implementation of the relational database synthesis, constraint discovery, optimization (repair), and evolution pipeline.

## Repository Structure

```text
.
├── config.py               # Default pipeline configuration and paths
├── config.template.json    # Dataset-level config.json template
├── main.py                 # Standalone evolution/evaluation entrypoint
├── runner.py               # Unified multi-stage pipeline runner
├── pyproject.toml          # Package metadata and optional dependencies
├── mtg/                    # Core pipeline implementation
│   ├── analysis.py         # Constraint analysis and validation
│   ├── analysis_discovery.py
│   ├── analysis_pipeline.py
│   ├── synthesis.py        # Synthesis adapter and dataset export
│   ├── optimization.py     # Constraint-preserving repair and audit
│   ├── evolution.py        # Candidate evaluation and selection
│   ├── orchestrator.py     # Stage orchestration and artifact management
│   ├── run.py              # CLI entrypoint for analysis / synthesis
│   └── utils/              # Core, discovery, optimization, and evolution utilities
└── utils/
    └── generate_config.py  # Helper to generate dataset config.json from metadata.json
```

## Installation

Python 3.9+ is required. Install the package with the required optional dependency groups:

```bash
python3 -m pip install -e '.[llm,optimization]'
```

Optional extras:
- `llm`: OpenAI-compatible client for LLM-assisted constraint discovery
- `optimization`: `z3-solver`, `scipy`, `numpy` for constraint repair
- `cpsat`: `ortools` for CP-SAT solver support
- `utility`: `autogluon.tabular` for downstream utility evaluation

## Environment Variables (for LLM-based Analysis)

The Analysis stage calls an OpenAI-compatible API endpoint configured via environment variables:

```bash
export LLM_MODEL="<model-name>"
export OPENROUTER_BASE_URL="https://openrouter.ai/api/v1"
export OPENROUTER_API_KEY="<your-api-key>"
```

## Dataset Layout

Each dataset directory is expected to follow this layout:

```text
data/<dataset>/
├── config.json             # Auto-generated from metadata.json if missing
├── metadata.json           # Table schemas, column types, primary/foreign keys
├── train/<table>.csv
├── test/<table>.csv
└── constraints/            # Optional user constraints and SQL workload
    ├── user_constraints.txt
    └── workload/
        ├── <query>.sql
        └── fre.csv
```

You can generate a default `config.json` from `metadata.json` via:

```bash
python3 -m utils.generate_config /path/to/dataset
```

## Usage

### 1. Unified Pipeline Runner (`runner.py`)

Create a JSON runner config specifying `dataset`, `data_dir`, `generated_dir`, `workspace_dir`, and `stages`, then run:

```bash
python3 runner.py --config /path/to/run_config.json
python3 runner.py --config /path/to/run_config.json --stages analysis
python3 runner.py --config /path/to/run_config.json --stages synthesis optimization evolution
```

### 2. Standalone Analysis / Synthesis CLI (`mtg.run`)

```bash
python3 -m mtg.run --dataset <dataset_name> --stage analysis
python3 -m mtg.run --dataset <dataset_name> --stage synthesis
```

### 3. Standalone Evaluation (`main.py`)

Edit `INPUT_PATH` in `main.py` to point to a dataset or repaired output directory, then run:

```bash
python3 main.py
```
