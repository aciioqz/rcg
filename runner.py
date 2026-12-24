"""Run configured MTG stages using existing synthetic CSVs as generation input."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time

import config as settings
from mtg.evolution import EvolutionRequest, run_evolution_module
from mtg.optimization import run_optimization_module
from mtg.orchestrator import MTGOrchestrator
from mtg.run import analysis
from mtg.synthesis import run_synthesis_module
from mtg.utils.core import digest, require, write_json
from mtg.utils.data import table_csv_paths
from mtg.utils.evolution.inputs import load_evolution_candidate
from mtg.utils.run_logging import activate_run_log
from mtg.utils.runner_config import STAGES, load_runner_config, selected_stages
from utils.generate_config import generate_config


def _source_files(config, targets):
    files = config.generated_files
    if files is None:
        files = {table: str(path) for table, path in table_csv_paths(
            config.paths.generated_dir, targets, strict=False).items()}
    require(set(files) == set(targets), "generated_files",
            "generated_files must cover exactly target_tables", "input_error")
    require(all(Path(path).is_file() for path in files.values()), "generated_files",
            f"Synthetic CSVs are missing: {files}", "input_error")
    return files


def execute(config_path, *, stages=None):
    """Run stages in order using fixed Analysis and D0 artifact paths."""
    config = load_runner_config(config_path)
    stages = config.stages if stages is None else selected_stages(stages)
    paths = config.paths
    orchestrator = MTGOrchestrator(paths.dataset, "analysis", paths=paths)
    artifacts, log, manifest = orchestrator.artifacts, orchestrator.log, orchestrator.manifest
    manifest.update(stage="pipeline", stages=list(stages), stage_results={},
                    runner_config=config.as_dict(), runner_config_digest=digest(config.as_dict()))
    d0_dir = paths.generated_dir
    optimization_result = None
    print(f"log: {log.path}", flush=True)

    with activate_run_log(log):
        log.event("INFO", "RUN_START", dataset=paths.dataset, stages=list(stages))
        with log.step("prepare_dataset_config"):
            dataset_config = paths.data_dir / "config.json"
            if not dataset_config.exists() or not dataset_config.read_text(encoding="utf-8").strip():
                generate_config(paths.data_dir)
        if "analysis" in stages or "synthesis" in stages:
            with log.step("prepare_inputs"):
                dp_default = (
                    settings.DEFAULTS.get("discovery", {}).get("mode") == "dp_postprocess"
                    or bool(settings.DEFAULTS.get("repair", {}).get("dp_postprocess", False))
                )
                orchestrator.prepare_inputs(dp_mode=dp_default)
        if "synthesis" in stages:
            with log.step("validate_generated_inputs"):
                files = _source_files(config, orchestrator.config["target_tables"])
                manifest.setdefault("input_fingerprints", {}).update({
                    path: digest(Path(path).read_text(encoding="utf-8")) for path in files.values()})
        for current_stage in stages:
            stage_start_at = datetime.now()
            stage_start_perf = time.perf_counter()
            start_text = stage_start_at.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            print(f"[MTG][{current_stage}] Start | start_time={start_text}", flush=True)
            try:
                with log.step(current_stage):
                    if current_stage == "analysis":
                        result = analysis(orchestrator)
                        manifest["stage_results"][current_stage] = {
                            "status": "partial_results" if manifest["diagnostics"] else "success",
                            "constraints_path": str(artifacts.path("constraints.ir.json"))}
                        require(result["audit"]["feasible"], "analysis_audit",
                                "Analysis TRAIN audit is infeasible; inspect validation.json", "partial_results")
                    elif current_stage == "synthesis":
                        result = run_synthesis_module(
                            orchestrator.config, orchestrator.dataset_dir, orchestrator.views.get("train", {}),
                            orchestrator.metadata, artifacts, source_files=files)
                        d0_dir = artifacts.path("D0")
                        manifest["stage_results"][current_stage] = {
                            "status": "success", "backend": "provided_csv", "source_files": files,
                            "D0": str(d0_dir), "row_counts": result["generation"].actual_row_counts}
                    elif current_stage == "optimization":
                        optimization_result = run_optimization_module(
                            paths.dataset, paths=paths, d0_dir=d0_dir)
                        result = optimization_result
                        manifest["stage_results"][current_stage] = {
                            "status": result.status, "output_version": result.output_version,
                            "output_path": str(result.output_path) if result.output_path else None,
                            "data_source": str(result.output_path / "repaired" if result.output_path else d0_dir),
                            "edit_count": len(result.edit_log)}
                        require(result.status in {"verified_optimal", "verified_feasible"},
                                "optimization_failed", f"Optimization stopped: {result.status}", result.status)
                    else:
                        candidate = optimization_result
                        if candidate is None:
                            candidate = load_evolution_candidate(d0_dir, paths=paths)
                        result = run_evolution_module(
                            EvolutionRequest(optimization_results=(candidate,)), workspace_dir=paths.workspace_dir)
                        manifest["stage_results"][current_stage] = {
                            "status": result.status, "selection": result.selection.status,
                            "score": result.selection.best.score if result.selection.best else None,
                            "output_paths": [str(path) for path in result.output_paths],
                            "next_profiles_status": result.next_profiles.status}
                        require(result.status == "evaluated" and result.selection.best is not None,
                                "evolution_failed", f"Evolution stopped: {result.selection.status}", "partial_results")
            finally:
                stage_end_at = datetime.now()
                elapsed = time.perf_counter() - stage_start_perf
                end_text = stage_end_at.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                print(
                    f"[MTG][{current_stage}] End | start_time={start_text} "
                    f"end_time={end_text} elapsed={elapsed:.3f}s",
                    flush=True,
                )
        manifest["status"] = "partial_results" if manifest["diagnostics"] else "success"
        manifest.update(D0=str(d0_dir),
                        output_paths=artifacts.directories(),
                        manifest_path=str(artifacts.path("run_manifest.json")))
        for stage in ("optimization", "evolution"):
            if stage in manifest["stage_results"]:
                manifest["output_paths"][stage] = str(paths.workspace_dir / stage)
        write_json(artifacts.path("run_manifest.json"), manifest)
        log.event("INFO", "RUN_END", dataset=paths.dataset, status=manifest["status"])
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run MTG stages from a dataset execution config")
    parser.add_argument("--config", type=Path, default=settings.PROJECT_ROOT / "mtg_configs" / "demo.json",
                        help="Dataset execution JSON (default: mtg_configs/demo.json)")
    parser.add_argument("--stages", nargs="+", choices=STAGES,
                        help="Override the configured stages, in pipeline order")
    args = parser.parse_args(argv)
    result = execute(args.config, stages=args.stages)
    print(result["status"])
    if result.get("manifest_path"):
        print(f"manifest: {result['manifest_path']}")
    return 0 if result["status"] == "success" else 2


if __name__ == "__main__":
    raise SystemExit(main())
