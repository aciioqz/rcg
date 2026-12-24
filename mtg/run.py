"""CLI entry and public stage dispatch for the MTG pipeline."""
from __future__ import annotations

import argparse

from .orchestrator import STAGES, MTGOrchestrator
from .utils.core import PipelineError, write_json
from .utils.run_logging import activate_run_log


def analysis(orchestrator):
    """Run Analysis with the shared orchestrator state."""
    from .analysis import run_analysis_module

    result = run_analysis_module(orchestrator)
    orchestrator.manifest["discovery_query_counts"] = result["query_counts"]
    orchestrator.manifest["constraint_counts"] = {
        "candidates": len(result["candidates"]),
        "accepted": len(result["accepted"]),
        "held": len(result["constraints"]) - len(result["accepted"]),
    }
    return result


def synthesis(orchestrator):
    """Run Synthesis with the Analysis-prepared metadata and train view."""
    from .synthesis import run_synthesis_module

    return run_synthesis_module(
        orchestrator.config,
        orchestrator.dataset_dir,
        orchestrator.views["train"],
        orchestrator.metadata,
        orchestrator.artifacts,
    )


def run(orchestrator):
    """Run the retained Analysis or Synthesis stage."""
    with activate_run_log(orchestrator.log):
        orchestrator.log.event(
            "INFO", "RUN_START", dataset=orchestrator.dataset,
            stage=orchestrator.stage)
        try:
            with orchestrator.log.step("prepare_inputs"):
                orchestrator.prepare_inputs()
            with orchestrator.log.step("analysis"):
                analysis_result = analysis(orchestrator)

            if orchestrator.stage == "analysis":
                audit_ok = analysis_result["audit"]["feasible"]
                orchestrator.manifest["status"] = (
                    "partial_results"
                    if orchestrator.manifest["diagnostics"] or not audit_ok
                    else "success"
                )
                return orchestrator.manifest

            if orchestrator.stage == "synthesis":
                with orchestrator.log.step("synthesis"):
                    synthesis(orchestrator)
                orchestrator.manifest["status"] = "success"
                return orchestrator.manifest

        except PipelineError as exc:
            orchestrator.log.exception(exc, status=exc.status, code=exc.code)
            orchestrator.manifest.update(exc.as_dict())
            return orchestrator.manifest
        except Exception as exc:
            orchestrator.log.exception(
                exc, status="internal_error", code="unhandled_exception")
            orchestrator.manifest.update(
                status="internal_error",
                code="unhandled_exception",
                message=f"{type(exc).__name__}: {exc}",
            )
            return orchestrator.manifest
        finally:
            orchestrator.manifest["output_paths"] = (
                orchestrator.artifacts.directories())
            orchestrator.manifest["manifest_path"] = str(
                orchestrator.artifacts.path("run_manifest.json"))
            write_json(
                orchestrator.artifacts.path("run_manifest.json"),
                orchestrator.manifest,
            )
            orchestrator.log.event(
                "INFO", "RUN_END", dataset=orchestrator.dataset,
                stage=orchestrator.stage,
                status=orchestrator.manifest["status"],
            )


def execute(dataset, stage="analysis", *, data_root=None, output_root=None):
    """Run Analysis or Synthesis using the shared input preparation."""
    return run(MTGOrchestrator(dataset, stage, data_root, output_root))


def main():
    parser = argparse.ArgumentParser(description="MTG: Analysis and Synthesis")
    parser.add_argument(
        "--dataset", required=True,
        help="Folder name under config.DATA_ROOT")
    parser.add_argument(
        "--stage", choices=STAGES, default="analysis",
        help="Run Analysis or stop after Synthesis")
    args = parser.parse_args()

    announced_log = None
    try:
        orchestrator = MTGOrchestrator(args.dataset, args.stage)
        announced_log = str(orchestrator.log.path)
        print(f"log: {announced_log}", flush=True)
        result = run(orchestrator)
    except PipelineError as exc:
        result = exc.as_dict()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        result = {"status": "input_error", "message": str(exc)}

    print(result["status"])
    if result.get("message"):
        print(result["message"])
    if result.get("manifest_path"):
        print(result["manifest_path"])
    if result.get("log_path") and result["log_path"] != announced_log:
        print(result["log_path"])
    raise SystemExit(0 if result["status"] == "success" else 2)


if __name__ == "__main__":
    main()
