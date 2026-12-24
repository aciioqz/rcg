"""Execute E1–E4; Evolution evaluates repairs without modifying their inputs."""
from dataclasses import dataclass
from pathlib import Path

from .utils.core import require, write_json
from .utils.paths import output_directory
from .utils.evolution.evaluation import EvolutionRequest, EvaluationReport, evaluate_candidates, plain, valid_source_version
from .utils.evolution.selection import SelectionResult, select_best_candidate
from .utils.evolution.feedback import Feedback, build_feedback
from .utils.evolution.profiles import CandidateProfiles, propose_next_profiles


@dataclass(frozen=True)
class EvolutionResult:
    evaluation_report: EvaluationReport
    selection: SelectionResult
    feedback: Feedback
    next_profiles: CandidateProfiles
    output_paths: tuple

    @property
    def best_db(self):
        return self.selection.best.db if self.selection.best is not None else None

    @property
    def status(self):
        return "evaluated" if self.selection.best is not None or any(
            candidate.status == "evaluated" for candidate in self.evaluation_report.candidates) else "no_evaluable_candidate"


def _evaluation_payload(candidate):
    return {"candidate_id": candidate.candidate_id,
            "candidate_digest": candidate.candidate_digest, "status": candidate.status,
            "source_version": candidate.source_version,
            "feasible": candidate.feasible,
            "metrics": plain(candidate.metrics), "diagnostics": plain(candidate.diagnostics),
            "objective_value": plain(candidate.objective_value), "edit_log": plain(candidate.edit_log)}


def _output_paths(report, workspace_dir=None):
    """Bind report directories to input versions under configured OUTPUT_ROOT."""
    versions = [candidate.source_version for candidate in report.candidates]
    if not versions and report.previous_best is not None:
        versions.append(report.previous_best.source_version)
    require(versions and all(valid_source_version(version) for version in versions),
            "evolution_source_version", "Invalid Evolution dataset/version directory", "blocked_input")
    workspace = (Path(workspace_dir).expanduser().resolve() if workspace_dir is not None
                 else output_directory(report.context.dataset))
    root = workspace / "evolution"
    ordered = sorted(set(versions), key=lambda version: (1, int(version[1:])) if version.startswith("v") else (0, version))
    return tuple(root / version for version in ordered)


def _save(request, result, directory):
    """Save per-version evaluations and the batch's shared selection/diagnostics."""
    report, selection = result.evaluation_report, result.selection
    write_json(directory / "evaluation.json", {
        "round_id": request.round_id, "protocol_digest": report.protocol_digest,
        "source_version": directory.name,
        "batch_candidate_ids": [candidate.candidate_id for candidate in report.candidates],
        "protocol": {"weights": plain(report.protocol.weights), "utility_id": report.protocol.utility_id,
                     "bins": report.protocol.bins, "improvement_tolerance": report.protocol.improvement_tolerance},
        "input_identity": plain(report.input_identity),
        "candidates": [_evaluation_payload(candidate) for candidate in report.candidates
                       if candidate.source_version == directory.name],
        "baseline": _evaluation_payload(report.baseline) if report.baseline is not None else None,
        "previous_best": _evaluation_payload(report.previous_best) if report.previous_best is not None else None,
        "diagnostics": plain(report.diagnostics),
    })
    write_json(directory / "selection.json", {
        "status": selection.status, "improved": selection.improved,
        "improvement": selection.improvement, "candidate_scores": plain(selection.candidate_scores),
        "best": {"candidate_id": selection.best.candidate_id, "candidate_digest": selection.best.candidate_digest,
                 "source_version": selection.best.source_version,
                 "score": selection.best.score} if selection.best is not None else None,
    })
    write_json(directory / "feedback.json", {
        "status": result.feedback.status, "candidate_digest": result.feedback.candidate_digest,
        "source_version": selection.best.source_version if selection.best is not None else None,
        "diagnostics": plain(result.feedback.diagnostics),
        "column_deviations": plain(result.feedback.column_deviations),
        "global_metrics": plain(result.feedback.global_metrics),
        "pending_items": plain(result.feedback.pending_items),
    })
    write_json(directory / "candidate_profiles.json", {
        "status": result.next_profiles.status, "profiles": plain(result.next_profiles.profiles),
        "diagnostics": plain(result.next_profiles.diagnostics),
    })


def run_evolution_module(request: EvolutionRequest, *, workspace_dir=None) -> EvolutionResult:
    """Evaluate datasets and verified repairs, retain feasible bests and report readiness."""
    # 1. E1: Freeze the protocol, audit inputs and evaluate their quality.
    print("[Evolution][E1] Start", flush=True)
    report = evaluate_candidates(request)
    print("[Evolution][E1] End", flush=True)
    # 2. E2: Select quality under the fixed protocol and retain the historical best.
    print("[Evolution][E2] Start", flush=True)
    selection = select_best_candidate(report, request.previous_best)
    print(f"[Evolution][E2] End (status={selection.status})", flush=True)
    # 3. E3: Locate observed distribution/relationship deviations and edit sources.
    print("[Evolution][E3] Start", flush=True)
    feedback = build_feedback(selection.best, report)
    print(f"[Evolution][E3] End (status={feedback.status})", flush=True)
    # 4. E4: Report the missing feedback interface without inventing profiles.
    print("[Evolution][E4] Start", flush=True)
    profiles = propose_next_profiles(selection.best.context if selection.best is not None else None, feedback)
    print(f"[Evolution][E4] End (status={profiles.status})", flush=True)
    result = EvolutionResult(report, selection, feedback, profiles, _output_paths(report, workspace_dir))
    for directory in result.output_paths:
        _save(request, result, directory)
    return result
