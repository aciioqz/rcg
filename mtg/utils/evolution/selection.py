"""E2: compare fixed quality scores and retain the best verified snapshot."""
from dataclasses import dataclass
from typing import Optional

from ..core import require
from .evaluation import freeze


@dataclass(frozen=True)
class BestState:
    candidate_id: str
    candidate_digest: str
    db: object
    score: float
    metrics: object
    protocol_digest: str
    input_identity: object
    edit_log: tuple
    objective_value: object
    context: object
    source_version: str


@dataclass(frozen=True)
class SelectionResult:
    status: str
    best: Optional[BestState]
    improved: bool
    improvement: Optional[float]
    candidate_scores: object
    diagnostics: tuple


def _score(candidate, protocol):
    """Use only protocol weights and fixed [0, 1] metric scores."""
    weighted, total = 0.0, 0.0
    for name, weight in protocol.weights:
        metric = candidate.metrics[name]
        if metric["status"] == "not_applicable":
            continue
        require(metric["status"] == "ok" and metric["score"] is not None,
                "evolution_incomplete_metrics", "Required metrics are incomplete", "blocked_input")
        weighted += weight * metric["score"]
        total += weight
    require(total > 0, "evolution_incomplete_metrics", "No applicable quality metric", "blocked_input")
    return weighted / total


def _best(candidate, score, report):
    return BestState(candidate.candidate_id, candidate.candidate_digest,
                     candidate.db, score, candidate.metrics, report.protocol_digest,
                     report.input_identity, candidate.edit_log,
                     candidate.objective_value, candidate.context, candidate.source_version)


def select_best_candidate(report, previous_best=None) -> SelectionResult:
    """Replace the historical best only when improvement exceeds tolerance."""
    if previous_best is not None:
        require(previous_best.protocol_digest == report.protocol_digest
                and previous_best.input_identity == report.input_identity,
                "evolution_best_identity", "Historical best belongs to another input/protocol", "blocked_input")
    previous = report.previous_best
    require(previous_best is None or previous is not None and previous.status == "evaluated" and previous.feasible,
            "evolution_best_evaluation", "Historical best must be evaluated under the same protocol", "blocked_input")
    historical = _best(previous, _score(previous, report.protocol), report) if previous is not None else None
    best = historical
    previous_score = historical.score if historical is not None else None
    scores = {}
    # Digest ordering gives deterministic ties independently of submission order.
    for candidate in sorted(report.candidates, key=lambda c: (c.candidate_digest, c.candidate_id)):
        if candidate.status != "evaluated" or not candidate.feasible:
            continue
        score = _score(candidate, report.protocol)
        scores[candidate.candidate_id] = score
        if best is None or score > best.score:
            best = _best(candidate, score, report)
    if historical is not None and best.score <= historical.score + report.protocol.improvement_tolerance:
        best = historical
    improved = best is not None and (previous_score is None
                                    or best.score > previous_score + report.protocol.improvement_tolerance)
    status = ("no_feasible_candidate" if any(candidate.status == "evaluated" for candidate in report.candidates)
              else "no_evaluable_candidate") if best is None else (
                  "selected" if improved else "retained_previous_best")
    return SelectionResult(status, best, improved,
                           best.score - previous_score if previous_score is not None else None,
                           freeze(scores), report.diagnostics)
