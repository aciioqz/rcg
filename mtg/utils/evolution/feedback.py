"""E3: report observed deviations without manufacturing repair instructions."""
from dataclasses import dataclass

from .evaluation import freeze, plain


FEEDBACK_TODO = {
    "code": "optimization_feedback_interface",
    "status": "todo",
    "message": "Optimization has no feedback/profile/quality-seed/soft-target input. "
               "Feedback transport, weight updates and cross-round repair starts remain undecided.",
}


@dataclass(frozen=True)
class Feedback:
    status: str
    candidate_digest: object
    diagnostics: tuple
    column_deviations: object
    pending_items: tuple
    global_metrics: object


def build_feedback(best_state, report) -> Feedback:
    """Locate statistical deviations at column/pair/FK-group scope."""
    pending = (freeze(FEEDBACK_TODO),)
    if best_state is None:
        return Feedback("no_best", None, (), freeze({}), pending, freeze({}))
    context = best_state.context
    diagnostics, deviations = [], {}
    baseline = {}
    if report.baseline is not None:
        for metric_name, metric in report.baseline.metrics.items():
            for detail in metric.get("details", ()):
                key = (metric_name, detail.get("scope"), tuple(detail.get("columns", ())))
                baseline[key] = detail
    global_metrics = {}
    for metric_name, metric in best_state.metrics.items():
        if metric_name == "utility" and metric["status"] == "ok":
            before = report.baseline.metrics.get("utility", {}) if report.baseline is not None else {}
            before_score = before.get("score")
            global_metrics["utility"] = {"score": metric["score"], "baseline_score": before_score,
                                         "improvement": metric["score"] - before_score if before_score is not None else None,
                                         "attribution": "global_only"}
        for detail in metric.get("details", ()):
            if detail.get("distance", 0) <= 0:
                continue
            columns = tuple(detail.get("columns", ()))
            references = set(columns)
            mutable = sum(f"{cell[0]}.{cell[2]}" in references for cell in context.mutable_cells)
            all_cells = sum(f"{cell[0]}.{cell[2]}" in references for cell in context.cell_registry)
            edits = tuple(edit for edit in best_state.edit_log
                          if f"{edit['table']}.{edit['column']}" in references)
            key = (metric_name, detail.get("scope"), columns)
            before = baseline.get(key, {})
            before_distance = before.get("distance")
            same_method = before.get("kind") == detail.get("kind")
            diagnostics.append(freeze({**plain(detail), "metric": metric_name,
                                       "baseline_distance": before_distance,
                                       "baseline_method": before.get("kind"),
                                       "distance_method_changed": bool(before) and not same_method,
                                       "repair_delta": detail["distance"] - before_distance
                                       if before_distance is not None and same_method else None,
                                       "mutable_cell_count": mutable,
                                       "readonly_cell_count": all_cells - mutable,
                                       "edit_sources": plain(edits),
                                       "attribution": "statistical_scope_only"}))
            if metric_name == "shapes" and len(columns) == 1:
                deviations[columns[0]] = detail["distance"]
    diagnostics.sort(key=lambda d: (-d["distance"], str(d.get("scope", "")), str(d.get("columns", ()))))
    return Feedback("diagnostics_only", best_state.candidate_digest,
                    tuple(diagnostics), freeze(deviations), pending, freeze(global_metrics))
