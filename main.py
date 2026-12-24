"""Evaluate an existing dataset version; edit INPUT_PATH and the fixed protocol below."""
import sys

from config import OUTPUT_ROOT, DATA_ROOT
from mtg.evolution import EvolutionRequest, run_evolution_module
from mtg.utils.core import PipelineError
from mtg.utils.evolution.evaluation import EvaluationProtocol
from mtg.utils.evolution.inputs import load_evolution_candidate
from mtg.utils.evolution.utility.column_completion import main


# Select a published Optimization version or a directly evaluated dataset.
# INPUT_PATH = OUTPUT_ROOT / "trade" / "optimization" / "v1"
# INPUT_PATH = OUTPUT_ROOT / "trade" / "synthesis" / "D0"
# INPUT_PATH = DATA_ROOT / "trade"
INPUT_PATH = DATA_ROOT / "trade" / "train"

EVALUATION_PROTOCOL = EvaluationProtocol(
    weights=(("shapes", 1.0), ("trends", 1.0), ("relations", 1.0)),
    bins=4,
    improvement_tolerance=1e-9,
)


def evolution() -> int:
    """Load the selected input and execute E1–E4 without generating a new repair."""
    try:
        candidate = load_evolution_candidate(INPUT_PATH)
        result = run_evolution_module(EvolutionRequest(
            optimization_results=(candidate,),
            protocol=EVALUATION_PROTOCOL,
            round_id="1",
        ))
    except PipelineError as exc:
        print(f"Evolution stopped [{exc.status}/{exc.code}]: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Evolution could not save reports: {exc}", file=sys.stderr)
        return 1
    print(f"Input: {INPUT_PATH}")
    print(f"Status: {result.status}; selection: {result.selection.status}")
    for directory in result.output_paths:
        print(f"Reports: {directory}")
    for evaluation in result.evaluation_report.candidates:
        print(f"Candidate {evaluation.candidate_id}: {evaluation.status}; feasible={evaluation.feasible}")
        for name, metric in evaluation.metrics.items():
            print(f"{name}: {metric['score']} ({metric['status']})")
        for diagnostic in evaluation.diagnostics:
            if diagnostic["code"] == "direct_dataset":
                print(f"Constraint scope: {diagnostic['constraint_scope']} "
                      f"({diagnostic['accepted_business_rules']} accepted business rules)")
            elif diagnostic["code"] == "independent_audit":
                violated = sum(bool(report["violated_row_ids"] or report.get("violated_group_ids"))
                               for report in diagnostic["audit"]["reports"].values())
                print(f"Violated constraints: {violated}")
            elif "message" in diagnostic:
                print(f"{diagnostic['code']}: {diagnostic['message']}", file=sys.stderr)
    if result.selection.best is not None:
        print(f"Best quality score: {result.selection.best.score:.6f}")
    else:
        print("No feasible best selected; see the evaluation report.")
    print(f"Next profiles: {result.next_profiles.status}")
    return 0 if result.status == "evaluated" else 1



if __name__ == "__main__":
    sys.exit(evolution())
