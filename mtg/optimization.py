"""Execute O1–O9; stage errors propagate directly to the caller."""
from collections import defaultdict

from .utils.core import PipelineError
from .utils.optimization.initialization import initialize_optimization
from .utils.optimization.static import build_static_dependency_graphs
from .utils.optimization.detection import detect_violations
from .utils.optimization.components import build_repair_components
from .utils.optimization.objective import prepare_objective
from .utils.optimization.messages import build_conditional_messages
from .utils.optimization.selection import select_boundary_assignment
from .utils.optimization.traceback import traceback_repair, unchanged_repair
from .utils.optimization.verification import OptimizationResult, verify_and_commit


def run_optimization_module(dataset, *, paths=None, d0_dir=None) -> OptimizationResult:
    """Return a fully audited repair, including O3's no-edit shortcut."""
    # 1. O1: Load upstream artifacts and initialize snapshots, permissions and indices.
    print("[Optimization][O1] Start", flush=True)
    context = initialize_optimization(dataset, paths=paths, d0_dir=d0_dir)
    print("[Optimization][O1] End", flush=True)
    # 2. O2: Compile constraint placement and build the table and column DAGs.
    print("[Optimization][O2] Start", flush=True)
    static_plan = build_static_dependency_graphs(context)
    print("[Optimization][O2] End", flush=True)
    # 3. O3: Instantiate all accepted constraints and locate violated cell seeds.
    print("[Optimization][O3] Start", flush=True)
    detection = detect_violations(context, static_plan)
    print("[Optimization][O3] End", flush=True)
    if detection.violated_instance_ids:
        # 4. O4: Expand the repair closure, bind the cell DAG and partition components.
        print("[Optimization][O4] Start", flush=True)
        components = build_repair_components(context, detection)
        print("[Optimization][O4] End", flush=True)
        # 5–7. O5–O7 with per-component independent monotonic candidate expansion on infeasible_candidate_domain.
        max_expansions = int(context.config["repair"].get("max_expansions", 0))
        expand_cells = None
        comp_expansions = defaultdict(int)
        expansion_round = 0
        previous_domains = None
        solved_component_cache = {}
        while True:
            try:
                print(f"[Optimization][O5] Start (expansion_round={expansion_round})", flush=True)
                objective = prepare_objective(
                    context, components,
                    expansion_round=expansion_round,
                    expand_cells=expand_cells,
                    previous_domains=previous_domains,
                )
                previous_domains = objective.domains
                print("[Optimization][O5] End", flush=True)
                print("[Optimization][O6] Start", flush=True)
                messages = build_conditional_messages(context, objective)
                print("[Optimization][O6] End", flush=True)
                print("[Optimization][O7] Start", flush=True)
                solution = select_boundary_assignment(context, messages, cached_solutions=solved_component_cache)
                print("[Optimization][O7] End", flush=True)
                break
            except PipelineError as exc:
                if exc.status != "infeasible_candidate_domain" or exc.code == "fixed_boundary_conflict":
                    raise
                if exc.code == "optimization_empty_domain":
                    failed = next(c for c in components.components if exc.cell in c.mutable_cells)
                    cid, expand_cells = failed.component_id, failed.mutable_cells
                    previous_domains = {
                        cell: exc.domains[cell] for c in components.components
                        if c is failed or c.mutable_cells <= exc.domains.keys()
                        for cell in c.mutable_cells if cell in exc.domains
                    }
                else:
                    cid, expand_cells = exc.component_id, exc.failed_cells
                if comp_expansions[cid] >= max_expansions:
                    raise
                comp_expansions[cid] += 1
                expansion_round = comp_expansions[cid]
                context.budget.counters["expansions"] += 1
                print(f"[Optimization][Expand] Retrying component={cid} "
                      f"({comp_expansions[cid]}/{max_expansions}) for {len(expand_cells)} cells", flush=True)
        # 8. O8: Recover consistent assignments, apply authorized edits and save the version.
        print("[Optimization][O8] Start", flush=True)
        repair = traceback_repair(context, solution)
        print("[Optimization][O8] End", flush=True)
    else:
        # 8. O8: Build an unchanged repair plan without solving or creating a version.
        print("[Optimization][O8] Start", flush=True)
        repair = unchanged_repair(context, detection)
        print("[Optimization][O8] End", flush=True)
    # 9. O9: Audit the complete candidate, replay edits and atomically publish the result.
    print("[Optimization][O9] Start", flush=True)
    result = verify_and_commit(context, repair)
    print(f"[Optimization][O9] End (status={result.status})", flush=True)
    return result
