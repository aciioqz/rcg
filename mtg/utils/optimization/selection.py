"""O7: solve independent residual components and validate the complete repair."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time
from dataclasses import dataclass, replace
from fractions import Fraction

from ..core import PipelineError, require
from ..exact_values import runtime_value
from .factors import ConditionalMessage, factor_cost, origins, recover_strategies, sum_factors, validate_artifact
from .initialization import _freeze
from .messages import validate_message_plan
from .stages import (COMPACT_STAGE_CELL_LIMIT, cell_id, cell_records, cells_sorted, current_value,
                     plain, plain_equal, stream_digest, value_records, write_stage)
from .solving import partition_problem
from .milp_solver import build_solver, warmup_milp_deps
from .z3_solver import FiniteSolver
from .progress import Progress, status


@dataclass(frozen=True)
class BoundarySolution:
    message_plan: object
    component_solutions: tuple
    boundary_assignment: object
    selected_strategies: object
    objective_value: Fraction
    objective_breakdown: object
    changed_cells: int
    feasible: bool
    optimality_proven: bool
    optimality_scope: object
    diagnostics: tuple
    budget_usage: object
    input_versions: object
    upstream_digest: str
    output_digest: str
    stage_artifact: object


def evaluate_assignment(context, plan, assignment):
    objective = plan.objective_plan
    require(set(assignment) == set(plan.remaining_variables), "optimization_boundary_assignment",
            "O7 must assign every residual variable exactly once", "blocked_input")
    compact = len(objective.domains) > COMPACT_STAGE_CELL_LIMIT
    cell_owner = {cell: component.component_id for component in objective.components.components
                  for cell in component.mutable_cells}
    component_costs = defaultdict(Fraction)
    strategies = defaultdict(dict)
    selected, details = {}, []
    for factor in plan.active_factors:
        context.budget.check()
        cost = factor_cost(factor, assignment)
        require(cost is not None, "optimization_boundary_infeasible",
                "Selected residual assignment is infeasible", "blocked_input")
        # partition_problem has established a single owner, even for a message
        # with an empty scope. Its eliminated cell still belongs to that owner.
        if isinstance(factor, ConditionalMessage):
            cid = cell_owner[factor.cell]
            strategy_id = factor.entry(assignment).strategy_id
            selected[factor.factor_id] = strategy_id
            strategies[cid][factor.factor_id] = strategy_id
        else:
            cid = cell_owner[factor.scope[0]]
        component_costs[cid] += cost
        if not compact:
            details.append({"factor_id": factor.factor_id, "original_factor_ids": sorted(origins(factor)),
                            "cost": cost})
    active_cost = sum(component_costs.values(), Fraction(0))
    recovered, chosen = recover_strategies(objective, plan.messages, plan.strategies,
        selected.values(), assignment, context.budget.check)
    complete = {**dict(assignment), **recovered}
    require(set(complete) == set(objective.domains), "optimization_strategy_coverage", "Incomplete recovered closure", "blocked_input")
    original_cost = sum_factors((*objective.unary_factors, *objective.constraint_factors), complete, context.budget.check)
    require(original_cost == active_cost, "optimization_objective_mismatch", "Original and residual costs differ", "blocked_input")
    changed = sum(value != runtime_value(current_value(context, cell), objective.domains[cell].dtype)
                  for cell, value in complete.items())
    components = []
    for component in objective.components.components:
        cid = component.component_id
        components.append({"component_id": cid,
            "assignment": value_records(context, {c: assignment[c] for c in component.mutable_cells if c in assignment}),
            "selected_strategies": strategies[cid], "objective_value": component_costs[cid]})
    breakdown = {"fixed_objective": objective.fixed_objective}
    if compact:
        breakdown.update(active_factor_count=len(plan.active_factors), component_costs=dict(component_costs))
    else:
        breakdown["active_factors"] = details
    return complete, chosen, selected, active_cost + objective.fixed_objective["cost"], changed, components, breakdown


def compact_optimality_scope(scope):
    """Compact summary of optimality_scope for large-closure JSON artifacts."""
    solver = scope.get("solver", {})
    return {
        "compact": True,
        "closure_cell_count": scope.get("closure_cell_count", len(scope.get("closure_cells", ()))),
        "readonly_business_cell_count": scope.get("readonly_business_cell_count", len(scope.get("readonly_business_cells", ()))),
        "domain_version": scope.get("domain_version"),
        "objective_version": scope.get("objective_version"),
        "residual_exact": scope.get("residual_exact"),
        "elimination_complete": scope.get("elimination_complete"),
        "solver": {
            "status": solver.get("status"),
            "optimality_proven": solver.get("optimality_proven"),
            "component_count": len(solver.get("components", ())),
        },
    }


def boundary_payload(context, solution):
    if len(solution.message_plan.objective_plan.domains) > COMPACT_STAGE_CELL_LIMIT:
        assignment_digest = stream_digest(
            f"{cell_id(c)}|{solution.boundary_assignment[c]!r}"
            for c in cells_sorted(solution.boundary_assignment)
        )
        strategy_digest = stream_digest(
            f"{k}|{v}" for k, v in sorted(solution.selected_strategies.items())
        )
        return plain({
            "compact": True,
            "component_count": len(solution.component_solutions),
            "boundary_assignment_count": len(solution.boundary_assignment),
            "selected_strategy_count": len(solution.selected_strategies),
            "assignment_digest": assignment_digest,
            "strategy_digest": strategy_digest,
            "objective_value": solution.objective_value,
            "objective_breakdown": solution.objective_breakdown,
            "changed_cells": solution.changed_cells,
            "feasible": solution.feasible,
            "optimality_proven": solution.optimality_proven,
            "optimality_scope": compact_optimality_scope(solution.optimality_scope),
            "diagnostics": solution.diagnostics,
            "budget_usage": solution.budget_usage,
        })
    return plain({"component_solutions": solution.component_solutions,
        "boundary_assignment": value_records(context, solution.boundary_assignment),
        "selected_strategies": solution.selected_strategies, "objective_value": solution.objective_value,
        "objective_breakdown": solution.objective_breakdown, "changed_cells": solution.changed_cells,
        "feasible": solution.feasible, "optimality_proven": solution.optimality_proven,
        "optimality_scope": solution.optimality_scope, "diagnostics": solution.diagnostics,
        "budget_usage": solution.budget_usage})


def validate_boundary_solution(context, solution):
    validate_message_plan(context, solution.message_plan)
    validate_artifact(solution.stage_artifact, solution.output_digest, "O7")
    require(solution.feasible and solution.upstream_digest == solution.message_plan.output_digest and
            dict(solution.input_versions) == dict(solution.message_plan.input_versions) and
            plain_equal(boundary_payload(context, solution), solution.stage_artifact["payload"]),
            "optimization_boundary_identity", "Invalid O7 object/artifact chain", "blocked_input")
    result = evaluate_assignment(context, solution.message_plan, solution.boundary_assignment)
    require(result[2] == dict(solution.selected_strategies) and result[3] == solution.objective_value and
            result[4] == solution.changed_cells, "optimization_boundary_evidence", "O7 evidence does not match factors", "blocked_input")
    return result


def _component_signature(problem):
    domains = problem.plan.objective_plan.domains
    return (
        cells_sorted(problem.remaining_variables),
        tuple((c, domains[c].runtime_values) for c in cells_sorted(problem.cells)),
        tuple(sorted(f.factor_id for f in problem.active_factors)),
    )


def select_boundary_assignment(context, message_plan, *, cached_solutions=None) -> BoundarySolution:
    inputs, upstream = message_plan.input_versions, message_plan.output_digest
    started = time.monotonic()
    try:
        status(context, f"Validate residual problem: {len(message_plan.remaining_variables)} variables, "
               f"{len(message_plan.active_factors)} active factors; local_limit={context.budget.limits['solver_timeout_seconds']}s", stage="O7")
        with Progress("Validate input plan", 1, "plans", stage="O7") as progress:
            validate_message_plan(context, message_plan)
            progress.update()
        validation_seconds = time.monotonic() - started
        require(context.config["repair"]["solver"] in {"auto", "milp", "cpsat", "z3"},
                "optimization_solver", "Unsupported repair.solver backend", "blocked_input")
        preparation_started = time.monotonic()
        problems = partition_problem(context, message_plan)
        preparation_seconds = time.monotonic() - preparation_started
        if context.config["repair"]["solver"] in {"auto", "milp"}:
            try:
                warmup_milp_deps()
            except PipelineError as exc:
                if exc.code != "optimization_solver_dependency" or context.config["repair"]["solver"] == "milp":
                    raise
        deadline = started + context.budget.limits["solver_timeout_seconds"]
        assignment, records, candidates = {}, [], []
        verbose_components = len(problems) <= 100
        use_threads = (
            len(problems) > 100
            and context.config["repair"]["solver"] in {"auto", "milp"}
        )
        max_workers = min(os.cpu_count() or 4, 8) if use_threads else 1
        status(context, f"Solve {len(problems)} independent components; "
               f"largest_closure={max((len(p.cells) for p in problems), default=0)}"
               f"{f' (workers={max_workers})' if use_threads else ''}", stage="O7")

        def _solve_one(index, problem):
            context.budget.check()
            sig = _component_signature(problem) if cached_solutions is not None else None
            if cached_solutions is not None and problem.component_id in cached_solutions:
                cached_sig, cached_result = cached_solutions[problem.component_id]
                if cached_sig == sig:
                    if verbose_components:
                        status(context, f"Component {index + 1}/{len(problems)} id={problem.component_id} "
                               f"closure={len(problem.cells)} residual={len(problem.remaining_variables)} "
                               f"reused_from_cache=True", stage="O7")
                    return cached_result
            now = time.monotonic()
            available = min(deadline - now, context.budget.remaining_seconds())
            require(available > 0, "optimization_solver_timeout", "O7 local budget exhausted", "budget_exhausted")
            fair_share = available / max(1, len(problems) - index)
            component_deadline = now + min(available, max(600.0, fair_share))
            if verbose_components:
                status(context, f"Component {index + 1}/{len(problems)} id={problem.component_id} "
                       f"closure={len(problem.cells)} residual={len(problem.remaining_variables)} "
                       f"local_budget={component_deadline - now:.3f}s", stage="O7")
            try:
                solver = build_solver(context, problem, component_deadline, verbose=verbose_components)
                result = solver.solve()
                if cached_solutions is not None:
                    cached_solutions[problem.component_id] = (sig, result)
                return result
            except PipelineError as exc:
                entries = sum(len(message_plan.objective_plan.domains[c].runtime_values)
                              for c in problem.remaining_variables)
                status(context, f"Component failed id={problem.component_id} closure={len(problem.cells)} "
                       f"residual={len(problem.remaining_variables)} candidates={entries} "
                       f"elapsed={time.monotonic()-now:.3f}s reason={exc.code}", stage="O7")
                if getattr(exc, "component_id", None) is None:
                    exc.component_id = problem.component_id
                if getattr(exc, "failed_cells", None) is None:
                    exc.failed_cells = frozenset(problem.cells)
                raise

        with Progress("Solve components", len(problems), "components", stage="O7",
                      enabled=not verbose_components) as comp_progress:
            if use_threads:
                results_by_index = [None] * len(problems)
                # Batch submissions in bounded windows so memory stays flat even for 100k+ components.
                window = max_workers * 8
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    for start_idx in range(0, len(problems), window):
                        batch = problems[start_idx:start_idx + window]
                        future_map = {
                            pool.submit(_solve_one, start_idx + offset, prob): (start_idx + offset, prob)
                            for offset, prob in enumerate(batch)
                        }
                        try:
                            for fut in as_completed(future_map):
                                idx, prob = future_map[fut]
                                results_by_index[idx] = fut.result()
                                comp_progress.update(detail=f"id={prob.component_id} residual={len(prob.remaining_variables)}")
                        except Exception:
                            for fut in future_map:
                                fut.cancel()
                            raise
                for problem, (candidate, record) in zip(problems, results_by_index):
                    local_assignment, _, _, _ = candidate
                    require(set(local_assignment) == set(problem.remaining_variables) and all(c not in assignment for c in local_assignment) and
                            record["component_id"] == problem.component_id,
                            "optimization_solver_evidence", "Incomplete or overlapping component solution", "blocked_input")
                    assignment.update(local_assignment)
                    records.append(record)
                    candidates.append(candidate)
            else:
                for index, problem in enumerate(problems):
                    candidate, record = _solve_one(index, problem)
                    local_assignment, _, _, _ = candidate
                    require(set(local_assignment) == set(problem.remaining_variables) and all(c not in assignment for c in local_assignment) and
                            record["component_id"] == problem.component_id,
                            "optimization_solver_evidence", "Incomplete or overlapping component solution", "blocked_input")
                    assignment.update(local_assignment)
                    records.append(record)
                    candidates.append(candidate)
                    comp_progress.update(detail=f"id={problem.component_id} residual={len(problem.remaining_variables)}")
        backends = Counter(r["metrics"]["backend"] for r in records)
        status(context, f"Solved components by backend: {dict(backends)}", stage="O7")
        evidence = {"status": "sat" if all(r["status"] == "sat" for r in records) else "unknown",
                    "optimality_proven": all(r["optimality_proven"] for r in records), "components": records}
        verification_started = time.monotonic()
        with Progress("Verify complete solver assignment", 1, "assignments", stage="O7") as progress:
            complete, _, selected, cost, changed, components, breakdown = evaluate_assignment(context, message_plan, assignment)
            progress.update()
        verified_costs = {c["component_id"]: c["objective_value"] for c in components}
        for problem, candidate in zip(problems, candidates):
            _, reported_cost, reported_changes, ranks = candidate
            local_cost = verified_costs[problem.component_id]
            local_changes = sum(complete[c] != problem.current_values[c] for c in problem.cells)
            local_ranks = tuple(message_plan.objective_plan.domains[c].runtime_values.index(complete[c]) for c in problem.cells)
            require((local_cost, local_changes, local_ranks) == (reported_cost, reported_changes, ranks),
                    "optimization_solver_evidence", "Component objectives disagree with Python factors", "blocked_input")
        require(cost == sum((candidate[1] for candidate in candidates), message_plan.objective_plan.fixed_objective["cost"]) and
                changed == sum(candidate[2] for candidate in candidates), "optimization_solver_evidence",
                "Merged component objectives disagree with the complete repair", "blocked_input")
        verification_seconds = time.monotonic() - verification_started
        objective = message_plan.objective_plan
        readonly = set().union(*(c.readonly_business_cells for c in objective.components.components))
        if len(objective.domains) > COMPACT_STAGE_CELL_LIMIT:
            scope = {
                "compact": True,
                "closure_cells": (),
                "readonly_business_cells": (),
                "closure_cell_count": len(objective.domains),
                "readonly_business_cell_count": len(readonly),
                "domain_version": objective.domain_version,
                "objective_version": objective.objective_version,
                "residual_exact": message_plan.exact,
                "elimination_complete": message_plan.elimination_complete,
                "solver": evidence,
            }
        else:
            scope = {"closure_cells": cell_records(context, objective.domains), "readonly_business_cells": cell_records(context, readonly),
                     "domains": [{**record, "search_scope": objective.domains[cell].search_scope}
                                 for cell, record in zip(cells_sorted(objective.domains), cell_records(context, objective.domains))],
                     "domain_version": objective.domain_version, "objective_version": objective.objective_version,
                     "residual_exact": message_plan.exact, "elimination_complete": message_plan.elimination_complete,
                     "solver": evidence}
        timings = {name: sum(r["metrics"][name] for r in records)
                   for name in ("encoding_seconds", "search_seconds", "snapshot_seconds", "final_snapshot_seconds")}
        counts = {name: sum(r["metrics"][name] for r in records)
                  for name in ("objective_count", "selector_count", "message_feasible_rows", "model_callbacks", "complete_snapshots")}
        usage = {**context.budget.counters, **timings, **counts, "validation_seconds": validation_seconds,
                 "preparation_seconds": preparation_seconds, "verification_seconds": verification_seconds,
                 "component_count": len(problems), "max_component_cells": max((len(p.cells) for p in problems), default=0),
                 "closure_cells": len(objective.domains), "residual_cells": len(message_plan.remaining_variables),
                 "o7_before_save_seconds": time.monotonic() - started}
        diagnostics = tuple({"code": "optimization_solver_interrupted", "component_id": r["component_id"],
                             "reason": r["reason_unknown"]} for r in records if r["status"] != "sat")
        solution = BoundarySolution(message_plan, _freeze(components), _freeze(assignment), _freeze(selected), cost,
            _freeze(breakdown), changed, True, evidence["optimality_proven"], _freeze(scope), _freeze(diagnostics),
            _freeze(usage), inputs, upstream, "", None)
        save_started = time.monotonic()
        with Progress("Save boundary_solution.json", 1, "files", stage="O7") as progress:
            artifact = write_stage(context, "O7", boundary_payload(context, solution), inputs, upstream)
            progress.update()
        status(context, f"Boundary solution ready: cost={cost} changed_cells={changed} optimality_proven={solution.optimality_proven} "
               f"serialization_seconds={time.monotonic()-save_started:.3f} o7_total_seconds={time.monotonic()-started:.3f}", stage="O7")
        return replace(solution, output_digest=artifact["output_digest"], stage_artifact=artifact)
    except PipelineError as exc:
        status(context, f"Stopped [{exc.status}/{exc.code}]: {exc}", stage="O7")
        write_stage(context, "O7", {"remaining_variables": cell_records(context, message_plan.remaining_variables),
            "budget_usage": dict(context.budget.counters)}, inputs, upstream, failure=exc)
        raise
    except Exception as exc:
        error = PipelineError("blocked_input", "optimization_selection", str(exc))
        write_stage(context, "O7", {}, inputs, upstream, failure=error)
        raise error from exc
