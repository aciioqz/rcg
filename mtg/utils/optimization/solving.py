"""Read-only residual problems with checked O4 component ownership."""
from dataclasses import dataclass

from ..core import require
from ..exact_values import runtime_value
from .factors import check_coverage, eliminated, origins
from .initialization import _freeze
from .stages import cell_id, cell_records, cells_sorted, current_value, value_records


def small_candidate_product(cells, domains):
    """Bound the full product without multiplying all domains of a large component."""
    combinations = 1
    for cell in cells:
        combinations *= len(domains[cell].runtime_values)
        if combinations > 256:
            return False
    return True


@dataclass(frozen=True)
class ComponentProblem:
    plan: object
    component_id: str
    cells: tuple
    remaining_variables: frozenset
    active_factors: tuple
    original_factors: object
    current_values: object
    current_raw_values: object


def partition_problem(context, plan):
    """Partition factors and strategies without copying or re-signing stage plans."""
    objective = plan.objective_plan
    check_coverage(objective, plan.active_factors, plan.remaining_variables, plan.elimination_order)
    owners, components = {}, {}
    for component in objective.components.components:
        context.budget.check()
        require(component.component_id not in components and component.mutable_cells,
                "optimization_component_partition", "Duplicate or empty repair component", "blocked_input")
        components[component.component_id] = component
        for cell in component.mutable_cells:
            require(cell not in owners and cell in objective.domains,
                    "optimization_component_partition", "Repeated/out-of-domain component cell", "blocked_input")
            owners[cell] = component.component_id
    require(set(owners) == set(objective.domains), "optimization_component_partition",
            "Components do not partition the complete closure", "blocked_input")

    owned_cells = set(owners)

    def owner(cells):
        cells = set(cells)
        require(cells and cells <= owned_cells, "optimization_component_partition",
                "Factor/strategy has missing component cells", "blocked_input")
        ids = {owners[cell] for cell in cells}
        require(len(ids) == 1, "optimization_component_partition",
                "Factor or strategy crosses independent components", "blocked_input")
        return next(iter(ids))

    original_list = (*objective.unary_factors, *objective.constraint_factors)
    originals = {f.factor_id: f for f in original_list}
    require(len(originals) == len(original_list), "optimization_component_partition",
            "Repeated original factor identity", "blocked_input")
    original_owners = {fid: owner(f.scope) for fid, f in originals.items()}
    grouped = {cid: [] for cid in components}
    for factor in plan.active_factors:
        context.budget.check()
        cid = owner(set(factor.scope) | set(eliminated(factor)))
        require(all(original_owners[fid] == cid for fid in origins(factor)),
                "optimization_component_partition", "Active factor origins cross components", "blocked_input")
        grouped[cid].append(factor)
    for message in plan.messages.values():
        context.budget.check()
        cid = owner({message.cell, *message.scope, *message.eliminated_cells})
        require(all(fid in original_owners and original_owners[fid] == cid for fid in message.original_factor_ids),
                "optimization_component_partition", "Message origins cross components", "blocked_input")
    for strategy in plan.strategies.values():
        context.budget.check()
        cid = owner({strategy.cell, *strategy.boundary})
        require(strategy.message_id in plan.messages and owners.get(plan.messages[strategy.message_id].cell) == cid and
                all(sid in plan.strategies and owners.get(plan.strategies[sid].cell) == cid
                    for sid in strategy.child_strategy_ids),
                "optimization_component_partition", "Recovery strategy crosses components", "blocked_input")

    raw = _freeze({cell: current_value(context, cell) for cell in owners})
    current = _freeze({cell: runtime_value(raw[cell], objective.domains[cell].dtype) for cell in owners})
    originals = _freeze(originals)
    problems = [ComponentProblem(plan, cid, cells_sorted(component.mutable_cells),
                    frozenset(component.mutable_cells & plan.remaining_variables), tuple(grouped[cid]), originals, current, raw)
                for cid, component in components.items()]
    return tuple(sorted(problems, key=lambda problem: (len(problem.cells), cell_id(problem.cells[0]))))


def component_result(context, problem, candidate, elapsed, backend, statistics, evals=0, *, proven, **metrics):
    _, exact_cost, changes, _ = candidate
    record = {
        "component_id": problem.component_id,
        "status": "sat",
        "reason_unknown": None,
        "objective_bounds": [
            {"lower": str(exact_cost) if proven else "0", "upper": str(exact_cost)},
            {"lower": str(changes) if proven else "0", "upper": str(changes)},
        ],
        "optimality_proven": proven,
        "statistics": statistics,
        "cell_order": cell_records(context, problem.cells),
        "current_values": value_records(context, {c: problem.current_values[c] for c in problem.cells}),
        "current_raw_values": value_records(context, {c: problem.current_raw_values[c] for c in problem.cells}),
        "metrics": {
            "encoding_seconds": 0.0,
            "search_seconds": elapsed,
            "snapshot_seconds": 0.0,
            "final_snapshot_seconds": 0.0,
            "model_callbacks": evals,
            "complete_snapshots": 1,
            "message_feasible_rows": 0,
            "selector_count": 0,
            "objective_count": 2,
            "closure_cells": len(problem.cells),
            "residual_cells": len(problem.remaining_variables),
            "active_factors": len(problem.active_factors),
            "backend": backend,
            **metrics,
        },
    }
    return candidate, record
