"""Exact message factors, strategy recovery and shared problem invariants."""
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction

from ..core import digest, require
from .objective import FactorValue
from .stages import COMPACT_STAGE_CELL_LIMIT, cell_id, cell_records, plain, plain_digest, plain_equal, stream_digest


@dataclass(frozen=True)
class MessageEntry:
    feasible: bool
    cost: object
    changed_cells: int
    strategy_id: object


@dataclass(frozen=True)
class RecoveryStrategy:
    strategy_id: str
    message_id: str
    cell: tuple
    value: object
    boundary: object
    child_strategy_ids: tuple
    domain_version: str
    objective_version: str


@dataclass(frozen=True)
class ConditionalMessage:
    factor_id: str
    cell: tuple
    scope: tuple
    entries: object
    original_factor_ids: frozenset
    eliminated_cells: frozenset
    domains: object
    domain_version: str
    objective_version: str

    def entry(self, assignment):
        for cell in self.scope:
            require(cell in assignment and self.domains[cell].contains(assignment[cell]),
                    "optimization_message_assignment", f"Missing/out-of-domain boundary: {cell_id(cell)}", "blocked_input")
        key = tuple(assignment[cell] for cell in self.scope)
        require(key in self.entries, "optimization_message_incomplete", "Missing exact message state", "blocked_input")
        return self.entries[key]

    def evaluate(self, assignment):
        entry = self.entry(assignment)
        return FactorValue(entry.feasible, entry.cost)


def origins(factor):
    return factor.original_factor_ids if isinstance(factor, ConditionalMessage) else frozenset({factor.factor_id})


def eliminated(factor):
    return factor.eliminated_cells if isinstance(factor, ConditionalMessage) else frozenset()


def validate_artifact(artifact, expected_digest, stage):
    require(isinstance(artifact, Mapping), "optimization_stage_identity", f"Invalid {stage} artifact", "blocked_input")
    actual = artifact.get("output_digest")
    without_digest = {key: value for key, value in artifact.items() if key != "output_digest"}
    require(actual == expected_digest == plain_digest(without_digest) and artifact.get("stage") == stage and
            artifact.get("stage_status") == "complete", "optimization_stage_identity", f"Invalid {stage} artifact", "blocked_input")


def check_sources(context, objective):
    context.budget.check()
    require(objective.input_versions["current"] == digest(context.candidate_db),
            "optimization_problem_source", "Current database changed after O5", "blocked_input")
    check_problem(context, objective)


def check_problem(context, objective):
    """Validate the frozen problem independently of O8's applied candidate."""
    context.budget.check()
    require({k: v for k, v in objective.input_versions.items() if k != "current"} == dict(context.versions),
            "optimization_problem_source", "Input versions changed after O5", "blocked_input")
    for key, value in (("metadata", context.metadata), ("config", context.config),
                       ("accepted_constraints", context.accepted_constraints), ("column_thresholds", context.column_thresholds)):
        require(digest(plain(value)) == context.versions[key], "optimization_problem_source", f"Changed {key}", "blocked_input")
    validate_artifact(objective.components.stage_artifact, objective.components.output_digest, "O4")
    validate_artifact(objective.stage_artifact, objective.output_digest, "O5")
    require(objective.upstream_digest == objective.components.output_digest,
            "optimization_problem_source", "O5/O4 chain mismatch", "blocked_input")
    graph = objective.components.cell_graph
    o4_payload = objective.components.stage_artifact["payload"]
    if o4_payload.get("compact"):
        expected_graph_digest = (
            stream_digest((
                *(f"N|{cell_id(c)}" for c in graph.nodes),
                *(f"E|{cell_id(e.source)}|{cell_id(e.target)}|{e.constraint_id}|{e.instance_id}" for e in graph.edges),
            ))
            if len(graph.nodes) > COMPACT_STAGE_CELL_LIMIT
            else digest({"nodes": [cell_id(c) for c in graph.nodes], "edges": [
                [cell_id(e.source), cell_id(e.target), e.constraint_id, e.instance_id] for e in graph.edges]})
        )
        topo_digest = stream_digest(cell_id(c) for c in graph.topological_order)
        require(graph.graph_digest == o4_payload["cell_graph"]["graph_digest"] and
                graph.graph_digest == expected_graph_digest and
                topo_digest == o4_payload["cell_graph"]["topological_order_digest"],
                "optimization_problem_source", "O4 cell DAG changed", "blocked_input")
        comp_digest = stream_digest(
            f"{c.component_id}|{len(c.mutable_cells)}|{len(c.instance_ids)}"
            for c in objective.components.components
        )
        require(comp_digest == o4_payload["components_digest"],
                "optimization_problem_source", "O4 component ownership changed", "blocked_input")
    else:
        require(graph.graph_digest == o4_payload["cell_graph"]["graph_digest"] and
            graph.graph_digest == digest({"nodes": [cell_id(c) for c in graph.nodes], "edges": [
            [cell_id(e.source), cell_id(e.target), e.constraint_id, e.instance_id] for e in graph.edges]}) and
            list(graph.topological_order) == [
                (r["table"], tuple(r["id"]), r["column"])
                for r in o4_payload["cell_graph"]["topological_order"]],
            "optimization_problem_source", "O4 cell DAG changed", "blocked_input")
        component_payload = [{"component_id": c.component_id, "mutable_cells": cell_records(context, c.mutable_cells),
            "instance_ids": c.instance_ids, "readonly_business_cells": cell_records(context, c.readonly_business_cells),
            "read_cells": cell_records(context, c.read_cells)} for c in objective.components.components]
        require(plain_equal(component_payload, o4_payload["components"]),
                "optimization_problem_source", "O4 component ownership changed", "blocked_input")
    for graph in (objective.components.detection.static_plan.table_graph,
                  objective.components.detection.static_plan.column_graph):
        data = asdict(graph)
        identity = data.pop("graph_digest")
        require(identity == digest(data), "optimization_problem_source", "O2 graph changed", "blocked_input")
    from .objective import objective_payload
    payload = objective_payload(context, objective.domains, objective.unary_factors,
        objective.constraint_factors, objective.fixed_objective, objective.parameters, objective.input_versions)
    stored = {key: value for key, value in objective.stage_artifact["payload"].items() if key != "resources"}
    require(plain_equal(payload, stored) and payload["domain_version"] == objective.domain_version and
            payload["objective_version"] == objective.objective_version,
            "optimization_problem_source", "O5 factors/domains/parameters differ from their artifact", "blocked_input")


def check_coverage(objective, active_factors, remaining, order):
    original = {f.factor_id for f in (*objective.unary_factors, *objective.constraint_factors)}
    remaining_set = set(remaining)
    covered, recovered, active_ids = set(), set(), set()
    for factor in active_factors:
        ids, cells = origins(factor), eliminated(factor)
        require(ids and not (covered & ids) and not (recovered & cells) and factor.factor_id not in active_ids,
                "optimization_factor_coverage", "Repeated factor ownership or eliminated variable", "blocked_input")
        require(all(cell in remaining_set for cell in factor.scope), "optimization_factor_coverage", "Active scope is not residual", "blocked_input")
        covered.update(ids)
        recovered.update(cells)
        active_ids.add(factor.factor_id)
    require(covered == original and recovered == set(order) and len(order) == len(set(order)) and
            not (remaining_set & recovered) and remaining_set | recovered == set(objective.domains),
            "optimization_factor_coverage", "Incomplete factor/variable partition", "blocked_input")


def recover_strategies(objective, messages, strategies, selected, boundary, check):
    """Resolve the selected strategy forest without touching the database."""
    values, chosen, pending = {}, {}, list(selected)
    while pending:
        check()
        sid = pending.pop()
        require(sid in strategies and sid not in chosen, "optimization_strategy",
                "Missing, cyclic or repeated strategy reference", "blocked_input")
        strategy = strategies[sid]
        require(strategy.strategy_id == sid and strategy.domain_version == objective.domain_version and
                strategy.objective_version == objective.objective_version and strategy.cell not in values and
                strategy.cell not in boundary and strategy.cell in objective.domains and
                objective.domains[strategy.cell].contains(strategy.value),
                "optimization_strategy", "Invalid strategy identity/version/value", "blocked_input")
        chosen[sid] = strategy
        values[strategy.cell] = strategy.value
        pending.extend(strategy.child_strategy_ids)
    complete = {**dict(boundary), **values}
    for strategy in chosen.values():
        check()
        require(strategy.message_id in messages, "optimization_strategy", "Strategy message missing", "blocked_input")
        message = messages[strategy.message_id]
        require(message.cell == strategy.cell and set(strategy.boundary) == set(message.scope) and
                all(cell in complete and complete[cell] == value for cell, value in strategy.boundary.items()),
                "optimization_strategy_boundary", "Inconsistent complete strategy boundary", "blocked_input")
        entry = message.entry(complete)
        require(entry.feasible and entry.strategy_id == strategy.strategy_id,
                "optimization_strategy", "Strategy is not the selected feasible message entry", "blocked_input")
    return values, chosen


def factor_cost(factor, assignment):
    value = factor.evaluate(assignment)
    if not value.feasible:
        return None
    require(isinstance(value.cost, Fraction) and value.cost >= 0,
            "optimization_factor_cost", "Feasible factor needs a nonnegative exact cost", "blocked_input")
    return value.cost


def sum_factors(factors, assignment, check):
    cost = Fraction(0)
    for factor in factors:
        check()
        term = factor_cost(factor, assignment)
        if term is None:
            return None
        cost += term
    return cost
