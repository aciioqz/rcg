"""Repair violated factors with fixed boundaries on an O6-deferred component."""
from bisect import bisect_left, bisect_right
from collections import ChainMap, defaultdict, deque
from dataclasses import replace

from ..core import PipelineError
from .factors import sum_factors
from .milp_solver import FiniteMilpSolver
from .objective import UnaryFactor
from .stages import cells_sorted
from .z3_solver import local_feasible_assignment

INITIAL_CELLS = 32
MAX_LOCAL_CELLS = 256
MAX_LOCAL_CANDIDATES = 16384


def _neighborhoods(seed, incident, domains, limit):
    """Start with the violated scope, then release nearby cells in breadth-first order."""
    free = set()
    frontier = deque(seed.scope)
    visited = {seed.factor_id}
    entries = 0
    # Bound the number of one-hot columns as well as the number of cells.
    for size in (min(limit, INITIAL_CELLS, len(seed.scope)), min(limit, MAX_LOCAL_CELLS)):
        previous = len(free)
        while frontier and len(free) < size:
            cell = frontier.popleft()
            if cell in free:
                continue
            count = len(domains[cell].runtime_values)
            if entries + count > MAX_LOCAL_CANDIDATES:
                continue
            free.add(cell)
            entries += count
            for factor in incident[cell]:
                if factor.factor_id not in visited:
                    visited.add(factor.factor_id)
                    frontier.extend(factor.scope)
        if len(free) > previous:
            yield frozenset(free)


def _local_problem(problem, free, incident, assignment, target, pending):
    cells = cells_sorted(free)
    touching = {f.factor_id: f for cell in cells for f in incident[cell]}
    factors = []
    for key, factor in touching.items():
        # Solve overlapping violations together when they fit. A still-broken
        # neighbor with frozen variables must not veto progress on the target.
        if key in pending and key != target.factor_id and not free.issuperset(factor.scope):
            continue
        outside = {c: assignment[c] for c in factor.scope if c not in free}
        if outside:
            factor = replace(factor, scope=tuple(c for c in factor.scope if c in free),
                             fixed_values={**factor.fixed_values, **outside})
        factors.append(factor)
    return replace(problem, cells=cells, remaining_variables=free, active_factors=tuple(factors))


def _group_balance(factor, assignment, check):
    """Exact left minus right. One coefficient per physical cell, even for repeated members."""
    projection = factor.project_group(check)
    if projection is None:
        return None
    coefficients, rhs = projection
    balance = sum(w * assignment[c] for c, w in coefficients.items()) - rhs
    return coefficients, balance


def _legal_step(values, old, target, allowed, monotone, check):
    """Back off a blocked step, using bisection only for interval constraints."""
    if allowed(values[target]):
        return values[target]
    start = bisect_left(values, old)
    if monotone:
        good, bad = start, target
        while abs(bad - good) > 1:
            check()
            mid = (good + bad) // 2
            if allowed(values[mid]):
                good = mid
            else:
                bad = mid
        return values[good]

    # An arithmetic predicate can have holes in its feasible set.
    direction = 1 if target > start else -1
    for i in range(target - direction, start, -direction):
        check()
        if allowed(values[i]):
            return values[i]
    return old


def _wide_sum_move(factor, incident, assignment, pending, check):
    """Close an inequality deficit across more members than fit in a joint solve."""
    group = factor.rule["group"]
    if not group or group.get("agg") == "count":
        return None
    op = group.get("op", "ge")
    if op == "eq":
        return None
    initial = _group_balance(factor, assignment, check)
    if initial is None:
        return None
    coeffs, balance = initial
    sign = 1 if op in ("ge", "gt") else -1
    gap = int(op in ("gt", "lt")) - sign * balance

    move = {}
    trial = ChainMap(move, assignment)
    # Cache the running balance of satisfied groups shared by many members.
    balances = {}
    for cell in sorted(factor.scope, key=lambda c: len(incident[c])):
        check()
        weight = sign * coeffs[cell]
        if not weight:
            continue
        values = factor.domains[cell].runtime_values
        old = assignment[cell]
        step = (gap + abs(weight) - 1) // abs(weight)
        if weight > 0:
            target = min(bisect_left(values, old + step), len(values) - 1)
        else:
            target = max(0, bisect_right(values, old - step) - 1)
        if values[target] == old:
            continue

        guards, groups = [], []
        for neighbor in incident[cell]:
            key = neighbor.factor_id
            if key in pending or isinstance(neighbor, UnaryFactor):
                continue
            rule = neighbor.rule
            if rule["group"]:
                if key not in balances:
                    balances[key] = _group_balance(neighbor, assignment, check)
                terms, current = balances[key]
                groups.append((key, terms[cell], current, neighbor.group_compare))
            else:
                guards.append(neighbor)

        def allowed(value):
            move[cell] = value
            return (all(compare(current + coeff * (value - old), 0) for _, coeff, current, compare in groups)
                    and all(f.evaluate(trial).feasible for f in guards))

        monotone = all(f.rule["type"] != "arithmetic" for f in guards)
        value = _legal_step(values, old, target, allowed, monotone, check)
        if value == old:
            del move[cell]
            continue
        move[cell] = value
        for key, coeff, current, _ in groups:
            balances[key] = balances[key][0], current + coeff * (value - old)
        gap -= weight * (value - old)
        if gap <= 0:
            return move if factor.evaluate(trial).feasible else None
    return None


def _find_move(context, problem, violation, incident, assignment, pending, deadline, check, metrics):
    limit = context.budget.limits["max_component_cells"]
    domains = problem.plan.objective_plan.domains
    local = None
    for free in _neighborhoods(violation, incident, domains, limit):
        if local is not None:
            metrics["local_expansions"] += 1
        local = _local_problem(problem, free, incident, assignment, violation, pending)
        metrics["local_max_cells"] = max(metrics["local_max_cells"], len(free))
        metrics["local_milp_attempts"] += 1
        move = FiniteMilpSolver(context, local, deadline, verbose=False).local_candidate()
        if move is not None and sum_factors(local.active_factors, move, check) is not None:
            return move

    if local is None or not local.remaining_variables.issuperset(violation.scope):
        move = _wide_sum_move(violation, incident, assignment, pending, check)
        if move:
            metrics["large_sum_moves"] += 1
            return move
    if local is not None:
        metrics["local_z3_attempts"] += 1
        move = local_feasible_assignment(context, local, deadline)
        if move is not None and sum_factors(local.active_factors, move, check) is not None:
            return move

    return None


def repair_violations(context, problem, assignment, violations, deadline, check):
    """Each accepted move shrinks the pending set and preserves every satisfied constraint."""
    incident = defaultdict(list)
    for factor in problem.active_factors:
        check()
        for cell in factor.scope:
            incident[cell].append(factor)

    metrics = dict(local_milp_attempts=0, local_z3_attempts=0, local_expansions=0,
                   local_max_cells=0, large_sum_moves=0)
    pending = {f.factor_id: f for f in violations}
    while pending:
        previous = len(pending)
        for key in tuple(pending):
            check()
            if key not in pending:
                continue
            move = _find_move(context, problem, pending[key], incident, assignment, pending, deadline, check, metrics)
            if move is None:
                continue
            # The local model or wide move already verified this target.
            del pending[key]
            affected = {f.factor_id for c, v in move.items() if v != assignment[c]
                        for f in incident[c] if f.factor_id in pending}
            assignment.update(move)
            for other in affected:
                check()
                if pending[other].evaluate(assignment).feasible:
                    del pending[other]
        if len(pending) == previous:
            # A stalled neighborhood does not establish global infeasibility.
            first = next(iter(pending.values()))
            raise PipelineError("budget_exhausted", "optimization_local_repair_exhausted",
                                f"No feasible local move for {first.constraint_id} in component {problem.component_id}"
                                f" ({len(pending)} remaining)")
    return metrics
