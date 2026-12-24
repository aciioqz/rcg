"""Order reduction and bounded repair of intact connected components."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from fractions import Fraction
from math import gcd, lcm
import time

from ..core import require
from ..dependency import col_ref
from .candidates import atoms
from .factors import factor_cost, sum_factors
from .objective import ConstraintFactor, UnaryFactor
from .progress import status
from .solving import component_result


def _order_edge(factor, atom):
    """Resolve both physical cells. Arithmetic and fixed operands are not order edges."""
    op = atom["op"]
    if op not in ("eq", "lt", "le", "gt", "ge"):
        return None
    bindings = {b.alias: b for b in factor.bindings}
    cells = []
    for side in ("left", "right"):
        ref = col_ref(atom[side])
        if not ref:
            return None
        alias, column = ref.split(".")
        row = bindings[alias]
        cells.append((row.table, row.primary_key, column))
    if set(cells) != set(factor.scope):
        return None
    a, b = cells
    return (b, a, op) if op in ("gt", "ge") else (a, b, op)


def is_order_factor(factor):
    """Every atom must be supported for direct dispatch. O6 messages are not unary costs."""
    if isinstance(factor, UnaryFactor):
        return True
    if not isinstance(factor, ConstraintFactor) or factor.rule["group"]:
        return False
    return len(factor.scope) == 1 or (
        len(factor.scope) == 2 and
        all(_order_edge(factor, atom) is not None for atom in atoms(factor.rule["expression"])))


def _relations(problem, check):
    """Contract equalities. Other hard constraints are checked on the optimum of this relaxation."""
    from scipy.cluster.hierarchy import DisjointSet

    classes = DisjointSet(problem.cells)
    unary, orders, restrictions = {}, [], []
    for f in problem.active_factors:
        check()
        if isinstance(f, UnaryFactor):
            unary[f.cell] = f
            continue
        if len(f.scope) == 1:
            # O5 has already filtered domain bounds. Other one-cell factors
            # can include comparisons with a read-only row or a fixed SUM.
            if f.rule["type"] != "domain_bound":
                restrictions.append(f)
            continue
        if f.rule["group"] or len(f.scope) != 2:
            continue
        for atom in atoms(f.rule["expression"]):
            edge = _order_edge(f, atom)
            if edge is None:
                continue
            a, b, op = edge
            if op == "eq":
                classes.merge(a, b)
            else:
                orders.append((a, b, op in ("lt", "gt")))

    groups = defaultdict(list)
    for cell in problem.cells:
        groups[classes[cell]].append(unary[cell])
    filters = defaultdict(list)
    for f in restrictions:
        filters[classes[f.scope[0]]].append(f)
    lower = {c: {} for c in groups}
    for a, b, strict in orders:
        a, b = classes[a], classes[b]
        if a == b:
            require(not strict, "optimization_residual_unsat", "Strict order inside an equality class",
                    "infeasible_candidate_domain")
        else:
            lower[b][a] = strict or lower[b].get(a, False)
    return groups, lower, filters


def _numeric_costs(group, values):
    """Sweep sorted candidates across the breakpoints of the weighted L1 cost."""
    change = Counter()
    slopes = Counter()
    for f in group:
        change[f.baseline] += f.weight * f.alpha
        slopes[f.baseline] += f.weight * f.beta / f.runtime_scale

    # To the left of every baseline b, |x-b| = b-x. Each crossing flips
    # one term to x-b. The edit penalty disappears only at x == b.
    intercept = sum(change.values()) + sum(b * w for b, w in slopes.items())
    slope = -sum(slopes.values())
    pending = sorted(slopes, reverse=True)
    for v in values:
        while pending and pending[-1] <= v:
            b = pending.pop()
            slope += 2 * slopes[b]
            intercept -= 2 * b * slopes[b]
        yield intercept + slope * v - change[v]


def _choices(group, current, check, filters=()):
    """Aggregate an equality class without expanding the cell-by-candidate product."""
    first = group[0]
    if len(group) == 1 and not filters:
        return [(v, first.evaluate({first.cell: v}).cost, int(v != current[first.cell]))
                for v in first.domain.runtime_values]
    allowed = set(first.domain.runtime_values)
    for f in group[1:]:
        allowed.intersection_update(f.domain.runtime_values)
    for f in filters:
        allowed = f.filter_values(allowed, check)
    require(allowed, "optimization_residual_unsat", "No common legal value in equality class",
            "infeasible_candidate_domain")
    values = sorted(allowed)
    if all(f.domain.dtype in {"integer", "numerical", "datetime"}
           and f.baseline is not None and not f.gamma for f in group):
        costs = _numeric_costs(group, values)
    else:
        costs = (sum(f.evaluate({f.cell: v}).cost for f in group) for v in values)
    unchanged = Counter(current[f.cell] for f in group)
    return [(v, cost, len(group) - unchanged[v]) for v, cost in zip(values, costs)]


def _frontier(rows, suffix):
    """Keep breakpoints of the prefix/suffix minimum, preferring lower values on ties."""
    best = None
    kept = []
    for row in reversed(rows) if suffix else rows:
        key = row[1], row[2], row[0]
        if best is None or key < best:
            best = key
            kept.append(row)
    return kept[::-1] if suffix else kept


def _reduce(groups, lower, filters, current, check):
    # Remove a direct lower bound implied by a two-edge path. This exposes
    # private upper-bound variables even when the IR includes redundant joins.
    for bounds in lower.values():
        for mid in tuple(bounds):
            if mid not in bounds:
                continue
            for a in bounds.keys() & lower[mid].keys():
                if not bounds[a] or bounds[mid] or lower[mid][a]:
                    del bounds[a]
    upper = {c: {} for c in groups}
    for b, bounds in lower.items():
        for a, strict in bounds.items():
            upper[a][b] = strict

    fixed, tables = {}, {}
    sinks = {c for c in groups if lower[c] and not upper[c]}
    sources = {c for c in groups if upper[c] and not lower[c] and sinks.isdisjoint(upper[c])}
    for c, group in groups.items():
        check()
        independent = not lower[c] and not upper[c]
        if (independent and c not in filters and len(group) == 1
                and group[0].baseline == current[c] and group[0].domain.contains(current[c])):
            fixed[c] = current[c]
            continue
        rows = _choices(group, current, check, filters.get(c, ()))
        if independent:
            fixed[c] = min(rows, key=lambda r: (r[1], r[2], r[0]))[0]
            continue
        if not upper[c] or not lower[c]:
            rows = _frontier(rows, suffix=not upper[c])
        tables[c] = rows
    return fixed, tables, sinks, sources, upper


def _largest_joint(core, lower, upper, sinks, sources):
    """Variables sharing an eliminated bound still belong to the same component."""
    from scipy.cluster.hierarchy import DisjointSet

    parts = DisjointSet(core)
    for c in core:
        for a in lower[c]:
            if a not in sources:
                parts.merge(a, c)
    for c in sinks | sources:
        neighbors = list(lower[c] if c in sinks else upper[c])
        for b in neighbors[1:]:
            parts.merge(neighbors[0], b)
    return max((parts.subset_size(c) for c in core), default=0)


def _successors_first(tables, upper, check):
    """Iterative postorder. Cycles affect scheduling only, never the bounds."""
    seen = set()
    for root in tables:
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(upper[root]))]
        while stack:
            check()
            cell, edges = stack[-1]
            successor = next(edges, None)
            if successor is None:
                stack.pop()
                yield cell
            elif successor not in seen:
                seen.add(successor)
                stack.append((successor, iter(upper[successor])))


def _feasible_order(tables, values, upper, check):
    """Propagate the least feasible values, then lower costs without breaking an edge."""
    chosen = {c: domain[0] for c, domain in values.items()}
    queue = deque(tables)
    pending = set(tables)
    while queue:
        check()
        a = queue.popleft()
        pending.remove(a)
        for b, strict in upper[a].items():
            index = (bisect_right if strict else bisect_left)(values[b], chosen[a])
            require(index < len(values[b]), "optimization_residual_unsat",
                    "No candidate satisfies the propagated lower bound", "infeasible_candidate_domain")
            bound = values[b][index]
            if bound > chosen[b]:
                chosen[b] = bound
                if b not in pending:
                    pending.add(b)
                    queue.append(b)

    # Starting at the least feasible point, increasing a cell can only
    # tighten its outgoing edges. Process successors before their predecessors.
    for a in _successors_first(tables, upper, check):
        lo = bisect_left(values[a], chosen[a])
        hi = min(((bisect_left if strict else bisect_right)(values[a], chosen[b])
                  for b, strict in upper[a].items()), default=len(values[a]))
        chosen[a] = min(tables[a][lo:hi], key=lambda row: (row[1], row[2], row[0]))[0]
    return chosen


def _solve_order(tables, lower, upper, sinks, sources, limit, check):
    """Each threshold node means x >= domain[i]. 0 is true, 1 is false."""
    core = [c for c in tables if c not in sinks and c not in sources]
    largest = _largest_joint(core, lower, upper, sinks, sources)
    values = {c: [r[0] for r in rows] for c, rows in tables.items()}
    if largest > limit:
        return _feasible_order(tables, values, upper, check), largest, 0, "joint_limit"
    arcs = set()
    costs = [0, 0]
    edits = [0, 0]
    nodes = {}

    def imply(a, b):
        if a != 1 and b != 0 and a != b:
            arcs.add((a, b))

    for c in core:
        ids = [0]
        for prev, row in zip(tables[c], tables[c][1:]):
            ids.append(len(costs))
            costs.append(row[1] - prev[1])
            edits.append(row[2] - prev[2])
            imply(ids[-1], ids[-2])
        nodes[c] = ids + [1]

    # For a lower bound a <= b, each selected threshold of a forces one
    # threshold of b. A strict comparison uses the next larger candidate.
    for b in core:
        for a, strict in lower[b].items():
            if a in sources:
                continue
            index = bisect_right if strict else bisect_left
            for i, v in enumerate(values[a]):
                imply(nodes[a][i], nodes[b][index(values[b], v)])

    # A suffix step is paid if ANY lower bound crosses it. A prefix
    # discount applies if ALL upper bounds allow it. Identical steps share
    # one auxiliary node, including across multiple rows of the same join.
    steps = {}
    for c in tables:
        if c in nodes:
            continue
        check()
        suffix = c in sinks
        bounds = lower[c] if suffix else upper[c]
        for i, row in enumerate(tables[c]):
            targets = []
            for a, strict in bounds.items():
                index = bisect_right if suffix != strict else bisect_left
                targets.append(nodes[a][index(values[a], row[0])])
            j = i + 1 if suffix else i
            if j == 0 or j == len(tables[c]):
                for node in targets:
                    if suffix:
                        imply(node, 1)
                    else:
                        imply(0, node)
                continue
            key = (suffix, tuple(sorted(set(targets))))
            if key not in steps:
                node = len(costs)
                steps[key] = node
                costs.append(0)
                edits.append(0)
                for target in targets:
                    if suffix:
                        imply(target, node)
                    else:
                        imply(node, target)
            node = steps[key]
            costs[node] += tables[c][j][1] - tables[c][j - 1][1]
            edits[node] += tables[c][j][2] - tables[c][j - 1][2]

    check()
    selected = _minimum_cut(arcs, costs, edits)
    check()
    if selected is None:
        return _feasible_order(tables, values, upper, check), largest, len(costs) - 2, "flow_capacity"
    assignment = {c: values[c][sum(selected[i] for i in nodes[c][1:-1])] for c in core}
    for c in sinks:
        i = max((bisect_right if strict else bisect_left)(values[c], assignment[a])
                for a, strict in lower[c].items())
        assignment[c] = values[c][i]
    for c in sources:
        i = min((bisect_left if strict else bisect_right)(values[c], assignment[a])
                for a, strict in upper[c].items())
        assignment[c] = values[c][i - 1]
    return assignment, largest, len(costs) - 2, None


def _minimum_cut(arcs, costs, edits):
    """Optimize rational costs, then minimize edits among all minimum cuts."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow

    size = len(costs)
    rows = np.fromiter((a for a, b in arcs), dtype=np.int32)
    cols = np.fromiter((b for a, b in arcs), dtype=np.int32)
    hard = csr_matrix((np.ones(len(arcs), dtype=np.int32), (rows, cols)), shape=(size, size))
    require(1 not in breadth_first_order(hard, 0, return_predecessors=False),
            "optimization_residual_unsat", "Inconsistent order constraints on the candidate domains",
            "infeasible_candidate_domain")
    scale = 1
    for cost in costs:
        scale = lcm(scale, cost.denominator)
    weights = [int(cost * scale) for cost in costs]
    divisor = gcd(*weights) or 1
    # SciPy's flow matrix stores signed 32-bit capacities, even for int64 input.
    # Leave room for reverse residuals. Use order propagation if a cut cannot fit.
    infinity = 2**30 - 1
    for penalties in ([v // divisor for v in weights], edits):
        if max(map(abs, penalties)) >= infinity:
            return None
        delta = np.asarray(penalties, dtype=np.int32)
        idx = np.flatnonzero(delta)
        src = np.where(delta[idx] < 0, 0, idx)
        dst = np.where(delta[idx] < 0, idx, 1)
        soft = csr_matrix((np.abs(delta[idx]), (src, dst)), shape=(size, size))
        graph = (hard * infinity).maximum(soft)
        result = maximum_flow(graph, 0, 1)
        if result.flow_value >= infinity:
            return None
        # A cut minimizes this objective iff no positive residual arc crosses it.
        hard = graph - result.flow
        hard.eliminate_zeros()
        hard.data.fill(1)
    selected = np.zeros(size, dtype=bool)
    selected[breadth_first_order(hard, 0, return_predecessors=False)] = True
    return selected


class OrderSolver:
    def __init__(self, context, problem, deadline, *, verbose=True):
        self.context, self.problem, self.deadline = context, problem, deadline
        self.verbose = verbose

    def check(self):
        self.context.budget.check()
        require(time.monotonic() < self.deadline, "optimization_solver_timeout",
                "O7 order solver timeout exceeded", "budget_exhausted")

    def solve(self):
        start = time.monotonic()
        counters = self.context.budget.counters
        counters["solver_checks"] = counters.get("solver_checks", 0) + 1
        p = self.problem
        limit = self.context.budget.limits["max_component_cells"]
        if self.verbose:
            status(self.context, f"Component {p.component_id}: reducing {len(p.cells)} cells "
                   f"before applying joint limit {limit}", stage="O7")
        groups, lower, filters = _relations(p, self.check)
        fixed, tables, sinks, sources, upper = _reduce(groups, lower, filters, p.current_values, self.check)
        summary = (f"cells={len(p.cells)} classes={len(groups)} independent={len(fixed)} "
                   f"prefix={len(sources)} suffix={len(sinks)}")
        if self.verbose:
            status(self.context, f"Component {p.component_id} order reduction: {summary}", stage="O7")
        chosen, largest, nodes, fallback = _solve_order(tables, lower, upper, sinks, sources, limit, self.check)
        chosen.update(fixed)
        assignment = {f.cell: chosen[c] for c, group in groups.items() for f in group}
        # The relaxation gives a lower bound. Only a feasible assignment of
        # the full original problem attains that bound and proves optimality.
        violations = []
        cost = Fraction(0)
        for factor in p.active_factors:
            self.check()
            term = factor_cost(factor, assignment)
            if term is None:
                violations.append(factor)
            else:
                cost += term
        local = {}
        backend = "order_greedy" if fallback else "order_cut"
        if violations:
            from .local_repair import repair_violations
            backend = "order_local"
            if self.verbose:
                status(self.context, f"Component {p.component_id}: repairing {len(violations)} violations locally",
                       stage="O7")
            local = repair_violations(self.context, p, assignment, violations, self.deadline, self.check)
            cost = sum_factors(p.active_factors, assignment, self.check)
            require(cost is not None, "optimization_local_repair",
                    "Local repair failed the original component checks", "budget_exhausted")
        proven = fallback is None and not violations
        changes = sum(assignment[c] != p.current_values[c] for c in p.cells)
        ranks = tuple(p.plan.objective_plan.domains[c].runtime_values.index(assignment[c]) for c in p.cells)
        summary += f" largest_joint={largest} thresholds={nodes} fallback={fallback} violations={len(violations)}"
        if local:
            summary += " " + " ".join(f"{k}={v}" for k, v in local.items())
        if self.verbose:
            status(self.context, f"Verified {backend} assignment: {summary} optimality_proven={proven}", stage="O7")
        return component_result(self.context, p, (assignment, cost, changes, ranks), time.monotonic() - start,
                                backend, summary, proven=proven, equality_classes=len(groups),
                                independent_classes=len(fixed), prefix_classes=len(sources), suffix_classes=len(sinks),
                                largest_joint=largest, threshold_nodes=nodes, order_fallback=fallback,
                                initial_violations=len(violations), **local)
