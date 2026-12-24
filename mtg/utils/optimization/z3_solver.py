"""Finite-domain Z3 encoding; Python factors remain the executable authority."""
import math
import threading
import time
import weakref
from collections.abc import Mapping
from fractions import Fraction

from ..core import PipelineError, require
from ..dependency import col_ref
from ..exact_values import runtime_value
from .factors import ConditionalMessage, recover_strategies
from .objective import ConstraintFactor, UnaryFactor
from .stages import cell_records, cells_sorted, value_records
from .progress import Progress, status as log_status

# Z3's default global main_ctx() is not thread-safe; serialize any Z3 fallback called from worker threads.
_Z3_LOCK = threading.Lock()


def solve_with_z3_locked(context, problem, deadline, *, verbose=True):
    """Thread-safe wrapper around FiniteSolver when invoked from O7 MILP worker threads."""
    local_budget = max(0.0, deadline - time.monotonic())
    with _Z3_LOCK:
        context.budget.check()
        effective_deadline = time.monotonic() + min(local_budget, context.budget.remaining_seconds())
        return FiniteSolver(context, problem, effective_deadline, verbose=verbose).solve()


def local_feasible_assignment(context, problem, deadline):
    """Use the same exact finite predicates, without lexicographic optimization."""
    with _Z3_LOCK:
        compiler = FiniteSolver(context, problem, deadline, feasibility_only=True)
        solver = compiler.optimizer
        compiler.check()
        remaining = min(deadline - time.monotonic(), context.budget.remaining_seconds())
        solver.set(timeout=max(1, int(1000 * min(2.0, remaining))))
        counters = context.budget.counters
        counters["solver_checks"] = counters.get("solver_checks", 0) + 1
        if solver.check() != compiler.z3.sat:
            return None
        model = solver.model()
        return {cell: compiler.objective.domains[cell].runtime_values[model.eval(index, model_completion=True).as_long()]
                for cell, index in compiler.indices.items()}


class FiniteSolver:
    def __init__(self, context, problem, deadline, *, feasibility_only=False, verbose=True):
        started = time.monotonic()
        try:
            import z3
        except ImportError as exc:
            raise PipelineError("blocked_input", "optimization_solver_dependency",
                                "Install the project's optimization extra (z3-solver==4.15.4.0)") from exc
        self.z3, self.context, self.problem, self.deadline = z3, context, problem, deadline
        self.verbose = bool(verbose)
        self.ctx = z3.Context()
        self.plan = problem.plan
        self.objective = self.plan.objective_plan
        self.cells = cells_sorted(problem.cells)
        self.metrics = {"backend": "z3", "encoding_seconds": 0.0, "search_seconds": 0.0,
                        "snapshot_seconds": 0.0, "final_snapshot_seconds": 0.0,
                        "model_callbacks": 0, "complete_snapshots": 0,
                        "message_feasible_rows": 0, "selector_count": 0,
                        "objective_count": 2 + len(self.cells), "closure_cells": len(self.cells),
                        "residual_cells": len(problem.remaining_variables),
                        "active_factors": len(problem.active_factors)}
        if feasibility_only:
            self.optimizer = z3.Solver(ctx=self.ctx)
        else:
            self.optimizer = z3.Optimize(ctx=self.ctx)
            self.optimizer.set(priority="lex")
        self.indices, self.values, self.ranks = {}, {}, {}
        self.ordinal = {c: {v: i for i, v in enumerate(self.objective.domains[c].runtime_values)}
                        for c in self.cells}
        self.current = problem.current_values
        self.unary_costs, self.message_cache = {}, {}
        self.costs, self.edits = [], []
        for i, cell in enumerate(cells_sorted(problem.remaining_variables)):
            self.check()
            domain = self.objective.domains[cell]
            index = z3.Int(f"cell_{i}", ctx=self.ctx)
            self.indices[cell] = self.ranks[cell] = index
            self.optimizer.add(index >= 0, index < len(domain.runtime_values))
            literals, changes = [], []
            for j, value in enumerate(domain.runtime_values):
                if j % 64 == 0:
                    self.check()
                literals.append(z3.StringVal(value, ctx=self.ctx) if domain.dtype == "categorical" else z3.IntVal(value, ctx=self.ctx))
                if not feasibility_only:
                    changes.append(z3.IntVal(int(value != self.current[cell]), ctx=self.ctx))
            self.values[cell] = self.lookup(index, literals)
            if not feasibility_only:
                self.edits.append(self.lookup(index, changes))
        for factor in problem.active_factors:
            self.check()
            if isinstance(factor, UnaryFactor):
                if not feasibility_only:
                    self.costs.append(self.lookup(self.indices[factor.cell],
                                                 [self.rational(cost) for cost in self.unary_table(factor)]))
            elif isinstance(factor, ConstraintFactor):
                self.optimizer.add(self.constraint(factor))
            elif isinstance(factor, ConditionalMessage):
                self.message(factor)
            else:
                raise PipelineError("blocked_input", "optimization_factor_type", "Unsupported active factor")
        require(set(self.ranks) == set(self.cells), "optimization_solver_coverage",
                "Solver rank expressions do not cover the component", "blocked_input")
        if feasibility_only:
            return
        # The orchestrator adds the global fixed cost once after merging local costs.
        self.total = z3.Sum([z3.RealVal(0, ctx=self.ctx), *self.costs])
        self.changed = z3.Sum([z3.IntVal(0, ctx=self.ctx), *self.edits])
        self.rank_list = [self.ranks[c] for c in self.cells]
        # Avoid O(N) sequential lexicographic Z3 phases on large components (> 8 cells).
        use_full_lex = len(self.cells) <= 8
        objectives = [self.total, self.changed, *self.rank_list] if use_full_lex else [self.total, self.changed]
        self.metrics["objective_count"] = len(objectives)
        self.metrics["tie_break_mode"] = "exact_lex" if use_full_lex else "z3_deterministic"
        self.handles = []
        for expression in objectives:
            self.check()
            self.handles.append(self.optimizer.minimize(expression))
        self.metrics["encoding_seconds"] = time.monotonic() - started
        if self.verbose:
            log_status(context, f"Component {problem.component_id} encoding ready: {len(self.indices)} variables, "
                       f"{len(problem.active_factors)} active factors, {len(self.handles)} objectives; "
                       f"local_remaining={max(0, self.deadline-time.monotonic()):.1f}s", stage="O7")

    def unary_table(self, factor):
        if factor.factor_id not in self.unary_costs:
            costs = []
            for i, value in enumerate(factor.domain.runtime_values):
                if i % 64 == 0:
                    self.check()
                costs.append(factor.evaluate({factor.cell: value}).cost)
            self.unary_costs[factor.factor_id] = tuple(costs)
        return self.unary_costs[factor.factor_id]

    def original_cost(self, factor_ids, assignment):
        cost = Fraction(0)
        for factor_id in sorted(factor_ids):
            self.check()
            factor = self.problem.original_factors[factor_id]
            if isinstance(factor, UnaryFactor):
                value = self.unary_table(factor)[self.ordinal[factor.cell][assignment[factor.cell]]]
            else:
                evaluated = factor.evaluate(assignment)
                if not evaluated.feasible:
                    return None
                value = evaluated.cost
            require(isinstance(value, Fraction) and value >= 0, "optimization_factor_cost",
                    "Feasible factor needs a nonnegative exact cost", "blocked_input")
            cost += value
        return cost

    def check(self):
        self.context.budget.check()
        require(time.monotonic() < self.deadline, "optimization_solver_timeout",
                "O7 component encoding/solver timeout exceeded", "budget_exhausted")

    def rational(self, value):
        return self.z3.RealVal(f"{value.numerator}/{value.denominator}", ctx=self.ctx)

    def lookup(self, index, values):
        require(values, "optimization_solver_table", "Empty finite lookup", "blocked_input")
        if all(value.eq(values[0]) for value in values[1:]):
            return values[0]
        expression = values[-1]
        for i in reversed(range(len(values) - 1)):
            if i % 64 == 0:
                self.check()
            expression = self.z3.If(index == i, values[i], expression)
        return expression

    def constraint(self, factor):
        z3 = self.z3
        if factor.rule["group"]:
            projection = factor.project_group(self.check)
            if projection is None:
                return z3.BoolVal(False, ctx=self.ctx)
            terms, rhs = projection
            # Only free members need Z3 expressions, even for a very wide group.
            values = [z3.IntVal(0, ctx=self.ctx)]
            for cell, weight in terms.items():
                self.check()
                values.append(weight * self.values[cell])
            return factor.group_compare(z3.Sum(values), rhs)

        roles = {b.alias: b for b in factor.bindings}

        def operand(ref):
            alias, column = ref.split(".")
            binding = roles[alias]
            cell = (binding.table, binding.primary_key, column)
            if cell in self.values:
                return self.values[cell]
            value = factor.fixed_values[cell]
            if value is None:
                return None
            return z3.StringVal(value, ctx=self.ctx) if isinstance(value, str) else z3.IntVal(int(value), ctx=self.ctx)

        def arith(node, expected_dtype):
            ref = col_ref(node)
            if ref is not None:
                return operand(ref)
            if isinstance(node, Mapping) and set(node) == {"lit"}:
                val = runtime_value(node["lit"], expected_dtype)
                return z3.StringVal(val, ctx=self.ctx) if isinstance(val, str) else z3.IntVal(int(val), ctx=self.ctx)
            op = node["op"]
            lv = arith(node["left"], expected_dtype)
            rv = arith(node["right"], expected_dtype)
            if lv is None or rv is None:
                return None
            if op == "add":
                return lv + rv
            if op == "sub":
                return lv - rv
            if op == "mul":
                from ..exact_values import NUMERIC_SCALE
                return (z3.ToReal(lv) * z3.ToReal(rv)) / z3.RealVal(NUMERIC_SCALE, ctx=self.ctx)
            require(False, "optimization_solver_predicate", f"Unsupported arithmetic op {op}", "blocked_input")

        def predicate(node):
            op = node["op"]
            if op == "and":
                return z3.And([predicate(arg) for arg in node["args"]])
            if op == "in":
                ref = col_ref(node["left"])
                value = operand(ref)
                if value is None:
                    return z3.BoolVal(False, ctx=self.ctx)
                dtype = factor.dtypes[ref]
                values = [runtime_value(v, dtype) for v in node["values"]]
                return z3.Or([value == v for v in values])
            refs = [col_ref(node[side]) for side in ("left", "right")]
            dtype = factor.dtypes.get(refs[0]) or factor.dtypes.get(refs[1]) or "numerical"
            left = arith(node["left"], dtype)
            right = arith(node["right"], dtype)
            if left is None or right is None:
                return z3.BoolVal(False, ctx=self.ctx)
            operations = {"eq": lambda: left == right, "lt": lambda: left < right,
                          "le": lambda: left <= right, "gt": lambda: left > right, "ge": lambda: left >= right}
            require(op in operations, "optimization_solver_predicate", "Unsupported accepted predicate", "blocked_input")
            return operations[op]()
        return predicate(factor.rule["expression"])

    def message(self, message):
        z3 = self.z3
        rows = [(key, row) for key, row in message.entries.items() if row.feasible]
        self.metrics["message_feasible_rows"] += len(rows)
        if not rows:
            self.optimizer.add(z3.BoolVal(False, ctx=self.ctx))
            for cell in message.eliminated_cells:
                self.ranks[cell] = z3.IntVal(0, ctx=self.ctx)
            return
        selector = z3.Int("state_" + message.factor_id, ctx=self.ctx)
        self.metrics["selector_count"] += 1
        clauses, costs, edits = [], [], []
        recovered_ranks = {cell: [] for cell in message.eliminated_cells}
        cached = []
        for i, (key, row) in enumerate(rows):
            self.check()
            boundary = dict(zip(message.scope, key))
            recovered, _ = recover_strategies(self.objective, self.plan.messages, self.plan.strategies,
                                              [row.strategy_id], boundary, self.check)
            require(set(recovered) == set(message.eliminated_cells) and
                    row.changed_cells == sum(v != self.current[c] for c, v in recovered.items()) and
                    self.original_cost(message.original_factor_ids, {**boundary, **recovered}) == row.cost,
                    "optimization_message_cost", "Message strategy/cost disagrees with original factors", "blocked_input")
            clauses.append(z3.And([selector == i, *[self.indices[c] == self.ordinal[c][v] for c, v in boundary.items()]]))
            costs.append(self.rational(row.cost))
            edits.append(z3.IntVal(row.changed_cells, ctx=self.ctx))
            ranks = {cell: self.ordinal[cell][recovered[cell]] for cell in recovered_ranks}
            cached.append((key, recovered, ranks))
            for cell in recovered_ranks:
                recovered_ranks[cell].append(z3.IntVal(ranks[cell], ctx=self.ctx))
        self.optimizer.add(z3.Or(clauses))
        self.costs.append(self.lookup(selector, costs))
        self.edits.append(self.lookup(selector, edits))
        for cell, values in recovered_ranks.items():
            require(cell not in self.ranks, "optimization_solver_coverage", "Repeated eliminated variable", "blocked_input")
            self.ranks[cell] = self.lookup(selector, values)
        identity = (message.factor_id, message.domain_version, message.objective_version)
        self.message_cache[identity] = (message.scope, selector, tuple(cached))

    def snapshot(self, model, scores=None):
        ranks = {cell: model.eval(index).as_long() for cell, index in self.indices.items()}
        if any(not 0 <= rank < len(self.objective.domains[cell].runtime_values)
               for cell, rank in ranks.items()):
            raise ValueError("Incomplete residual model snapshot")
        values = {cell: self.objective.domains[cell].runtime_values[rank] for cell, rank in ranks.items()}
        for scope, selector, rows in self.message_cache.values():
            selected = model.eval(selector).as_long()
            if not 0 <= selected < len(rows):
                raise ValueError("Incomplete message selector snapshot")
            key, _, recovered_ranks = rows[selected]
            if tuple(values[cell] for cell in scope) != key:
                raise ValueError("Message selector disagrees with residual snapshot")
            ranks.update(recovered_ranks)
        cost, changes = scores if scores is not None else (
            model.eval(self.total).as_fraction(), model.eval(self.changed).as_long())
        self.metrics["complete_snapshots"] += 1
        return values, cost, changes, tuple(ranks[cell] for cell in self.cells)

    def solve(self):
        best = None
        search = Progress(f"Z3 component {self.problem.component_id}", None, "model callbacks",
                          stage="O7", enabled=self.verbose)
        # Z3 retains the callback globally until Optimize is destroyed.
        solver_ref = weakref.ref(self)

        def on_model(model):
            nonlocal best
            solver = solver_ref()
            if solver is None:
                return
            solver.metrics["model_callbacks"] += 1
            started = time.monotonic()
            try:
                scores = (model.eval(solver.total).as_fraction(), model.eval(solver.changed).as_long())
                # Equal pairs still need all ranks to preserve canonical tie breaking.
                if best is None or scores <= best[1:3]:
                    candidate = solver.snapshot(model, scores)
                    if best is None or candidate[1:] < best[1:]:
                        best = candidate
            except (solver.z3.Z3Exception, AttributeError, IndexError, ValueError):
                return  # No complete snapshot is retained from an incomplete callback model.
            finally:
                solver.metrics["snapshot_seconds"] += time.monotonic() - started
            search.update(detail=f"best_cost={best[1]} changed_cells={best[2]} "
                          f"local_remaining={max(0,solver.deadline-time.monotonic()):.1f}s")
        self.optimizer.set_on_model(on_model)
        self.check()
        remaining = min(self.deadline - time.monotonic(), self.context.budget.remaining_seconds())
        self.optimizer.set(timeout=max(1, math.ceil(remaining * 1000)))
        self.context.budget.counters["solver_checks"] = self.context.budget.counters.get("solver_checks", 0) + 1
        if self.verbose:
            log_status(self.context, f"Start component {self.problem.component_id} Z3 search: local_remaining={remaining:.1f}s", stage="O7")
        reason = None
        started = time.monotonic()
        try:
            with search:
                with search.heartbeat(interval=5.0):
                    try:
                        result = self.optimizer.check()
                    except self.z3.Z3Exception as exc:
                        self.context.budget.check()
                        reason = self.optimizer.reason_unknown()
                        require_timeout = time.monotonic() >= self.deadline or "timeout" in reason.lower()
                        if "canceled" not in str(exc).lower() or not require_timeout:
                            raise
                        result = self.z3.unknown
                        reason = reason or "timeout"
        finally:
            self.metrics["search_seconds"] = time.monotonic() - started
        if self.verbose:
            log_status(self.context, f"Component {self.problem.component_id} Z3 returned {result}; "
                       f"complete_snapshots={self.metrics['complete_snapshots']}", stage="O7")
        self.context.budget.check()
        status, bounds = str(result), []
        if result == self.z3.unsat:
            exc = PipelineError("infeasible_candidate_domain", "optimization_residual_unsat", "Exact residual problem has no solution")
            exc.failed_cells = frozenset(self.cells)
            raise exc
        if result == self.z3.sat:
            started = time.monotonic()
            best = self.snapshot(self.optimizer.model())
            self.metrics["final_snapshot_seconds"] = time.monotonic() - started
            for handle in self.handles:
                lower, upper = handle.lower(), handle.upper()
                bounds.append({"lower": str(lower), "upper": str(upper)})
            scores = [best[1], best[2], *best[3]][:len(self.handles)]
            proven = all(self.z3.is_true(self.z3.simplify(handle.lower() == self.rational(Fraction(score)))) and
                         self.z3.is_true(self.z3.simplify(handle.upper() == self.rational(Fraction(score))))
                         for handle, score in zip(self.handles, scores))
        else:
            reason = reason or self.optimizer.reason_unknown()
            proven = False
        require(best is not None, "optimization_solver_no_candidate", "O7 interrupted without a complete candidate", "budget_exhausted")
        return best, {"component_id": self.problem.component_id, "status": status, "reason_unknown": reason,
                      "objective_bounds": bounds, "optimality_proven": proven,
                      "statistics": str(self.optimizer.statistics()),
                      "cell_order": cell_records(self.context, self.cells),
                      "current_values": value_records(self.context, {c: self.current[c] for c in self.cells}),
                      "current_raw_values": value_records(self.context,
                          {c: self.problem.current_raw_values[c] for c in self.cells}),
                      "metrics": dict(self.metrics)}
