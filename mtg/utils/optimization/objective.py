"""O5: finite candidates, one exact cost per cell and complete feasibility factors."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional

from ..core import PipelineError, digest, require
from ..dependency import col_ref
from ..exact_values import NUMERIC_SCALE, NUMERIC_UNIT, runtime_value
from ..repair_config import exact_parameter, validate_repair_configuration
from ..validation import (_CMP_OPS, evaluate_group_agg_runtime, evaluate_group_sum_runtime,
                          evaluate_runtime_predicate, evaluate_sibling_sum_runtime)
from .density import build_column_densities
from .domains import CellDomain, build_domains
from .initialization import _freeze
from .progress import Progress, status
from .stages import (COMPACT_STAGE_CELL_LIMIT, binding_record, cell_id, cell_record, cell_records,
                     cells_sorted, current_value, plain, plain_digest, stream_digest, value_records, write_stage)


@dataclass(frozen=True)
class FactorValue:
    feasible: bool
    cost: Optional[Fraction]


def _distance(value, baseline, dtype, scale):
    if value == baseline:
        return Fraction(0)
    if value is None or baseline is None or dtype in {"categorical", "boolean"}:
        return Fraction(1)
    return Fraction(abs(value - baseline)) / scale


@dataclass(frozen=True)
class UnaryFactor:
    factor_id: str
    cell: tuple
    domain: CellDomain
    baseline_raw: object
    baseline: object
    weight: Fraction
    runtime_scale: Fraction
    alpha: Fraction
    beta: Fraction
    gamma: Fraction = Fraction(0)
    density_penalties: object = None

    @property
    def scope(self):
        return (self.cell,)

    def evaluate(self, runtime_assignment):
        require(self.cell in runtime_assignment and self.domain.contains(runtime_assignment[self.cell]),
                "optimization_factor_assignment", f"Missing/out-of-domain assignment: {cell_id(self.cell)}", "blocked_input")
        value = runtime_assignment[self.cell]
        distance = _distance(value, self.baseline, self.domain.dtype, self.runtime_scale)
        density_term = Fraction(0)
        if value != self.baseline and self.gamma > 0 and self.density_penalties is not None:
            density_term = self.gamma * self.density_penalties.get(value, Fraction(0))
        return FactorValue(True, self.weight * (self.alpha * int(value != self.baseline) + self.beta * distance + density_term))


@dataclass(frozen=True)
class ConstraintFactor:
    factor_id: str
    instance_id: str
    constraint_id: str
    scope: tuple
    business_scope: frozenset
    rule: object
    bindings: tuple
    members: tuple
    fixed_values: object
    fixed_read_values: object
    dtypes: object
    domains: object

    @property
    def group_compare(self):
        return _CMP_OPS[self.rule["group"].get("op", "ge")]

    def _group_terms(self, check):
        """Stream signed physical cells for a group comparison, including repetitions."""
        group, expr = self.rule["group"], self.rule["expression"]
        if group.get("kind") == "cross_sibling":
            columns = {group["left_alias"]: (col_ref(expr["left"]["arg"]).split(".")[1], 1),
                       group["right_alias"]: (col_ref(expr["right"]["arg"]).split(".")[1], -1)}
        else:
            alias, col = col_ref(expr["left"]).split(".")
            parent = next(b for b in self.bindings if b.alias == alias)
            yield (parent.table, parent.primary_key, col), 1
            if group.get("agg") == "count":
                return
            alias, col = col_ref(expr["right"]["arg"]).split(".")
            columns = {alias: (col, -1)}
        for i, member in enumerate(self.members):
            if i % 256 == 0:
                check()
            col, weight = columns[member.alias]
            yield (member.table, member.primary_key, col), weight

    def project_group(self, check):
        """Fold fixed terms into the RHS. A NULL operand makes the group infeasible."""
        rhs = len(self.members) * NUMERIC_SCALE if self.rule["group"].get("agg") == "count" else 0
        coefficients = Counter()
        for cell, weight in self._group_terms(check):
            if cell in self.fixed_values:
                value = self.fixed_values[cell]
                if value is None:
                    return None
                rhs -= weight * value
            else:
                coefficients[cell] += weight
        return coefficients, rhs

    def filter_values(self, values, check):
        """Filter a one-cell scope. Fold fixed group members once per projection."""
        cell, = self.scope
        group = self.rule["group"]
        if group:
            projection = self.project_group(check)
            if projection is None:
                return set()
            terms, rhs = projection
            coefficient, compare = terms[cell], self.group_compare

        allowed = set()
        for i, value in enumerate(values):
            if i % 256 == 0:
                check()
            if group:
                feasible = value is not None and compare(coefficient * value, rhs)
            else:
                feasible = self.evaluate({cell: value}).feasible
            if feasible:
                allowed.add(value)
        return allowed

    def evaluate(self, runtime_assignment):
        for cell in self.scope:
            require(cell in runtime_assignment and self.domains[cell].contains(runtime_assignment[cell]),
                    "optimization_factor_assignment", f"Missing/out-of-domain assignment: {cell_id(cell)}", "blocked_input")
        return self.evaluate_predicate(runtime_assignment)

    def evaluate_predicate(self, runtime_assignment):
        """Check business semantics alone, including an unrepaired input outside O5 domains."""
        values = {**dict(self.fixed_values), **{cell: runtime_assignment[cell] for cell in self.scope}}
        bindings = {binding.alias: binding for binding in self.bindings}

        def operand(ref, roles):
            alias, column = ref.split(".")
            binding = roles[alias]
            return values[(binding.table, binding.primary_key, column)]

        group = self.rule["group"]
        if group:
            expression = self.rule["expression"]
            if group.get("kind") == "cross_sibling":
                left_alias, right_alias = group["left_alias"], group["right_alias"]
                left_ref = col_ref(expression["left"]["arg"])
                right_ref = col_ref(expression["right"]["arg"])
                l_vals = [operand(left_ref, {**bindings, b.alias: b}) for b in self.members if b.alias == left_alias]
                r_vals = [operand(right_ref, {**bindings, b.alias: b}) for b in self.members if b.alias == right_alias]
                feasible = evaluate_sibling_sum_runtime(l_vals, r_vals, op=group["op"])["satisfied"]
            else:
                agg = group.get("agg", "sum")
                op = group.get("op", "ge")
                limit = operand(col_ref(expression["left"]), bindings)
                if agg == "count":
                    members = [0] * len(self.members)
                else:
                    ref = col_ref(expression["right"]["arg"])
                    members = [operand(ref, {**bindings, binding.alias: binding}) for binding in self.members]
                feasible = evaluate_group_agg_runtime(limit, members, agg=agg, op=op)["satisfied"]
        else:
            bound = {ref: operand(ref, bindings) for ref in self.dtypes}
            feasible = evaluate_runtime_predicate(self.rule["expression"], bound, self.dtypes)
        return FactorValue(feasible, Fraction(0) if feasible else None)


@dataclass(frozen=True)
class ObjectivePlan:
    components: object
    domains: object
    unary_factors: tuple
    constraint_factors: tuple
    fixed_objective: object
    parameters: object
    domain_version: str
    objective_version: str
    input_versions: object
    upstream_digest: str
    output_digest: str
    stage_artifact: object


def _parameters(repair):
    return {"alpha": exact_parameter(repair["alpha"], "repair.alpha"),
            "beta": exact_parameter(repair["beta"], "repair.beta"),
            "gamma": exact_parameter(repair.get("gamma", 0.0), "repair.gamma"),
            "base_weights": {name: exact_parameter(v, name, positive=True) for name, v in repair["base_weights"].items()},
            "field_scales": {name: exact_parameter(v, name, positive=True) for name, v in repair["field_scales"].items()}}


def _column_cost(parameters, cell, dtype):
    name = f"{cell[0]}.{cell[2]}"
    weight = parameters["base_weights"].get(name, Fraction(1))
    scale = parameters["field_scales"].get(name, Fraction(1))
    scale *= 1000000 if dtype == "datetime" else NUMERIC_SCALE if dtype in {"integer", "numerical"} else 1
    return weight, scale


def _factor(context, instance, rule, domains):
    scope = cells_sorted(cell for cell in instance.business_cells if cell in domains)
    require(scope and instance.business_cells & context.mutable_cells == set(scope),
            "optimization_factor_coverage", f"Incomplete factor scope: {instance.id}", "blocked_input")
    aliases = {binding["alias"]: binding["table"] for binding in rule["bindings"]}
    refs = [f"{dependency['alias']}.{dependency['column']}" for dependency in rule["dependencies"]]
    refs.append(f"{rule['anchor_alias']}.{rule['anchor_column'].split('.')[1]}")
    dtypes = {ref: context.metadata["tables"][aliases[ref.split('.')[0]]]["columns"][ref.split('.')[1]]["sdtype"]
              for ref in refs}

    def values(cells):
        return _freeze({cell: runtime_value(current_value(context, cell), context.cell_registry[cell].dtype) for cell in cells})

    return ConstraintFactor("F_" + instance.id, instance.id, rule["id"], scope, instance.business_cells,
        rule, instance.bindings, instance.members, values(instance.business_cells - set(scope)),
        values(instance.read_cells - set(scope)), _freeze(dtypes), _freeze({cell: domains[cell] for cell in scope}))


def prepare_objective(context, components, *, expansion_round=0, expand_cells=None,
                      previous_domains=None) -> ObjectivePlan:
    """Prepare pure executable factors; never apply a candidate assignment."""
    inputs, upstream = dict(components.input_versions), components.output_digest
    partial = {"closure_cells": cell_records(context, components.closure_cells)}
    try:
        status(context, f"Validate inputs: {len(components.closure_cells)} closure cells, "
               f"{len(components.instance_ids)} business instances")
        context.budget.check()
        require(not components.fixed_boundary_conflicts, "fixed_boundary_conflict",
                "O4 fixed conflicts prohibit objective construction", "infeasible_candidate_domain")
        require(inputs == {**dict(context.versions), "current": digest(context.candidate_db)},
                "optimization_objective_source", "Current database or O1 versions changed after O4", "blocked_input")
        require(digest(context.config) == inputs["config"] and digest(context.metadata) == inputs["metadata"] and
                digest(context.accepted_constraints) == inputs["accepted_constraints"] and
                digest(plain(context.column_thresholds)) == inputs["column_thresholds"],
                "optimization_objective_source", "Metadata/config/rules/thresholds changed after O4", "blocked_input")
        repair = context.config["repair"]
        validate_repair_configuration(repair, context.metadata)
        parameters = _parameters(repair)
        col_names = sorted({f"{cell[0]}.{cell[2]}" for cell in components.closure_cells})
        need_density = parameters["gamma"] > 0 or int(repair.get("interior_candidates", 0)) > 0 or expansion_round > 0
        densities = build_column_densities(context, col_names) if need_density else {}
        status(context, "Inputs validated; enumerate and bind finite candidate domains")
        domains = build_domains(context, components, densities=densities,
                                expansion_round=expansion_round, expand_cells=expand_cells,
                                previous_domains=previous_domains)
        unary = []
        with Progress("Build unary factors", len(domains), "cells") as progress:
            for cell in cells_sorted(domains):
                context.budget.check()
                registered = context.cell_registry[cell]
                weight, scale = _column_cost(parameters, cell, registered.dtype)
                col_name = f"{cell[0]}.{cell[2]}"
                penalties = None
                if parameters["gamma"] > 0 and col_name in densities:
                    profile = densities[col_name]
                    penalties = _freeze({v: profile.penalty(v) for v in domains[cell].runtime_values})
                unary.append(UnaryFactor("U_" + digest(cell_id(cell)), cell, domains[cell], registered.original_value,
                    registered.runtime_value, weight, scale, parameters["alpha"], parameters["beta"],
                    parameters["gamma"], penalties))
                progress.update(detail=f"cell={cell_id(cell)}")
        rules = {rule["id"]: _freeze(rule) for rule in context.accepted_constraints}
        constraints = []
        with Progress("Build business factors", len(components.instance_ids), "instances") as progress:
            for iid in components.instance_ids:
                context.budget.check()
                instance = components.detection.instances.get(iid)
                constraints.append(_factor(context, instance, rules[instance.constraint_id], domains))
                progress.update(detail=f"constraint={instance.constraint_id} instance={iid}")
        require(len({f.factor_id for f in unary}) == len(domains) and
                len({f.instance_id for f in constraints}) == len(components.instance_ids),
                "optimization_factor_coverage", "Factors must cover each cell/instance exactly once", "blocked_input")
        fixed_cost, fixed_edits = Fraction(0), []
        outside = context.mutable_cells - components.closure_cells
        with Progress("Check fixed objective", len(outside), "cells") as progress:
            for cell in cells_sorted(outside):
                context.budget.check()
                registered = context.cell_registry[cell]
                value = runtime_value(current_value(context, cell), registered.dtype)
                if value != registered.runtime_value:
                    weight, scale = _column_cost(parameters, cell, registered.dtype)
                    cost = weight * (parameters["alpha"] + parameters["beta"] *
                                    _distance(value, registered.runtime_value, registered.dtype, scale))
                    fixed_cost += cost
                    fixed_edits.append({**cell_record(context, cell), "cost": cost})
                progress.update(detail=f"cell={cell_id(cell)} changed={len(fixed_edits)}")
        fixed = {"cost": fixed_cost, "outside_mutable_cells": len(outside), "changed_cells": fixed_edits,
                 "baseline": "D0", "current_digest": inputs["current"]}
        payload = objective_payload(context, domains, unary, constraints, fixed, parameters, inputs, show_progress=True)
        domain_version, objective_version = payload["domain_version"], payload["objective_version"]
        payload["resources"] = dict(context.budget.counters)
        path = context.paths["output"] / "objective_plan.json"
        status(context, f"Serialize, hash, save and freeze O5 artifact: {path}")
        with Progress("Save objective_plan.json", 1, "files") as progress:
            artifact = write_stage(context, "O5", payload, inputs, upstream)
            progress.update()
        saved_text = f"{path.stat().st_size / (1024 * 1024):.2f} MiB" if path.is_file() else "skipped"
        status(context, f"Objective ready: {len(domains)} domains, {len(unary)} unary factors, "
               f"{len(constraints)} business factors; saved={saved_text}")
        return ObjectivePlan(components, domains, tuple(unary), tuple(constraints), _freeze(fixed),
            _freeze(parameters), domain_version, objective_version, _freeze(inputs), upstream, artifact["output_digest"], artifact)
    except PipelineError as exc:
        error = exc if exc.status in {"blocked_input", "budget_exhausted", "infeasible_candidate_domain"} else (
            PipelineError("blocked_input", exc.code, str(exc)))
        write_stage(context, "O5", partial, inputs, upstream, failure=error)
        if error is exc:
            raise
        raise error from exc
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        error = PipelineError("blocked_input", "optimization_objective", str(exc))
        write_stage(context, "O5", partial, inputs, upstream, failure=error)
        raise error from exc


def objective_payload(context, domains, unary, constraints, fixed, parameters, inputs, *, show_progress=False):
    """Build the same deterministic artifact; only O5 preparation displays bars."""
    entries = sum(len(f.domain.runtime_values) for f in unary)
    if len(domains) > COMPACT_STAGE_CELL_LIMIT:
        if show_progress:
            status(context, f"Large closure ({len(domains)} cells, {len(constraints)} instances, {entries} entries): "
                            "streaming SHA-256 digests into compact objective_plan.json")
        domain_version = stream_digest(
            f"{cell_id(cell)}|{domain.dtype}|{domain.step}|{domain.search_scope}|{domain.runtime_values!r}"
            for cell, domain in domains.items()
        )
        objective_version = stream_digest((
            f"domains:{domain_version}",
            f"fixed:{plain_digest(fixed)}",
            f"parameters:{plain_digest(parameters)}",
            f"inputs:{plain_digest(inputs)}",
            *(
                f"U|{f.factor_id}|{cell_id(f.cell)}|{f.baseline!r}|{f.weight}|{f.runtime_scale}|{f.alpha}|{f.beta}|{f.gamma}|{len(f.domain.runtime_values)}"
                for f in unary
            ),
            *(
                f"C|{f.factor_id}|{f.instance_id}|{f.constraint_id}|{len(f.scope)}|{len(f.business_scope)}"
                for f in constraints
            ),
        ))
        context.budget.check()
        return plain({
            "compact": True,
            "domain_count": len(domains),
            "unary_factor_count": len(unary),
            "constraint_factor_count": len(constraints),
            "candidate_cost_entries": entries,
            "fixed_objective": fixed,
            "parameters": parameters,
            "domain_version": domain_version,
            "objective_version": objective_version,
        })
    domain_payload = []
    with Progress("Domain JSON records", len(domains), "cells", enabled=show_progress) as progress:
        for cell, domain in domains.items():
            context.budget.check()
            domain_payload.append({**cell_record(context, cell), "dtype": domain.dtype,
                "raw_values": domain.raw_values, "runtime_values": domain.runtime_values,
                "runtime_unit": "UTC_microseconds" if domain.dtype == "datetime" else
                                NUMERIC_UNIT if domain.dtype in {"integer", "numerical"} else domain.dtype,
                "runtime_step": domain.step, "conditions": domain.conditions, "search_scope": domain.search_scope})
            progress.update(detail=f"cell={cell_id(cell)}")
    # This count describes progress work only; it is not a candidate budget or limit.
    unary_payload = []
    with Progress("Exact candidate costs", entries, "entries", enabled=show_progress) as progress:
        for f in unary:
            costs = []
            detail = f"cell={cell_id(f.cell)} candidates={len(f.domain.runtime_values)}"
            for v in f.domain.runtime_values:
                context.budget.check()
                costs.append({"runtime_value": v, "feasible": True, "cost": f.evaluate({f.cell: v}).cost})
                progress.update(detail=detail)
            unary_payload.append({"factor_id": f.factor_id, "cell": cell_record(context, f.cell),
                "baseline_raw": f.baseline_raw, "baseline_runtime": f.baseline, "weight": f.weight,
                "runtime_scale": f.runtime_scale, "alpha": f.alpha, "beta": f.beta, "costs": costs})
    factor_payload = []
    with Progress("Business factor JSON records", len(constraints), "instances", enabled=show_progress) as progress:
        for f in constraints:
            context.budget.check()
            factor_payload.append({"factor_id": f.factor_id, "instance_id": f.instance_id, "constraint_id": f.constraint_id,
                "scope": cell_records(context, f.scope), "business_scope": cell_records(context, f.business_scope),
                "dtypes": f.dtypes, "expression": f.rule["expression"], "group": f.rule["group"],
                "bindings": [binding_record(context, b) for b in f.bindings],
                "members": [binding_record(context, b) for b in f.members],
                "fixed_runtime_values": value_records(context, f.fixed_values),
                "fixed_read_runtime_values": value_records(context, f.fixed_read_values),
                "satisfied_cost": Fraction(0), "violated_value": {"feasible": False, "cost": None}})
            progress.update(detail=f"constraint={f.constraint_id} instance={f.instance_id}")
    if show_progress:
        status(context, "Compute domain and objective digests, then convert exact values to JSON records")
    context.budget.check()
    domain_version = plain_digest(domain_payload)
    objective_version = plain_digest({"domains": domain_version, "unary": unary_payload,
        "constraints": factor_payload, "fixed_objective": fixed, "parameters": parameters, "inputs": inputs})
    payload = {"domains": domain_payload, "unary_factors": unary_payload, "constraint_factors": factor_payload,
        "fixed_objective": fixed, "parameters": parameters, "domain_version": domain_version,
        "objective_version": objective_version}
    result = plain(payload)
    context.budget.check()
    if show_progress:
        status(context, f"Objective JSON records ready: {entries} candidate-cost entries")
    return result
