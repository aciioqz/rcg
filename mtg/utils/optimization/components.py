"""O4: complete instance closure, actual cell DAG and independent repair components."""
from collections import defaultdict, deque
from dataclasses import dataclass

from ..core import PipelineError, digest, require
from ..single_scm import topological_order_or_break_cycles
from .detection import _check_structure
from .initialization import _freeze
from .stages import (COMPACT_STAGE_CELL_LIMIT, cell_id, cell_record, cell_records, cells_sorted,
                     current_value, instance_record, stream_digest, write_stage)


@dataclass(frozen=True)
class CellEdge:
    source: tuple
    target: tuple
    constraint_id: str
    instance_id: str


@dataclass(frozen=True)
class CellGraph:
    nodes: tuple
    edges: tuple
    topological_order: tuple
    graph_digest: str


@dataclass(frozen=True)
class RepairComponent:
    component_id: str
    mutable_cells: frozenset
    instance_ids: tuple
    readonly_business_cells: frozenset
    read_cells: frozenset


@dataclass(frozen=True)
class ComponentSet:
    detection: object
    seed_cells: frozenset
    closure_cells: frozenset
    instance_ids: tuple
    cell_graph: CellGraph
    components: tuple
    fixed_checks: tuple
    fixed_boundary_conflicts: tuple
    scope_report: object
    input_versions: object
    upstream_digest: str
    output_digest: str
    stage_artifact: object


def _graph(context, detection, instances, rules):
    templates = {(edge["source"], edge["target"], cid)
                 for edge in detection.static_plan.column_graph.edges for cid in edge["constraint_ids"]}
    nodes, edges = set(), []
    for instance in instances:
        context.budget.check()
        nodes.update(instance.business_cells)
        rule = rules[instance.constraint_id]
        roles = {binding.alias: binding for binding in instance.bindings}
        group = rule.get("group")
        if group and group.get("kind") == "cross_sibling":
            left_alias, right_alias = group["left_alias"], group["right_alias"]
            dep = rule["dependencies"][0]
            anchor_col = rule["anchor_column"].split(".")[1]
            left_cells = [(m.table, m.primary_key, dep["column"]) for m in instance.members if m.alias == left_alias]
            right_cells = [(m.table, m.primary_key, anchor_col) for m in instance.members if m.alias == right_alias]
            if left_cells and right_cells:
                pivot = right_cells[0]
                for src in left_cells:
                    edges.append(CellEdge(src, pivot, rule["id"], instance.id))
            continue
        if group and group.get("agg") == "count":
            continue
        role_sets = [{**roles, member.alias: member} for member in instance.members] if instance.members else [roles]
        for role in role_sets:
            context.budget.check()
            if rule["anchor_alias"] not in role:  # Empty SUM still has its parent node and factor.
                continue
            anchor = role[rule["anchor_alias"]]
            target = (anchor.table, anchor.primary_key, rule["anchor_column"].split(".")[1])
            for dependency in rule["dependencies"]:
                source_ref = f"{dependency['table']}.{dependency['column']}"
                require((source_ref, rule["anchor_column"], rule["id"]) in templates,
                        "optimization_cell_template", f"Missing static edge for {rule['id']}", "blocked_input")
                if dependency["alias"] not in role:
                    continue
                binding = role[dependency["alias"]]
                source = (binding.table, binding.primary_key, dependency["column"])
                require({source, target} <= instance.business_cells, "optimization_cell_binding",
                        f"Invalid physical endpoints in {instance.id}", "blocked_input")
                edges.append(CellEdge(source, target, rule["id"], instance.id))
    ordered_nodes = cells_sorted(nodes)
    edges.sort(key=lambda e: (cell_id(e.source), cell_id(e.target), e.constraint_id, e.instance_id))
    names = {cell_id(cell): cell for cell in ordered_nodes}
    order, _, _ = topological_order_or_break_cycles(
        names, [(cell_id(e.source), cell_id(e.target)) for e in edges])
    if len(ordered_nodes) > COMPACT_STAGE_CELL_LIMIT:
        graph_digest = stream_digest((
            *(f"N|{name}" for name in names),
            *(f"E|{cell_id(e.source)}|{cell_id(e.target)}|{e.constraint_id}|{e.instance_id}" for e in edges),
        ))
    else:
        graph_digest = digest({"nodes": list(names), "edges": [
            [cell_id(e.source), cell_id(e.target), e.constraint_id, e.instance_id] for e in edges]})
    return CellGraph(ordered_nodes, tuple(edges), tuple(names[name] for name in order), graph_digest)


def build_repair_components(context, detection, *, on_phase=None) -> ComponentSet:
    """Follow all incident instances, irrespective of satisfaction or DAG direction."""
    if on_phase is not None:
        on_phase("snapshot_digest")
    inputs = {**dict(context.versions), "current": digest(context.candidate_db)}
    upstream = None
    compact_seed = len(detection.seed_cells) > COMPACT_STAGE_CELL_LIMIT
    partial = ({"seed_cell_count": len(detection.seed_cells), "compact": True}
               if compact_seed else {"seed_cells": cell_records(context, detection.seed_cells)})
    try:
        context.budget.check()
        require(detection.initial_report["input_versions"] == dict(context.versions),
                "optimization_components_source", "O3 input versions differ from O1", "blocked_input")
        require(digest(context.config) == context.versions["config"] and
                digest(context.metadata) == context.versions["metadata"] and
                digest(context.accepted_constraints) == context.versions["accepted_constraints"],
                "optimization_components_source", "O1 metadata/config/rules changed", "blocked_input")
        rules = {rule["id"]: rule for rule in context.accepted_constraints}
        require(len(rules) == len(context.accepted_constraints), "optimization_components_source",
                "Accepted IDs must be unique", "blocked_input")
        if on_phase is not None:
            on_phase("validate_structure")
        _check_structure(context, context.budget.check)
        for cell, registered in context.cell_registry.items():
            context.budget.check()
            require(cell in context.mutable_cells or current_value(context, cell) == registered.original_value,
                    "optimization_permissions", f"Unauthorized current value: {cell_id(cell)}", "blocked_input")
        require(not detection.candidate_digest or detection.candidate_digest == inputs["current"],
                "optimization_components_source", "Stale O3 detection snapshot", "blocked_input")
        if on_phase is not None:
            on_phase("validate_instances")
        materialized = detection.instances.materialized()
        for instance in materialized:
            context.budget.check()
            require(instance.constraint_id in rules and all(
                current_value(context, cell) == value for cell, value in instance.actual_values.items()),
                "optimization_components_source", f"Stale or unknown O3 instance: {instance.id}", "blocked_input")
        if on_phase is not None:
            on_phase("upstream_digest")
        violated_instances = tuple(detection.instances.get(iid) for iid in detection.violated_instance_ids)
        if compact_seed or len(violated_instances) > COMPACT_STAGE_CELL_LIMIT:
            upstream = stream_digest((
                f"inputs:{digest(inputs)}",
                f"tg:{detection.static_plan.table_graph.graph_digest}",
                f"cg:{detection.static_plan.column_graph.graph_digest}",
                f"init:{digest(detection.initial_report)}",
                *(f"V|{iid}" for iid in sorted(detection.violated_instance_ids)),
                *(f"S|{cell_id(c)}" for c in cells_sorted(detection.seed_cells)),
            ))
        else:
            upstream = digest({"input_versions": inputs,
                "table_graph": detection.static_plan.table_graph.graph_digest,
                "column_graph": detection.static_plan.column_graph.graph_digest,
                "initial_report": detection.initial_report,
                "violated_instances": [instance_record(context, i) for i in sorted(violated_instances, key=lambda i: i.id)],
                "seeds": partial["seed_cells"]})
        require(detection.seed_cells <= context.mutable_cells, "optimization_components_seed",
                "O3 seeds must all be authorized", "blocked_input")
        fixed = ()
        conflicts = tuple(i for i in violated_instances if not (i.business_cells & context.mutable_cells))
        if conflicts:
            partial["fixed_boundary_conflicts"] = [instance_record(context, i) for i in conflicts]
            partial["scope_report"] = {"unique_seed_cells": len(detection.seed_cells),
                "fixed_boundary_conflicts": len(conflicts), "resources": dict(context.budget.counters)}
            raise PipelineError("infeasible_candidate_domain", "fixed_boundary_conflict",
                                f"{len(conflicts)} violated instances have no authorized business cell")

        if on_phase is not None:
            on_phase("expand_closure")
        closure, included, read_cells, scope_rows, reasons, reason_count = set(detection.seed_cells), {}, set(), set(), [], 0
        queue = deque(cells_sorted(closure))
        while queue:
            context.budget.check()
            cell = queue.popleft()
            for instance in detection.instances.for_cell(cell):
                context.budget.check()
                if instance.id in included:
                    continue
                included[instance.id] = instance
                read_cells.update(instance.read_cells | instance.business_cells)
                scope_rows.update((c[0], c[1]) for c in instance.read_cells | instance.business_cells)
                context.budget.counters["scope_rows"] = len(scope_rows)
                require(len(scope_rows) <= context.budget.limits["max_scope_rows"], "optimization_max_scope_rows",
                        "Complete read scope exceeds max_scope_rows", "budget_exhausted")
                for related in cells_sorted(instance.business_cells & context.mutable_cells):
                    if related not in closure:
                        closure.add(related)
                        queue.append(related)
                        reason_count += 1
                        if len(closure) <= COMPACT_STAGE_CELL_LIMIT:
                            reasons.append({"cell": cell_record(context, related), "via_cell": cell_record(context, cell),
                                            "instance_id": instance.id, "constraint_id": instance.constraint_id})

        if on_phase is not None:
            on_phase("cell_graph")
        instances = tuple(included[iid] for iid in sorted(included))
        graph = _graph(context, detection, instances, rules)
        if on_phase is not None:
            on_phase("connected_components")
        adjacency = {cell: set() for cell in closure}
        for instance in instances:
            variables = cells_sorted(instance.business_cells & context.mutable_cells)
            require(set(variables) <= closure and variables, "optimization_components_coverage",
                    f"Incomplete mutable scope in {instance.id}", "blocked_input")
            first = variables[0]
            for cell in variables[1:]:
                adjacency[first].add(cell)
                adjacency[cell].add(first)
        groups, unseen = [], set(closure)
        for first in cells_sorted(closure):
            if first not in unseen:
                continue
            context.budget.check()
            group, pending = {first}, deque([first])
            unseen.remove(first)
            while pending:
                context.budget.check()
                for other in cells_sorted(adjacency[pending.popleft()] & unseen):
                    unseen.remove(other)
                    group.add(other)
                    pending.append(other)
            # Keep the complete audit scope. The joint solve limit applies after reduction.
            groups.append(frozenset(group))
        if on_phase is not None:
            on_phase("assign_instances")
        ownership = {cell: index for index, group in enumerate(groups) for cell in group}
        group_instances = defaultdict(list)
        for instance in instances:
            owners = {ownership[cell] for cell in instance.business_cells & closure}
            require(len(owners) == 1, "optimization_components_coverage",
                    f"Instance spans independent components: {instance.id}", "blocked_input")
            group_instances[next(iter(owners))].append(instance)
        components = []
        for index, group in enumerate(groups):
            attached = group_instances[index]
            business = frozenset(c for i in attached for c in i.business_cells)
            reads = frozenset(c for i in attached for c in i.read_cells | i.business_cells)
            components.append(RepairComponent("C_" + digest([cell_id(c) for c in cells_sorted(group)]),
                group, tuple(i.id for i in attached), business - group, reads))
        if on_phase is not None:
            on_phase("summarize")
        context.budget.counters["component_cells"] = max(map(len, groups), default=0)
        context.budget.counters["closure_cells"] = len(closure)
        compact = len(closure) > COMPACT_STAGE_CELL_LIMIT
        report = {"unique_seed_cells": len(detection.seed_cells), "closure_cells": len(closure),
            "closure_instances": len(instances), "components": len(components),
            "component_sizes": [len(c.mutable_cells) for c in components] if not compact else {
                "count": len(components), "max": max((len(c.mutable_cells) for c in components), default=0)},
            "readonly_business_cells": len(set(graph.nodes) - closure), "scope_rows": len(scope_rows),
            "fixed_checks": len(fixed), "fixed_boundary_conflicts": 0,
            "mutable_columns": context.config["repair"]["mutable_columns"],
            "immutable_columns": context.config["repair"]["immutable_columns"],
            "expansion_reasons": reasons if not compact else {"count": reason_count},
            "resources": dict(context.budget.counters)}
        if compact:
            topo_digest = stream_digest(cell_id(c) for c in graph.topological_order)
            components_digest = stream_digest(
                f"{c.component_id}|{len(c.mutable_cells)}|{len(c.instance_ids)}"
                for c in components
            )
            payload = {
                "compact": True,
                "seed_cell_count": len(detection.seed_cells),
                "violated_instance_count": len(violated_instances),
                "closure_cell_count": len(closure),
                "instance_count": len(instances),
                "cell_graph": {
                    "node_count": len(graph.nodes),
                    "edge_count": len(graph.edges),
                    "topological_order_digest": topo_digest,
                    "graph_digest": graph.graph_digest,
                },
                "component_count": len(components),
                "components_digest": components_digest,
                "fixed_checks_count": len(fixed),
                "fixed_boundary_conflicts": [],
                "scope_report": report,
            }
        else:
            associations = defaultdict(list)
            for instance in instances:
                for cell in instance.business_cells:
                    associations[cell].append(instance)
            payload = {**partial, "closure_cells": cell_records(context, closure), "instance_ids": sorted(included),
                "instances": [instance_record(context, i) for i in instances],
                "cell_graph": {"nodes": [{**cell_record(context, c), "name": cell_id(c),
                    "mutable": c in closure, "constraint_ids": sorted({i.constraint_id for i in associations[c]}),
                    "instance_ids": sorted(i.id for i in associations[c])} for c in graph.nodes],
                    "edges": [{"source": cell_record(context, e.source), "target": cell_record(context, e.target),
                               "constraint_id": e.constraint_id, "instance_id": e.instance_id} for e in graph.edges],
                    "topological_order": [cell_record(context, c) for c in graph.topological_order],
                    "graph_digest": graph.graph_digest},
                "components": [{"component_id": c.component_id, "mutable_cells": cell_records(context, c.mutable_cells),
                    "instance_ids": c.instance_ids, "readonly_business_cells": cell_records(context, c.readonly_business_cells),
                    "read_cells": cell_records(context, c.read_cells)} for c in components],
                "fixed_checks": [instance_record(context, i) for i in fixed],
                "fixed_boundary_conflicts": [], "scope_report": report}
        if on_phase is not None:
            on_phase("stage_artifact")
        artifact = write_stage(context, "O4", payload, inputs, upstream)
        return ComponentSet(detection, detection.seed_cells, frozenset(closure), tuple(sorted(included)), graph,
            tuple(components), tuple(i.id for i in fixed), (), _freeze(report), _freeze(inputs),
            upstream, artifact["output_digest"], artifact)
    except PipelineError as exc:
        error = exc if exc.status in {"blocked_input", "budget_exhausted", "infeasible_candidate_domain"} else (
            PipelineError("blocked_input", exc.code, str(exc)))
        write_stage(context, "O4", partial, inputs, upstream, failure=error)
        if error is exc:
            raise
        raise error from exc
    except (KeyError, TypeError, ValueError, OSError) as exc:
        error = PipelineError("blocked_input", "optimization_components", str(exc))
        write_stage(context, "O4", partial, inputs, upstream, failure=error)
        raise error from exc
