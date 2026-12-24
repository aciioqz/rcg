from .analysis_discovery import (DISCOVER_TASK, discover_candidates,
                                 proposed_query_scope,
                                 summarize_validation_report_for_llm,
                                 validate_candidate_joins)
from .orchestrator import MTGOrchestrator
from .utils.constraints import (assign_constraint_weight, extract_schema_constraints,
                                integrate_constraints, normalize_ir)
from .utils.core import PipelineError, read_json, require, write_json
from .utils.discovery import discover_candidates_and_expand_queries as run_candidate_discovery
from .utils.dependency import expression_columns, normalize_business_constraint, validate_table_dag
from .utils.llm import LCATSLLM
from .utils.single_scm import prepare_single_scm, schema_only_scm
from .utils.run_logging import log_step
from .utils.sampling import JoinIndex, attach_join_preview, sample_relational_context
from .utils.validation import verify_database
from .utils.workload import extract_discovery_scopes, load_workload_directory


def assess_counterexamples(llm, constraint, report, *, max_witnesses=20):
    # TODO[C-04]: Anomaly labels are observational only; no deletion/exclusion/promotion.
    bounded_report = summarize_validation_report_for_llm(
        report, max_witnesses=max_witnesses, include_witnesses=True)
    if isinstance(report.get("violated_row_ids"), list):
        bounded_report["violated_row_ids"] = report["violated_row_ids"][:max_witnesses]
    if isinstance(report.get("violated_group_ids"), list):
        bounded_report["violated_group_ids"] = report["violated_group_ids"][:max_witnesses]
    response = llm.ask(
        'Assess the supplied counterexamples. Return {"anomaly_label": "plausible|anomalous|uncertain", '
        '"reason": "...", "affected_rows": ["internal row id"]}. Never request edits.',
        {"constraint": constraint, "report": bounded_report})
    require(response.get("anomaly_label") in {"plausible", "anomalous", "uncertain"},
            "anomaly_output", "Invalid anomaly label", "llm_error")
    require(isinstance(response.get("affected_rows"), list) and
            set(response["affected_rows"]) <= (set(report["violated_row_ids"]) | set(report.get("violated_group_ids", []))),
            "anomaly_output", "Unknown affected row IDs", "llm_error")
    return {**response, "constraint_id": constraint["id"], "model": llm.model,
            "prompt_version": llm.prompt_version, "original_violation_rate": report["violation_rate"],
            "action": "record_only"}


def run_analysis_module(orchestrator: MTGOrchestrator):
    """Run the complete Analysis flow with state owned by one orchestrator.

    Flow:
    1. Load metadata, train/test views and workload configuration.
    2. Validate direction policy, freeze single_scm, then build discovery scopes.
    3. Sample relational contexts and attach JOIN evidence.
    4. Extract schema constraints and discover LLM candidates/new queries.
    5. Persist discovery artifacts and validate every candidate on full train data.
    6. Assess counterexamples, integrate constraints, assign weights and export the IR.

    Output: candidates, integrated constraints, accepted constraints, validation
    audit, single_scm and discovery-query counts.
    """
    # 1. Load shared Analysis inputs through MTGOrchestrator.
    # Output: config, dataset_dir, metadata, train/test views, Join Graph and artifacts.
    if not hasattr(orchestrator, "config"):
        orchestrator.prepare_inputs()
    config = orchestrator.config
    dataset_dir = orchestrator.dataset_dir
    metadata = orchestrator.metadata
    join_graph = orchestrator.join_graph
    artifacts = orchestrator.artifacts
    diagnostics = orchestrator.manifest["diagnostics"]

    discovery = config["discovery"]

    # Mode 1 (DP-Preserving Post-Processing): strictly isolate private train data.
    if discovery.get("mode", "standard") == "dp_postprocess":
        with log_step("analysis.dp_postprocess_mode"):
            single_scm = schema_only_scm(metadata)
            external_path = discovery.get("external_constraints_path")
            external_raw = read_json(external_path) if external_path else []
            require(isinstance(external_raw, list), "dp_external_constraints",
                    "external_constraints_path must point to a JSON array")
            # For public intra-table directional rules with explicit anchor_column, seed public SCM edges.
            for item in external_raw:
                if isinstance(item, dict) and item.get("type") == "order" and item.get("anchor_column"):
                    tbl = item.get("anchor_table")
                    anchor_col = item["anchor_column"]
                    if tbl in single_scm["tables"]:
                        refs = expression_columns(item.get("expression"))
                        for ref in refs:
                            col = ref.split(".")[-1]
                            src = f"{tbl}.{col}"
                            if src != anchor_col and src in single_scm["tables"][tbl]["nodes"]:
                                edges = single_scm["tables"][tbl]["edges"]
                                if not any(e["source"] == src and e["target"] == anchor_col for e in edges):
                                    edges.append({"source": src, "target": anchor_col, "confidence": 1.0,
                                                  "reason": "public_external_rule_direction"})
            write_json(artifacts.path("single_scm.json"), single_scm)
            orchestrator.single_scm = single_scm
            schema_rules = extract_schema_constraints(metadata)
            constraints = list(schema_rules) if discovery.get("include_schema_constraints", True) else []
            for item in external_raw:
                normalized = normalize_ir(item, metadata)
                normalized = normalize_business_constraint(normalized, metadata, join_graph, single_scm)
                normalized["status"] = "accepted"
                normalized["hardness"] = normalized.get("hardness") if normalized.get("hardness") != "unresolved" else "hard"
                constraints.append(normalized)
            write_json(artifacts.path("constraints.ir.json"), constraints)
            accepted = [c for c in constraints if c["status"] == "accepted"]
            return {"candidates": constraints, "constraints": constraints, "accepted": accepted,
                    "single_scm": single_scm, "diagnostics": diagnostics,
                    "audit": {"status": "skipped_dp_mode", "feasible": True, "reports": {}},
                    "query_counts": {"join_graph": 0, "workload": 0, "llm_query": 0}}
    visible = orchestrator.views["train"]

    # 2. Validate discovery settings and build graph/workload discovery scopes.
    # Output: workload queries, discovery scopes and SQL diagnostics.
    with log_step("analysis.validate_discovery_config"):
        require(discovery.get("use_where_business_filters", False) is False,
                "C-10", "WHERE discovery disabled", "unsupported")
        require(discovery.get("frequency_mode", "exact_sql_text") == "exact_sql_text",
                "C-10", "Only exact SQL text frequency supported", "unsupported")
        require(discovery.get("workload_role", "relation_scope") == "relation_scope",
                "C-10", "Only relation_scope workload role supported", "unsupported")

    llm = LCATSLLM(config.get("confidence"))
    with log_step("analysis.prepare_dependency_order"):
        validate_table_dag(metadata, join_graph)
        try:
            single_scm = prepare_single_scm(
                metadata, visible, llm, discovery,
                output_path=artifacts.path("single_scm.json"))
        finally:
            write_json(artifacts.path("llm_usage.json"), llm.usage)
            write_json(artifacts.path("llm_raw_output.json"), getattr(llm, "raw_outputs", []))
        orchestrator.single_scm = single_scm

    with log_step("analysis.load_workload_and_build_scopes"):
        workload_relative = config.get("workload")
        workload_path = dataset_dir / workload_relative if workload_relative else None
        queries = load_workload_directory(workload_path)
        scopes, sql_errors = extract_discovery_scopes(
            queries, metadata,
            join_graph=join_graph, max_join_hops=discovery.get("max_join_hops", 2))
        diagnostics.extend(sql_errors)
        write_json(artifacts.path("workload.json"), queries)

    # 3. Sample related rows and attach bounded JOIN evidence for every scope.
    # Output: relational samples with anchor/linked/supplemental rows and joined_evidence.
    join_index = JoinIndex(visible)

    def make_sample(scope):
        context = sample_relational_context(
            visible, metadata, scope, config["target_tables"], discovery,
            join_graph=join_graph, join_index=join_index)
        return attach_join_preview(context, metadata, discovery)

    with log_step("analysis.sample_relational_context", scope_count=len(scopes)):
        samples = [make_sample(scope) for scope in scopes]

    # 4. Normalize Schema declarations into the initial candidate set.
    # Output: metadata PK/FK candidates.
    query_log = []
    with log_step("analysis.normalize_declared_constraints"):
        schema_rules = extract_schema_constraints(metadata)
        # TODO: Optional user inequalities will be supplied to the LLM in a future change.
        candidates = schema_rules
        require(len({c["id"] for c in candidates}) == len(candidates),
                "constraint_id", "Duplicate rule IDs")

    # 5. Discover LLM candidates and expand validated queries across rounds.
    # Output: updated candidates/scopes/samples and a query-proposal audit log.
    if discovery.get("llm_enabled", False):
        with log_step("analysis.llm_discovery", initial_scope_count=len(scopes)):
            query_log = run_candidate_discovery(
                llm, config, visible, metadata, join_graph, scopes, samples,
                candidates, diagnostics, make_sample, single_scm)
    else:
        query_log = run_candidate_discovery(
            llm, config, visible, metadata, join_graph, scopes, samples,
            candidates, diagnostics, make_sample, single_scm)
    write_json(artifacts.path("llm_usage.json"), llm.usage)
    write_json(artifacts.path("llm_raw_output.json"), getattr(llm, "raw_outputs", []))

    # 6. Persist the complete discovery evidence and candidate set.
    # Output: workload/scopes/samples/discovery_queries/query_proposals/candidates JSON.
    with log_step("analysis.persist_discovery_artifacts"):
        write_json(artifacts.path("scopes.json"), {"scopes": scopes, "diagnostics": sql_errors})
        write_json(artifacts.path("samples.json"), samples)
        write_json(artifacts.path("discovery_queries.json"), [
            {"sql_id": s["scope_id"], "sql": s["sql"], "origin": s["query_origin"],
             "anchor_table": s["anchor_table"], "anchor_alias": s["anchor_alias"], "source": s["source"]}
            for s in scopes])
        write_json(artifacts.path("query_proposals.json"), query_log)
        write_json(artifacts.path("candidates.json"), candidates)
        write_json(artifacts.path("discovery_diagnostics.json"), diagnostics)

    # 7. Validate every candidate against the complete train database.
    # Output: validation audit, reports, witnesses and violation rates.
    with log_step("analysis.validate_candidates", candidate_count=len(candidates)):
        initial_audit = verify_database(visible, metadata, candidates, config["validation"])
        write_json(artifacts.path("validation.json"), initial_audit)

    # 8. Optionally label counterexamples without modifying source data.
    # Output: record-only anomaly assessments.
    with log_step("analysis.assess_counterexamples",
                  enabled=discovery.get("assess_anomalies", False)):
        anomaly_results = []
        if discovery.get("assess_anomalies", False):
            for candidate in candidates:
                report = initial_audit["reports"][candidate["id"]]
                if report["status"] == "ok" and (report["violated_row_ids"] or report.get("violated_group_ids")):
                    anomaly_results.append(assess_counterexamples(llm, candidate, report))
        write_json(artifacts.path("anomalies.json"), anomaly_results)
        write_json(artifacts.path("llm_usage.json"), llm.usage)
        write_json(artifacts.path("llm_raw_output.json"), getattr(llm, "raw_outputs", []))

    # TODO 约束的权重之类的内容，还没有审核
    # 9. Integrate equivalent constraints and assign configured priority weights.
    # Output: constraints IR, accepted subset and per-constraint weight diagnostics.
    with log_step("analysis.integrate_constraints_and_weights"):
        include_schema = discovery.get("include_schema_constraints", True)
        require(type(include_schema) is bool, "discovery_schema_constraints",
                "discovery.include_schema_constraints must be a boolean")
        constraints = integrate_constraints(
            candidates, initial_audit["reports"], discovery.get("acceptance_policy"),
            include_schema_constraints=include_schema,
            max_violation_rate=discovery.get("max_violation_rate", 0.0))
        weight_results = {}
        for constraint in constraints:
            try:
                weighted = assign_constraint_weight(constraint, config.get("constraint_weight"))
            except PipelineError as exc:
                weighted = {**exc.as_dict(), "weight": None}
            constraint["weight"] = weighted["weight"]
            weight_results[constraint["id"]] = weighted
        write_json(artifacts.path("constraints.ir.json"), constraints)
        write_json(artifacts.path("constraint_weights.json"), weight_results)

    # 10. Return the Analysis contract consumed by later stages.
    accepted = [c for c in constraints if c["status"] == "accepted"]
    return {"candidates": candidates, "constraints": constraints, "accepted": accepted,
            "single_scm": single_scm,
            "diagnostics": diagnostics,
            "audit": initial_audit,
            "query_counts": {origin: sum(s["query_origin"] == origin for s in scopes)
                             for origin in ("join_graph", "workload", "llm_query")}}



if __name__ == "__main__":
    orchestrator = MTGOrchestrator("order1000", "analysis")
