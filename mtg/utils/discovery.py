"""Shared orchestration for multi-round Analysis candidate discovery."""

from ..analysis_discovery import discover_candidates, proposed_query_scope
from .constraints import constraint_subsumes, prune_subsumed_constraints
from .core import PipelineError, require
from .dependency import STRUCTURAL, constraint_signature
from .validation import verify_database


def _verified_status(report, max_violation_rate=0.0):
    if not isinstance(report, dict):
        return None
    status = report.get("status")
    if status != "ok":
        return status
    vr = report.get("violation_rate")
    return "accepted" if vr is not None and vr <= max_violation_rate else "counterexamples"


def discover_candidates_and_expand_queries(
        llm, config, visible, metadata, join_graph, scopes, samples,
        candidates, diagnostics, sample_scope, single_scm):
    """Mutate the supplied discovery state and return the query proposal log."""
    discovery = config["discovery"]
    query_log = []
    if not discovery.get("llm_enabled", False):
        return query_log

    rounds = discovery.get("max_rounds", 3)
    query_budget = discovery.get("max_llm_queries", 4)
    include_schema = discovery.get("include_schema_constraints", True)
    require(type(rounds) is int and rounds > 0,
            "discovery_rounds", "max_rounds must be positive")
    require(type(query_budget) is int and query_budget >= 0,
            "discovery_queries", "max_llm_queries must be nonnegative")
    seen_queries = {(scope["anchor_table"], scope["sql"].strip()) for scope in scopes}
    known = {constraint_signature(candidate): candidate for candidate in candidates}
    known_reports = {}
    added_queries = 0
    for sample in samples:
        history = []
        for round_index in range(rounds):
            known_ids = [
                candidate["id"] for candidate in known.values()
                if include_schema or candidate.get("type") not in STRUCTURAL
            ]
            scoped_known = []
            for candidate in known.values():
                if not (candidate.get("anchor_column")
                        and candidate["anchor_table"] == sample["scope"]["anchor_table"]):
                    continue
                report = known_reports.get(candidate["id"])
                status = _verified_status(report, float(discovery.get("max_violation_rate", 0.0))) or candidate.get("status")
                scoped_known.append({**candidate, "status": status, "validation_report": report})
            scoped_known = prune_subsumed_constraints(scoped_known)
            proposed, errors, query_proposals = discover_candidates(
                llm, metadata, sample, history, round_index, join_graph,
                single_scm, known_ids, scoped_known, discovery_policy=discovery)
            diagnostics.extend(errors)
            for item in query_proposals:
                record = {"proposal": item, "from_scope": sample["scope"]["scope_id"],
                          "round": round_index}
                try:
                    require(added_queries < query_budget, "llm_query_budget",
                            "Run-wide query expansion budget exhausted", "budget_exhausted")
                    extra = proposed_query_scope(
                        item, metadata, join_graph, sample["scope"]["anchor_table"],
                        llm.model, llm.prompt_version)
                    identity = (extra["anchor_table"], extra["sql"].strip())
                    require(identity not in seen_queries, "llm_query_duplicate",
                            "Query already scheduled", "duplicate")
                    extra_sample = sample_scope(extra)
                    seen_queries.add(identity)
                    added_queries += 1
                    scopes.append(extra)
                    samples.append(extra_sample)
                    record.update(status="accepted", scope_id=extra["scope_id"])
                except PipelineError as exc:
                    record.update(exc.as_dict())
                query_log.append(record)
            accepted_known = [
                existing for existing in known.values()
                if _verified_status(known_reports.get(existing["id"])) == "accepted"
            ]
            unique = []
            for candidate in proposed:
                key = constraint_signature(candidate)
                if key in known:
                    existing = known[key]
                    existing["source"].extend(source for source in candidate["source"]
                                              if source not in existing["source"])
                    continue
                if any(constraint_subsumes(existing, candidate) for existing in accepted_known):
                    continue
                unique.append(candidate)
                known[key] = candidate
            proposed = unique
            if not proposed:
                if errors:
                    history.append({"candidates": [], "reports": {}, "errors": errors})
                    continue
                break
            candidates.extend(proposed)
            reports = verify_database(
                visible, metadata, proposed, config["validation"])["reports"]
            known_reports.update(reports)
            history.append({"candidates": proposed, "reports": reports, "errors": errors})
    return query_log
