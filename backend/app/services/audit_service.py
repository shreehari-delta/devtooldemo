"""Orchestration service for full code audits combining inference, explanation, and history."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Optional

from backend.app.config import settings
from backend.app.core.logging import get_logger
from backend.app.database import db
from backend.app.models.registry import registry
from backend.app.pipeline.joern_adapter import joern_available
from backend.app.services.counterfactual import compute_counterfactual_edge_mask
from backend.app.services.explanation import explain_prediction
from backend.app.services.inference import run_model_on_source
from backend.app.services.local_rag import selective_rag_lookup
from backend.app.services.secret_firewall import sanitize_context

logger = get_logger("causalgate.audit_service")


def execute_full_audit(
    *,
    source: str,
    language: str = "c",
    model_name: str = "causalgate",
    alpha: float = 0.05,
    include_explanation: bool = True,
    explanation_method: str = "gradient",
    retain_source: Optional[bool] = None,
    request_id: str = "",
) -> Dict[str, Any]:
    """Run authoritative model inference, optional graph explanation, and persist audit metadata."""
    inf = run_model_on_source(
        source,
        language=language,
        model_name=model_name,
        alpha=alpha,
    )
    code_graph = inf["code_graph"]
    data = inf["data"]

    if include_explanation:
        try:
            explanation = explain_prediction(
                code_graph,
                data,
                source,
                model_name=model_name,
                method=explanation_method,
            )
            if (
                explanation.get("counterfactual") is None
                and (inf["verdict"] != "SAFE" or len(inf["static_rule_findings"]) > 0)
                and model_name != "bow_mlp"
            ):
                try:
                    reg = registry.get_ready_model(model_name)
                    if reg.model is not None:
                        explanation["counterfactual"] = compute_counterfactual_edge_mask(
                            reg.model,
                            code_graph,
                            data,
                            threshold=float(inf["threshold"]),
                        )
                except Exception as cf_exc:
                    explanation.setdefault("warnings", []).append(
                        f"Counterfactual trace unavailable: {cf_exc}"
                    )
        except Exception as exc:
            explanation = {
                "available": False,
                "method": "unavailable",
                "warnings": [f"Explanation unavailable: {exc}"],
                "disclaimer": "Explanation failed; prediction remains from the actual model.",
                "node_scores": [],
                "edge_scores": [],
                "line_scores": {},
                "suspicious_lines": [],
                "important_nodes": [],
                "important_edges": [],
                "trigger_subgraph_nodes": [],
            }
    else:
        explanation = {
            "available": False,
            "method": "skipped",
            "warnings": [],
            "disclaimer": "Explanation skipped by request.",
            "node_scores": [],
            "edge_scores": [],
            "line_scores": {},
            "suspicious_lines": [],
            "important_nodes": [],
            "important_edges": [],
            "trigger_subgraph_nodes": [],
        }

    node_scores = explanation.get("node_scores") or []
    edge_scores = explanation.get("edge_scores") or []
    alpha_c = inf["alpha_c"] or []
    alpha_s = inf["alpha_s"] or []

    graph_nodes = []
    for idx, n in enumerate(code_graph.nodes):
        graph_nodes.append(
            {
                "node_id": n["node_id"],
                "node_type": n["node_type"],
                "ts_type": n["ts_type"],
                "token_repr": n["token_repr"],
                "start_line": n["start_line"],
                "end_line": n["end_line"],
                "start_col": n["start_col"],
                "end_col": n["end_col"],
                "ast_depth": n["ast_depth"],
                "cfg_depth": n["cfg_depth"],
                "degree": n["degree"],
                "kb_risk": n["kb_risk"],
                "kb_rule_ids": n["kb_rule_ids"],
                "alpha_c": alpha_c[idx] if idx < len(alpha_c) else None,
                "alpha_s": alpha_s[idx] if idx < len(alpha_s) else None,
                "importance": node_scores[idx] if idx < len(node_scores) else None,
            }
        )

    graph_edges = []
    for idx, e in enumerate(code_graph.edges):
        graph_edges.append(
            {
                "source": e["source"],
                "target": e["target"],
                "edge_type": e["edge_type"],
                "importance": edge_scores[idx] if idx < len(edge_scores) else None,
            }
        )

    top_cwe = inf["cwe_hints"][0]["cwe_id"] if inf["cwe_hints"] else None
    should_retain = settings.retain_source if retain_source is None else bool(retain_source)
    audit_id: Optional[str] = None
    history_saved = True
    try:
        audit_id = db.insert_audit(
            language=inf["language"],
            source_hash=inf["source_hash"],
            model_mode=model_name,
            probability=inf["probability"],
            verdict=inf["verdict"],
            cwe_hint=top_cwe,
            processing_time_ms=inf["timings_ms"]["total_ms"],
            parser_warning_count=len(inf["parser_warnings"]),
            retained_source=source if should_retain else None,
        )
    except Exception as exc:
        history_saved = False
        inf["parser_warnings"].append(f"Audit history save skipped: {exc}")
        logger.warning("Audit history persistence failed", extra={"extra_fields": {"error": str(exc)}})

    is_flagged = inf["verdict"] != "SAFE" or len(inf["static_rule_findings"]) > 0
    fw = sanitize_context(source)
    cwe_ids = [str(item.get("cwe_id")) for item in (inf["cwe_hints"] or []) if item.get("cwe_id")]
    rag = selective_rag_lookup(
        code_slice=fw["sanitized_text"][:2000],
        is_flagged=is_flagged,
        cwe_hints=cwe_ids,
        use_ollama=False,
    )
    telemetry = {
        **(inf.get("telemetry") or {}),
        "joern_available": joern_available(),
        "trust_boundary": "on_device",
        "external_network_calls": 0,
    }

    return {
        "request_id": request_id,
        "audit_id": audit_id,
        "history_saved": history_saved,
        "mandatory_warning": settings.mandatory_warning,
        "model_name": inf["model_name"],
        "model_state": inf["model_state"],
        "training_status": inf["training_status"],
        "language": inf["language"],
        "source_hash": inf["source_hash"],
        "probability": inf["probability"],
        "logit": inf["logit"],
        "verdict": inf["verdict"],
        "threshold": inf["threshold"],
        "calibrated": inf["calibrated"],
        "calibrated_alarm": inf["calibrated_alarm"],
        "alpha": inf["alpha"],
        "cwe_hints": inf["cwe_hints"],
        "model_finding": inf["model_finding"],
        "static_rule_findings": inf["static_rule_findings"],
        "combined_evidence": inf["combined_evidence"],
        "parser_warnings": inf["parser_warnings"],
        "is_partial_graph": inf["is_partial_graph"],
        "timings_ms": inf["timings_ms"],
        "telemetry": telemetry,
        "firewall": {
            "had_secrets": fw["had_secrets"],
            "masked_count": fw["masked_count"],
            "findings": fw["findings"],
            "sanitized_preview": fw["sanitized_text"],
        },
        "rag": rag,
        "graph": {
            "num_nodes": code_graph.num_nodes,
            "num_edges": code_graph.num_edges,
            "is_partial": code_graph.is_partial,
            "functions": [asdict(f) for f in code_graph.functions],
            "nodes": graph_nodes,
            "edges": graph_edges,
        },
        "explanation": explanation,
    }
