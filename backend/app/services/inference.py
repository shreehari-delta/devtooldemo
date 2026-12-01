"""Authoritative model inference service combining graph construction, model forward, and KB separation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.monitoring import StageTimer
from backend.app.core.security import sha256_text, validate_source_input
from backend.app.models.registry import registry
from backend.app.pipeline.graph_builder import CodeGraph, GraphBuilder
from backend.app.services.calibration import lookup_threshold_for_alpha


def determine_verdict(
    prob: float,
    threshold: float,
    *,
    is_partial: bool,
    parser_warnings: List[str],
) -> str:
    """Assign SAFE / POTENTIALLY_VULNERABLE / ANALYSIS_INCONCLUSIVE honestly."""
    severe_parse_failure = is_partial and any("Syntax error" in w for w in parser_warnings) and prob < threshold
    if severe_parse_failure and len(parser_warnings) >= 3:
        return "ANALYSIS_INCONCLUSIVE"
    return "POTENTIALLY_VULNERABLE" if prob >= threshold else "SAFE"


def run_model_on_source(
    source: str,
    *,
    language: str = "c",
    model_name: str = "causalgate",
    alpha: float = 0.05,
    builder: Optional[GraphBuilder] = None,
) -> Dict[str, Any]:
    """Parse C/C++ source, build graph, encode features, and run the actual model."""
    resolved_lang = validate_source_input(source, language)
    reg = registry.get_ready_model(model_name)
    assert reg.model is not None and registry.encoder is not None

    gb = builder or registry.graph_builder
    with StageTimer() as t_total:
        with StageTimer() as t_graph:
            code_graph: CodeGraph = gb.build_from_source(source, resolved_lang)

        with StageTimer() as t_encode:
            data = registry.encoder.encode(code_graph)
            data = data.to(registry.device)

        with StageTimer() as t_model:
            inference_engine = "pytorch"
            try:
                if reg.onnx_runner is not None and settings.onnx_enabled:
                    ort_out = reg.onnx_runner.predict(data)
                    prob = float(ort_out["prob"])
                    logit = float(ort_out["logit"])
                    alpha_c = ort_out.get("alpha_c")
                    alpha_s = ort_out.get("alpha_s")
                    inference_engine = "onnxruntime"
                else:
                    with torch.inference_mode():
                        out = reg.model(data)
                    prob = float(out["probs"].detach().cpu().item())
                    logit = float(out["logits"].detach().cpu().item())
                    alpha_c = (
                        [round(float(x), 6) for x in out["alpha_c"].detach().cpu().tolist()]
                        if "alpha_c" in out
                        else None
                    )
                    alpha_s = (
                        [round(float(x), 6) for x in out["alpha_s"].detach().cpu().tolist()]
                        if "alpha_s" in out
                        else None
                    )
            except Exception as exc:
                raise CausalGateError(
                    ErrorCode.MODEL_INFERENCE_ERROR,
                    f"Inference failed on '{model_name}': {exc}",
                    stage="model_inference",
                    status_code=500,
                ) from exc

    cal_info = lookup_threshold_for_alpha(model_name, alpha=alpha)
    threshold = float(cal_info["threshold"])
    verdict = determine_verdict(
        prob,
        threshold,
        is_partial=code_graph.is_partial,
        parser_warnings=code_graph.parser_warnings,
    )

    return {
        "model_name": model_name,
        "model_state": reg.state.value,
        "training_status": reg.training_status,
        "language": code_graph.language,
        "source_hash": sha256_text(source),
        "probability": round(prob, 6),
        "logit": round(logit, 6),
        "verdict": verdict,
        "threshold": round(threshold, 6),
        "calibrated": bool(cal_info["calibrated"]),
        "calibrated_alarm": bool(prob >= threshold),
        "alpha": float(cal_info["alpha"]),
        "alpha_c": alpha_c,
        "alpha_s": alpha_s,
        "code_graph": code_graph,
        "data": data,
        "model_finding": {
            "verdict": verdict,
            "probability": round(prob, 6),
            "threshold": round(threshold, 6),
            "calibrated": bool(cal_info["calibrated"]),
        },
        "static_rule_findings": [m.to_dict() for m in code_graph.kb_matches],
        "cwe_hints": code_graph.cwe_hints,
        "combined_evidence": {
            "summary": (
                f"Model '{model_name}' ({reg.training_status}) predicts p={prob:.4f} vs threshold={threshold:.4f}; "
                f"static KB matched {len(code_graph.kb_matches)} heuristic rule(s)."
            ),
            "disclaimer": settings.mandatory_warning,
        },
        "parser_warnings": code_graph.parser_warnings,
        "is_partial_graph": code_graph.is_partial,
        "telemetry": {
            "inference_engine": inference_engine,
            "onnx_model_size_mb": reg.onnx_size_mb,
            "parse_time_ms": round(t_graph.elapsed_ms, 3),
            "inference_time_ms": round(t_model.elapsed_ms, 3),
            "parser_backend": "tree-sitter",
        },
        "timings_ms": {
            "graph_build_ms": round(t_graph.elapsed_ms, 3),
            "encode_ms": round(t_encode.elapsed_ms, 3),
            "model_ms": round(t_model.elapsed_ms, 3),
            "total_ms": round(t_total.elapsed_ms, 3),
        },
    }
