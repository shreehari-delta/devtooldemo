"""Local stdio Model Context Protocol (MCP) server exposing CausalGate analysis tools."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

# Ensure repo root is importable when launched via `python -m backend.app.mcp_server` or script path
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - mcp v1 fallback
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore

from backend.app.models.registry import registry
from backend.app.services.counterfactual import compute_counterfactual_edge_mask
from backend.app.services.inference import run_model_on_source
from backend.app.services.patchflip import compare_patch_pair
from backend.app.services.secret_firewall import sanitize_context

mcp = MCPServer("causalgate")


def _ensure_ready() -> None:
    if not registry.initialized:
        registry.startup()


@mcp.tool()
def scan_function(
    source: str,
    language: str = "c",
    model_name: str = "causalgate",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Scan a C/C++ function locally via ONNX/GNN + pointer analyzer with Zero-Secret masking telemetry."""
    _ensure_ready()
    inf = run_model_on_source(source, language=language, model_name=model_name, alpha=alpha)
    fw = sanitize_context(source)
    return {
        "model_name": inf["model_name"],
        "verdict": inf["verdict"],
        "probability": inf["probability"],
        "threshold": inf["threshold"],
        "cwe_hints": inf["cwe_hints"],
        "static_rule_findings": inf["static_rule_findings"],
        "telemetry": inf.get("telemetry", {}),
        "firewall_secrets_masked": fw["masked_count"],
        "trust_boundary": "on_device",
    }


@mcp.tool()
def get_causal_trace(
    source: str,
    language: str = "c",
    model_name: str = "causalgate",
) -> Dict[str, Any]:
    """Return CFExplainer minimal counterfactual edge cut and culpable lines for a C/C++ function."""
    _ensure_ready()
    inf = run_model_on_source(source, language=language, model_name=model_name)
    reg = registry.get_ready_model(model_name)
    assert reg.model is not None
    cf = compute_counterfactual_edge_mask(
        reg.model,
        inf["code_graph"],
        inf["data"],
        threshold=float(inf["threshold"]),
    )
    return {
        "verdict": inf["verdict"],
        "probability": inf["probability"],
        "counterfactual": cf,
    }


@mcp.tool()
def verify_patch(
    vulnerable_source: str,
    patched_source: str,
    language: str = "c",
    model_name: str = "causalgate",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Verify via ONNX/GNN + static pointer analysis whether a candidate patch eliminates risk."""
    _ensure_ready()
    pair = compare_patch_pair(
        vulnerable_source,
        patched_source,
        language=language,
        model_name=model_name,
        alpha=alpha,
    )
    patched_inf = run_model_on_source(
        patched_source, language=language, model_name=model_name, alpha=alpha
    )
    verified_safe = (
        patched_inf["verdict"] == "SAFE"
        and len(patched_inf["static_rule_findings"]) == 0
    )
    return {
        "vulnerable_probability": pair["vulnerable_probability"],
        "patched_probability": pair["fixed_probability"],
        "vulnerable_verdict": pair["vulnerable_verdict"],
        "patched_verdict": patched_inf["verdict"],
        "verdict_flipped": pair["verdict_flipped"],
        "direction_correct": pair["direction_correct"],
        "patched_static_findings": patched_inf["static_rule_findings"],
        "verified_safe": verified_safe,
        "telemetry": patched_inf.get("telemetry", {}),
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
