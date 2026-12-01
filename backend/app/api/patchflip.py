"""Vulnerable vs Fixed patch-flip endpoint."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends

from backend.app.dependencies import get_request_id
from backend.app.schemas import PatchFlipRequest, PatchFlipResponse, VerifyPatchRequest
from backend.app.services.inference import run_model_on_source
from backend.app.services.patchflip import compare_patch_pair

router = APIRouter(prefix="/api", tags=["patchflip"])


@router.post("/patchflip", response_model=PatchFlipResponse)
def patch_flip(
    req: PatchFlipRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    res = compare_patch_pair(
        req.vulnerable_source,
        req.fixed_source,
        language=req.language,
        model_name=req.model_name,
        alpha=req.alpha,
    )
    res["request_id"] = request_id
    return res


@router.post("/verify-patch")
def verify_patch(
    req: VerifyPatchRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    """Re-run ONNX/GNN inference + static pointer analysis to verify a candidate patch."""
    pair = compare_patch_pair(
        req.vulnerable_source,
        req.patched_source,
        language=req.language,
        model_name=req.model_name,
        alpha=req.alpha,
    )
    patched_inf = run_model_on_source(
        req.patched_source,
        language=req.language,
        model_name=req.model_name,
        alpha=req.alpha,
    )
    patched_static = patched_inf["static_rule_findings"]
    patched_verdict = patched_inf["verdict"]
    # Confirmed safe when model predicts SAFE AND no new static findings remain
    verified_safe = patched_verdict == "SAFE" and len(patched_static) == 0
    return {
        "request_id": request_id,
        "model_name": req.model_name,
        "vulnerable_probability": pair["vulnerable_probability"],
        "patched_probability": pair["fixed_probability"],
        "score_diff": pair["score_diff"],
        "vulnerable_verdict": pair["vulnerable_verdict"],
        "patched_verdict": patched_verdict,
        "verdict_flipped": pair["verdict_flipped"],
        "direction_correct": pair["direction_correct"],
        "patched_static_findings_count": len(patched_static),
        "patched_static_findings": patched_static,
        "verified_safe": verified_safe,
        "changed_lines": pair["changed_lines"],
        "telemetry": patched_inf.get("telemetry", {}),
    }
