"""2-Agent Safe Patch Review & Mobile/Browser Approval endpoints."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.database import db
from backend.app.dependencies import get_request_id
from backend.app.services.patch_review import (
    _build_redline_diff,
    commit_approved_patch,
    propose_and_verify_patch,
)
from backend.app.services.replay_card import (
    build_replay_card_html,
    build_replay_card_markdown,
    encrypt_replay_bundle,
)

router = APIRouter(prefix="/api", tags=["review"])


class PatchProposeRequest(BaseModel):
    source: str = Field(..., min_length=1)
    patched_source_override: Optional[str] = Field(default=None)
    strategy: str = Field(default="defensive", pattern="^(defensive|minimal)$")
    language: str = Field(default="c", pattern="^(c|cpp|c\\+\\+)$")
    model_name: str = Field(default="causalgate")
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    target_file: Optional[str] = Field(default=None)
    use_ollama: bool = Field(default=False)


class PatchCommitRequest(BaseModel):
    decision: str = Field(default="approve", pattern="^(approve|reject)$")
    approval_token: Optional[str] = Field(default=None)
    manual_override: bool = Field(default=False)
    apply_to_disk: bool = Field(default=False)
    target_file: Optional[str] = Field(default=None)


@router.post("/review/propose")
def propose_patch_review(
    req: PatchProposeRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    res = propose_and_verify_patch(
        source=req.source,
        patched_source_override=req.patched_source_override,
        strategy=req.strategy,
        language=req.language,
        model_name=req.model_name,
        alpha=req.alpha,
        target_file=req.target_file,
        use_ollama=req.use_ollama,
    )
    return {"request_id": request_id, **res}


@router.get("/approvals")
def list_pending_approvals() -> Dict[str, Any]:
    return {"approvals": db.list_approvals(limit=30)}


@router.get("/approvals/{approval_id}")
def get_pending_approval(approval_id: str) -> Dict[str, Any]:
    rec = db.get_approval(approval_id)
    if not rec:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Approval session '{approval_id}' not found.",
            stage="approvals",
            status_code=404,
        )
    # Never leak token_sha256 in public GET
    safe_rec = {k: v for k, v in rec.items() if k != "token_sha256"}
    return safe_rec


@router.post("/approvals/{approval_id}/commit")
def commit_pending_approval(
    approval_id: str,
    req: PatchCommitRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    res = commit_approved_patch(
        approval_id=approval_id,
        decision=req.decision,
        approval_token=req.approval_token,
        manual_override=req.manual_override,
        apply_to_disk=req.apply_to_disk,
        target_file=req.target_file,
    )
    return {"request_id": request_id, **res}


@router.get("/approvals/{approval_id}/replay-card")
def get_approval_replay_card(
    approval_id: str,
    encrypt: bool = Query(default=False),
) -> Dict[str, Any]:
    rec = db.get_approval(approval_id)
    if not rec:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Approval session '{approval_id}' not found.",
            stage="replay_card",
            status_code=404,
        )
    v = rec["verification"]
    diff = _build_redline_diff(rec["original_source"], rec["patched_source"])
    md = build_replay_card_markdown(
        language=rec["language"],
        model_name=str(v.get("model_name", "causalgate")),
        vulnerable_probability=float(v.get("vulnerable_probability", 0.0)),
        patched_probability=float(v.get("patched_probability", 0.0)),
        vulnerable_verdict=str(v.get("vulnerable_verdict", "UNKNOWN")),
        patched_verdict=str(v.get("patched_verdict", "UNKNOWN")),
        redline_diff=diff,
        secrets_masked=int(rec["firewall"].get("masked_count", 0)),
        inference_engine=str((v.get("telemetry") or {}).get("inference_engine", "onnxruntime")),
    )
    html_doc = build_replay_card_html(
        markdown_summary=md,
        vulnerable_probability=float(v.get("vulnerable_probability", 0.0)),
        patched_probability=float(v.get("patched_probability", 0.0)),
        vulnerable_verdict=str(v.get("vulnerable_verdict", "UNKNOWN")),
        patched_verdict=str(v.get("patched_verdict", "UNKNOWN")),
        redline_diff=diff,
    )
    bundle = encrypt_replay_bundle(html_doc) if encrypt else None
    return {
        "approval_id": approval_id,
        "markdown": md,
        "html": html_doc,
        "encrypted_bundle": bundle,
    }
