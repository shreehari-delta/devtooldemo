"""Audit and Preset endpoints."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends

from backend.app.dependencies import get_request_id
from backend.app.schemas import (
    AuditRequest,
    AuditResponse,
    FirewallPreviewRequest,
    RagLookupRequest,
)
from backend.app.services.audit_service import execute_full_audit
from backend.app.services.cve_normalizer import (
    fetch_and_normalize_osv,
    list_local_advisories,
    normalize_osv_json_to_markdown,
)
from backend.app.services.local_rag import selective_rag_lookup
from backend.app.services.presets import load_presets
from backend.app.services.secret_firewall import sanitize_context
from pydantic import BaseModel

router = APIRouter(prefix="/api", tags=["audit"])


@router.post("/audit", response_model=AuditResponse)
def run_audit(
    req: AuditRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    return execute_full_audit(
        source=req.source,
        language=req.language,
        model_name=req.model_name,
        alpha=req.alpha,
        include_explanation=req.include_explanation,
        explanation_method=req.explanation_method,
        retain_source=req.retain_source,
        request_id=request_id,
    )


@router.get("/presets")
def get_presets() -> Dict[str, Any]:
    return {
        "presets": load_presets(),
        "disclaimer": (
            "Expected labels are educational ground truth, not guaranteed model outputs. "
            "Run an audit to obtain actual model predictions."
        ),
    }


@router.post("/firewall/preview")
def preview_firewall_handoff(
    req: FirewallPreviewRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    """Compute the exact sanitized slice vs private local code for Safe Handoff Preview."""
    lines = req.source.splitlines()
    if req.include_full_source or not req.suspicious_lines:
        raw_slice = req.source
        line_range = f"1-{len(lines)}"
    else:
        lo = max(1, min(req.suspicious_lines) - 2)
        hi = min(len(lines), max(req.suspicious_lines) + 2)
        raw_slice = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(lo, hi + 1))
        line_range = f"{lo}-{hi}"

    fw = sanitize_context(raw_slice)
    full_fw = sanitize_context(req.source)
    return {
        "request_id": request_id,
        "travels_to_agent": {
            "sanitized_slice": fw["sanitized_text"],
            "line_range": line_range,
            "cwe_hints": req.cwe_hints,
            "redacted_secret_placeholders": [f["placeholder"] for f in fw["findings"]],
            "char_count": len(fw["sanitized_text"]),
        },
        "stays_private_locally": {
            "total_lines": len(lines),
            "omitted_lines": max(0, len(lines) - (len(raw_slice.splitlines()) if not req.include_full_source else 0)),
            "secret_findings_count": full_fw["masked_count"],
            "secret_kinds": sorted({f["kind"] for f in full_fw["findings"]}),
            "raw_source_retained_on_device": True,
            "ast_cfg_dfg_tensor_stays_local": True,
        },
        "firewall": fw,
    }


@router.post("/rag/lookup")
def run_selective_rag_lookup(
    req: RagLookupRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    """Run local BM25 CWE advisory retrieval (+ optional local Ollama) with Zero-Secret sanitization."""
    fw = sanitize_context(req.code_slice)
    res = selective_rag_lookup(
        code_slice=fw["sanitized_text"],
        is_flagged=req.is_flagged,
        cwe_hints=req.cwe_hints,
        use_ollama=req.use_ollama,
    )
    return {
        "request_id": request_id,
        "firewall": {
            "had_secrets": fw["had_secrets"],
            "masked_count": fw["masked_count"],
            "findings": fw["findings"],
        },
        **res,
    }


class AdvisoryNormalizeRequest(BaseModel):
    vuln_id: Optional[str] = None
    payload: Optional[Dict[str, Any]] = None


@router.get("/advisories")
def get_advisories() -> Dict[str, Any]:
    return {"advisories": list_local_advisories()}


@router.post("/advisories/normalize")
def normalize_advisory(req: AdvisoryNormalizeRequest) -> Dict[str, Any]:
    """Normalize local CVE/OSV JSON payload (or fetch OSV by explicit ID) into BM25 Markdown."""
    if req.payload is not None:
        return normalize_osv_json_to_markdown(req.payload)
    if req.vuln_id:
        return fetch_and_normalize_osv(req.vuln_id)
    return {"error": "Provide payload or vuln_id."}
