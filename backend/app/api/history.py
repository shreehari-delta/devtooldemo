"""Audit history listing, deletion, and export endpoints."""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from backend.app.database import db

router = APIRouter(prefix="/api", tags=["history"])


@router.get("/history")
def get_history(
    search: Optional[str] = Query(default=None),
    verdict: Optional[str] = Query(default=None),
    model: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> Dict[str, Any]:
    records = db.list_audits(search=search, verdict=verdict, model=model, limit=limit)
    return {"count": len(records), "records": records}


@router.get("/history/export")
def export_history_csv(
    verdict: Optional[str] = Query(default=None),
    model: Optional[str] = Query(default=None),
) -> StreamingResponse:
    records = db.list_audits(verdict=verdict, model=model, limit=500)
    buf = io.StringIO()
    fields = [
        "id",
        "timestamp",
        "language",
        "source_hash",
        "model_mode",
        "probability",
        "verdict",
        "cwe_hint",
        "processing_time_ms",
        "parser_warning_count",
        "has_retained_source",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for r in records:
        writer.writerow(r)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=causalgate_audit_history.csv"},
    )


@router.delete("/history/{audit_id}")
def delete_history_item(audit_id: str) -> Dict[str, Any]:
    deleted = db.delete_audit(audit_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Audit record '{audit_id}' not found.")
    return {"deleted": True, "audit_id": audit_id}
