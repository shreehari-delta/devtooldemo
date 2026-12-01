"""Encrypted turn-by-turn checkpoint API routes."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from backend.app.database import db
from backend.app.dependencies import get_request_id
from backend.app.services.checkpoints import (
    create_encrypted_checkpoint,
    list_encrypted_checkpoints,
    restore_encrypted_checkpoint,
)

router = APIRouter(prefix="/api", tags=["checkpoints"])


class CheckpointCreateRequest(BaseModel):
    source: str = Field(..., min_length=1)
    language: str = Field(default="c", pattern="^(c|cpp|c\\+\\+)$")
    label: str = Field(default="", max_length=120)
    model_name: str = Field(default="causalgate")
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


@router.get("/checkpoints")
def get_checkpoints(limit: int = Query(default=40, ge=1, le=200)) -> Dict[str, Any]:
    records = list_encrypted_checkpoints(limit=limit)
    return {"count": len(records), "checkpoints": records}


@router.post("/checkpoints")
def create_checkpoint(
    req: CheckpointCreateRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    res = create_encrypted_checkpoint(
        source=req.source,
        language=req.language,
        label=req.label,
        model_name=req.model_name,
        alpha=req.alpha,
    )
    return {"request_id": request_id, **res}


@router.post("/checkpoints/{checkpoint_id}/restore")
def restore_checkpoint(
    checkpoint_id: str,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    res = restore_encrypted_checkpoint(checkpoint_id)
    return {"request_id": request_id, **res}


@router.delete("/checkpoints/{checkpoint_id}")
def remove_checkpoint(checkpoint_id: str) -> Dict[str, Any]:
    return {"deleted": db.delete_checkpoint(checkpoint_id), "checkpoint_id": checkpoint_id}
