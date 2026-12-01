"""Bounded defensive robustness search endpoint."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends

from backend.app.dependencies import get_request_id
from backend.app.schemas import RedTeamRequest, RedTeamResponse
from backend.app.services.redteam import run_bounded_robustness_search

router = APIRouter(prefix="/api", tags=["redteam"])


@router.post("/redteam", response_model=RedTeamResponse)
def redteam_search(
    req: RedTeamRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    res = run_bounded_robustness_search(
        req.source,
        language=req.language,
        model_name=req.model_name,
        alpha=req.alpha,
        max_depth=req.max_depth,
        max_attempts=req.max_attempts,
    )
    res["request_id"] = request_id
    return res
