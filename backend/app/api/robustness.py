"""Benign-transformation stress test endpoint."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends

from backend.app.dependencies import get_request_id
from backend.app.schemas import StressTestRequest, StressTestResponse
from backend.app.services.robustness import TRANSFORM_TYPES, run_stress_test

router = APIRouter(prefix="/api", tags=["robustness"])


@router.post("/stress-test", response_model=StressTestResponse)
def stress_test(
    req: StressTestRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    res = run_stress_test(
        req.source,
        transform_name=req.transform_name,
        language=req.language,
        model_name=req.model_name,
        alpha=req.alpha,
        variant=req.variant,
    )
    res["request_id"] = request_id
    return res


@router.get("/transforms")
def list_transforms() -> Dict[str, Any]:
    return {"transforms": list(TRANSFORM_TYPES)}
