"""Conformal risk dial threshold endpoint."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Query

from backend.app.services.calibration import SUPPORTED_ALPHAS, lookup_threshold_for_alpha

router = APIRouter(prefix="/api", tags=["calibration"])


@router.get("/threshold")
def get_threshold(
    model_name: str = Query(default="causalgate"),
    alpha: float = Query(default=0.05, gt=0.0, lt=1.0),
) -> Dict[str, Any]:
    info = lookup_threshold_for_alpha(model_name, alpha=alpha)
    info["supported_alphas"] = list(SUPPORTED_ALPHAS)
    return info
