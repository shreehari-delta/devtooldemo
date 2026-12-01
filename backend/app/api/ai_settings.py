"""Hybrid AI provider configuration, central model registry, connectivity tests, and live inference verification."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from backend.app.dependencies import get_request_id
from backend.app.hybrid_ai.model_registry import central_registry
from backend.app.hybrid_ai.router import router as ai_router
from backend.app.hybrid_ai.settings_store import settings_store

router = APIRouter(prefix="/api/ai", tags=["hybrid-ai"])


class AISettingsUpdateRequest(BaseModel):
    routing_mode: Optional[str] = None
    preference: Optional[str] = None
    privacy_mode: Optional[str] = None
    manual_provider: Optional[str] = None
    manual_model: Optional[str] = None
    ollama_url: Optional[str] = None
    ollama_model: Optional[str] = None
    openai_model: Optional[str] = None
    gemini_model: Optional[str] = None
    anthropic_model: Optional[str] = None
    openai_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    timeout_sec: Optional[float] = Field(default=None, ge=2.0, le=180.0)
    max_retries: Optional[int] = Field(default=None, ge=0, le=5)
    max_tokens: Optional[int] = Field(default=None, ge=128, le=16384)
    max_context_chars: Optional[int] = Field(default=None, ge=2000, le=128000)
    max_cost_per_task_usd: Optional[float] = Field(default=None, ge=0.0, le=25.0)


class ProviderTestRequest(BaseModel):
    provider: Optional[str] = None


class InferenceVerifyRequest(BaseModel):
    provider: str = Field(..., min_length=1)
    model_id: Optional[str] = Field(default=None)


@router.get("/settings")
def get_ai_settings(request_id: str = Depends(get_request_id)) -> Dict[str, Any]:
    """Return masked AI settings and provider configuration (never returns raw secrets)."""
    return {"request_id": request_id, **settings_store.get_public_settings()}


@router.post("/settings")
def update_ai_settings(
    req: AISettingsUpdateRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    """Persist AI routing preferences and encrypted API keys."""
    updated = settings_store.update_settings(req.model_dump(exclude_unset=True))
    return {"request_id": request_id, **updated}


@router.get("/registry")
def get_model_registry(request_id: str = Depends(get_request_id)) -> Dict[str, Any]:
    """Return Central Model Registry, host RAM recommendation, live probes, and verification states."""
    probes = ai_router.check_all_providers()
    snap = central_registry.snapshot(live_probes=probes)
    return {"request_id": request_id, "providers": probes, **snap}


@router.post("/test-connection")
def test_provider_connection(
    req: ProviderTestRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    """Run live connectivity and model-list check (does NOT claim inference until verified separately)."""
    if req.provider:
        av = ai_router.test_provider(req.provider)
        return {
            "request_id": request_id,
            "provider": av.provider,
            "available": av.available,
            "configured": av.configured,
            "models": av.models,
            "detail": av.detail,
            "latency_ms": av.latency_ms,
            "error_code": av.error_code,
        }
    return {"request_id": request_id, "providers": ai_router.check_all_providers()}


@router.post("/verify-inference")
def verify_provider_inference(
    req: InferenceVerifyRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    """Execute an actual test prompt on provider+model and record inference status, latency, and usage."""
    res = ai_router.verify_inference(req.provider, req.model_id)
    return {"request_id": request_id, **res}


@router.get("/ollama/models")
def discover_ollama_models(request_id: str = Depends(get_request_id)) -> Dict[str, Any]:
    """Discover installed local Ollama models and include host RAM advisor."""
    return {"request_id": request_id, **ai_router.discover_ollama_models()}
