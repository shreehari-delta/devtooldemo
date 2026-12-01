"""FastAPI application entrypoint with lifespan, request IDs, CORS, and structured errors."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api import (
    ai_settings,
    audit,
    build_studio,
    calibration,
    checkpoints,
    engineer,
    experiments,
    health,
    history,
    patchflip,
    redteam,
    review,
    robustness,
)
from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.logging import get_logger, request_id_ctx
from backend.app.database import db
from backend.app.models.registry import registry

logger = get_logger("causalgate.api", level=settings.log_level)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings.ensure_directories()
    db.init_schema()
    registry.startup()
    for m in registry.summary_list():
        try:
            db.upsert_model_metadata(
                model_name=m["name"],
                version=settings.app_version,
                checkpoint_hash=m["checkpoint_sha256"],
                training_status=m["training_status"],
                parameter_count=m["parameter_count"],
            )
        except Exception as exc:
            logger.warning(
                "Could not sync model metadata to SQLite",
                extra={"extra_fields": {"model": m["name"], "error": str(exc)}},
            )
    logger.info(
        "CausalGate backend started",
        extra={"extra_fields": {"active_model": registry.preferred_active_model()}},
    )
    yield
    logger.info("CausalGate backend shutting down cleanly")


app = FastAPI(
    title="CausalGate API",
    description="Causally-Tested, Edge-Deployable Code Security Intelligence",
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = req_id
    token = request_id_ctx.set(req_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response
    finally:
        request_id_ctx.reset(token)


@app.exception_handler(CausalGateError)
async def causalgate_error_handler(request: Request, exc: CausalGateError) -> JSONResponse:
    req_id = getattr(request.state, "request_id", None)
    return JSONResponse(status_code=exc.status_code, content=exc.to_dict(request_id=req_id))


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    req_id = getattr(request.state, "request_id", None)
    return JSONResponse(
        status_code=422,
        content={
            "error_code": ErrorCode.VALIDATION_ERROR.value,
            "message": "Request validation failed.",
            "request_id": req_id,
            "recoverable": True,
            "stage": "request_validation",
            "details": {"errors": exc.errors()},
        },
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    req_id = getattr(request.state, "request_id", None)
    logger.exception("Unhandled API exception", extra={"extra_fields": {"path": request.url.path}})
    return JSONResponse(
        status_code=500,
        content={
            "error_code": ErrorCode.INTERNAL_ERROR.value,
            "message": f"Internal error: {exc}",
            "request_id": req_id,
            "recoverable": False,
            "stage": "internal",
            "details": {},
        },
    )


for router_mod in (
    health.router,
    audit.router,
    robustness.router,
    patchflip.router,
    redteam.router,
    calibration.router,
    experiments.router,
    history.router,
    checkpoints.router,
    review.router,
    engineer.router,
    build_studio.router,
    ai_settings.router,
):
    app.include_router(router_mod)
