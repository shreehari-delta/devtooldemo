"""Autonomous Build Studio API endpoints with SQLite persistence, clarification, and SSE streaming."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.build_studio.service import _safe_rel_path, build_service
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.database import db
from backend.app.dependencies import get_request_id
from backend.app.hybrid_ai.workflow import engine

router = APIRouter(prefix="/api/build-studio", tags=["build-studio"])


class BuildRequest(BaseModel):
    requirement: str = Field(..., min_length=10, max_length=50000)
    project_name: str = Field(default="causalgate-generated-project", max_length=100)
    skip_clarification: bool = Field(default=False)
    preferred_provider: Optional[str] = Field(default=None)
    install_deps: bool = Field(default=False)


class ClarifyRequest(BaseModel):
    answers: Dict[str, str] = Field(default_factory=dict)


@router.post("/create")
def create_project(req: BuildRequest, request_id: str = Depends(get_request_id)) -> Dict[str, Any]:
    res = build_service.build_project(
        requirement=req.requirement,
        project_name=req.project_name,
        skip_clarification=req.skip_clarification,
        preferred_provider=req.preferred_provider,
        install_deps=req.install_deps,
    )
    res["request_id"] = request_id
    return res


@router.post("/projects/{project_id}/clarify")
def clarify_project(
    project_id: str,
    req: ClarifyRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    try:
        res = build_service.submit_clarifications(project_id, req.answers)
        res["request_id"] = request_id
        return res
    except ValueError as exc:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            str(exc),
            stage="build_studio_clarify",
            status_code=404,
        ) from exc


@router.get("/projects/{project_id}")
def get_project(project_id: str) -> Dict[str, Any]:
    proj = db.get_build_project(project_id)
    if not proj:
        return {"project_id": project_id, "found": False}
    return {"found": True, **proj}


@router.get("/projects/{project_id}/file")
def get_project_file(project_id: str, path: str) -> Dict[str, Any]:
    proj = db.get_build_project(project_id)
    if not proj:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Project '{project_id}' not found.",
            stage="build_studio_file",
            status_code=404,
        )
    root = Path(proj["project_path"]).resolve()
    try:
        target = _safe_rel_path(root, path)
    except ValueError as exc:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            str(exc),
            stage="build_studio_file",
            status_code=403,
        ) from exc
    if not target.exists() or not target.is_file():
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"File '{path}' not found in project.",
            stage="build_studio_file",
            status_code=404,
        )
    return {
        "project_id": project_id,
        "path": path,
        "content": target.read_text(encoding="utf-8", errors="replace"),
    }


@router.get("/projects/{project_id}/events")
def stream_project_events(project_id: str) -> StreamingResponse:
    return StreamingResponse(
        engine.stream_sse(project_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/projects")
def list_projects() -> Dict[str, Any]:
    return {"projects": db.list_build_projects(limit=30)}
