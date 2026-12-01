"""API endpoints for CausalGate Adaptive Engineer (Import, Scope, Analysis, Sequential Repair, Continuation & Gate)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.adaptive_engineer.context_graph import build_project_context_graph
from backend.app.adaptive_engineer.orchestrator import (
    analyze_target_project,
    approve_repair_session,
    reject_repair_session,
    rollback_repair_session,
    run_sequential_repair,
)
from backend.app.adaptive_engineer.samples import materialize_sample_projects
from backend.app.adaptive_engineer.workspace_sandbox import _resolve_target_dir
from backend.app.build_studio.service import _safe_rel_path
from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.security import atomic_write_bytes
from backend.app.database import db
from backend.app.dependencies import get_request_id
from backend.app.hybrid_ai.workflow import WorkflowState, engine

router = APIRouter(prefix="/api/engineer", tags=["adaptive-engineer"])

_EXT_TO_LANG = {
    ".py": "python",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".cs": "csharp",
}


def _detect_language(filename: str, explicit: Optional[str]) -> str:
    if explicit and explicit.strip():
        return explicit.strip().lower()
    ext = Path(filename).suffix.lower()
    return _EXT_TO_LANG.get(ext, "python")


class AnalyzeProjectRequest(BaseModel):
    project_path: str = Field(..., min_length=1)
    scope: str = Field(default="entire_file")
    scope_target: Optional[str] = Field(default=None)
    objective: str = Field(default="all")
    task_id: Optional[str] = Field(default=None)


class RunRepairRequest(BaseModel):
    project_path: str = Field(..., min_length=1)
    max_attempts: int = Field(default=4, ge=1, le=8)
    candidate_overrides: Optional[Dict[str, str]] = Field(default=None)
    scope: str = Field(default="entire_file")
    scope_target: Optional[str] = Field(default=None)
    objective: str = Field(default="all")
    task_id: Optional[str] = Field(default=None)
    use_llm: bool = Field(default=False)


class ImportCodeRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    code: str = Field(..., min_length=1)
    language: Optional[str] = Field(default=None)


class ProjectFileEntry(BaseModel):
    path: str = Field(..., min_length=1, max_length=300)
    content: str = Field(...)


class ImportProjectRequest(BaseModel):
    project_name: str = Field(default="imported-project", max_length=100)
    files: List[ProjectFileEntry] = Field(..., min_length=1, max_length=100)


class ContextContinuationRequest(BaseModel):
    files: List[ProjectFileEntry] = Field(default_factory=list)
    note: str = Field(default="", max_length=4000)


@router.get("/samples")
def list_engineer_samples() -> Dict[str, Any]:
    return {"samples": materialize_sample_projects()}


@router.post("/import-code")
def import_code(req: ImportCodeRequest, request_id: str = Depends(get_request_id)) -> Dict[str, Any]:
    filename = Path(req.filename).name
    if not filename or filename in {".", ".."}:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            "A valid source filename is required.",
            stage="engineer_import",
            status_code=422,
        )
    if not req.code.strip():
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            "Source code must not be empty.",
            stage="engineer_import",
            status_code=422,
        )

    lang = _detect_language(filename, req.language)
    task_id = str(uuid.uuid4())
    import_dir = (settings.data_dir / "engineer_imports" / task_id).resolve()
    import_dir.mkdir(parents=True, exist_ok=False)
    target = _safe_rel_path(import_dir, filename)
    atomic_write_bytes(target, req.code.encode("utf-8"))

    ctx_graph = build_project_context_graph(import_dir)
    wf = engine.create_workflow(
        {
            "filename": filename,
            "language": lang,
            "project_path": str(import_dir),
            "scope": "entire_file",
            "objective": "all",
        },
        workflow_id=task_id,
        dashboard_type="adaptive_engineer",
        project_ref=filename,
    )
    engine.publish_event(wf, "import", f"Loaded {filename} ({lang}, {len(req.code.splitlines())} lines)")

    return {
        "request_id": request_id,
        "task_id": task_id,
        "project_path": str(import_dir),
        "filename": filename,
        "size_bytes": target.stat().st_size,
        "line_count": len(req.code.splitlines()),
        "language": lang,
        "source": req.code,
        "symbols": ctx_graph.get("symbols", []),
        "project_context": ctx_graph,
        "loaded": True,
    }


@router.post("/import-project")
def import_project(req: ImportProjectRequest, request_id: str = Depends(get_request_id)) -> Dict[str, Any]:
    task_id = str(uuid.uuid4())
    import_dir = (settings.data_dir / "engineer_imports" / task_id).resolve()
    import_dir.mkdir(parents=True, exist_ok=False)

    written: List[str] = []
    for entry in req.files:
        try:
            target = _safe_rel_path(import_dir, entry.path)
        except ValueError as exc:
            raise CausalGateError(
                ErrorCode.VALIDATION_ERROR,
                str(exc),
                stage="engineer_import_project",
                status_code=422,
            ) from exc
        atomic_write_bytes(target, entry.content.encode("utf-8"))
        written.append(str(target.relative_to(import_dir)).replace("\\", "/"))

    ctx_graph = build_project_context_graph(import_dir)
    wf = engine.create_workflow(
        {
            "project_name": req.project_name,
            "project_path": str(import_dir),
            "files": written,
            "scope": "entire_file",
            "objective": "all",
        },
        workflow_id=task_id,
        dashboard_type="adaptive_engineer",
        project_ref=req.project_name,
    )
    engine.publish_event(wf, "import", f"Imported project {req.project_name} ({len(written)} files)")

    return {
        "request_id": request_id,
        "task_id": task_id,
        "project_path": str(import_dir),
        "project_name": req.project_name,
        "files": written,
        "symbols": ctx_graph.get("symbols", []),
        "project_context": ctx_graph,
        "loaded": True,
    }


@router.get("/file")
def read_project_file(project_path: str, file: Optional[str] = None) -> Dict[str, Any]:
    """Read a source file inside a workspace-bounded project directory (for read-only Original Code view)."""
    resolved = _resolve_target_dir(project_path)
    if file:
        try:
            target = _safe_rel_path(resolved, file)
        except ValueError as exc:
            raise CausalGateError(ErrorCode.VALIDATION_ERROR, str(exc), stage="engineer_read_file", status_code=403) from exc
    else:
        py_or_src = sorted(
            p for p in resolved.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("test_")
        )
        if not py_or_src:
            raise CausalGateError(ErrorCode.VALIDATION_ERROR, "No source file found in project.", stage="engineer_read_file", status_code=404)
        target = py_or_src[0]
    if not target.exists() or not target.is_file():
        raise CausalGateError(ErrorCode.VALIDATION_ERROR, f"File not found: {file}", stage="engineer_read_file", status_code=404)
    rel = str(target.relative_to(resolved)).replace("\\", "/")
    return {
        "project_path": str(resolved),
        "file": rel,
        "language": _detect_language(rel, None),
        "content": target.read_text(encoding="utf-8", errors="replace"),
    }


@router.post("/tasks/{task_id}/context")
def append_task_context(
    task_id: str,
    req: ContextContinuationRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    """Attach additional files or context to an existing Adaptive Engineer task without losing state."""
    wf = engine.get_workflow(task_id)
    if wf is None:
        raise CausalGateError(ErrorCode.VALIDATION_ERROR, f"Task '{task_id}' not found.", stage="context_continuation", status_code=404)
    proj_path = wf.state_data.get("project_path")
    if not proj_path:
        raise CausalGateError(ErrorCode.VALIDATION_ERROR, "Task has no workspace path.", stage="context_continuation", status_code=400)
    resolved = _resolve_target_dir(proj_path)

    added_files: List[str] = []
    for entry in req.files:
        try:
            target = _safe_rel_path(resolved, entry.path)
        except ValueError as exc:
            raise CausalGateError(ErrorCode.VALIDATION_ERROR, str(exc), stage="context_continuation", status_code=422) from exc
        atomic_write_bytes(target, entry.content.encode("utf-8"))
        added_files.append(str(target.relative_to(resolved)).replace("\\", "/"))

    if req.note.strip():
        notes = list(wf.state_data.get("context_notes") or [])
        notes.append(req.note.strip())
        wf.state_data["context_notes"] = notes

    analysis = analyze_target_project(str(resolved))
    wf.state_data["last_analysis_summary"] = {
        "file_count": analysis["project_context"]["file_count"],
        "root_cause_count": len(analysis["root_causes"]),
    }
    engine.publish_event(
        wf,
        "context",
        f"Context continued: +{len(added_files)} file(s); re-scanned {analysis['project_context']['file_count']} total file(s).",
        {"added_files": added_files},
    )
    return {
        "request_id": request_id,
        "task_id": task_id,
        "added_files": added_files,
        "analysis": analysis,
        "task_state": wf.state_data,
    }


@router.get("/tasks/{task_id}")
def get_engineer_task(task_id: str) -> Dict[str, Any]:
    wf = engine.get_workflow(task_id)
    if wf is None:
        raise CausalGateError(ErrorCode.VALIDATION_ERROR, f"Task '{task_id}' not found.", stage="engineer_task", status_code=404)
    return {
        "task_id": wf.workflow_id,
        "current_stage": wf.current_state.value,
        "state_data": wf.state_data,
        "events": wf.events,
        "history": wf.history,
    }


@router.get("/tasks/{task_id}/events")
def stream_engineer_task_events(task_id: str) -> StreamingResponse:
    return StreamingResponse(
        engine.stream_sse(task_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/analyze")
def analyze_project(
    req: AnalyzeProjectRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    resolved = _resolve_target_dir(req.project_path)
    wf = engine.get_workflow(req.task_id) if req.task_id else None
    if wf is None:
        wf = engine.create_workflow(
            {"project_path": str(resolved), "scope": req.scope, "scope_target": req.scope_target, "objective": req.objective},
            dashboard_type="adaptive_engineer",
            project_ref=resolved.name,
        )
    else:
        wf.state_data.update({"scope": req.scope, "scope_target": req.scope_target, "objective": req.objective})

    engine.publish_event(wf, "stage", f"Analyzing {resolved.name} (scope={req.scope}, objective={req.objective})...", new_state=WorkflowState.INITIALIZED)
    res = analyze_target_project(str(resolved))
    wf.state_data["last_analysis"] = {
        "root_cause_count": len(res.get("root_causes", [])),
        "file_count": res["project_context"]["file_count"],
    }
    engine.publish_event(
        wf,
        "analyze_complete",
        f"Context scan complete: {res['project_context']['file_count']} file(s), {len(res['root_causes'])} root cause(s).",
        new_state=WorkflowState.REQUIREMENTS_EXTRACTED,
    )
    return {"request_id": request_id, "task_id": wf.workflow_id, "scope": req.scope, "scope_target": req.scope_target, "objective": req.objective, **res}


@router.post("/repair")
def execute_repair_pipeline(
    req: RunRepairRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    resolved = _resolve_target_dir(req.project_path)
    wf = engine.get_workflow(req.task_id) if req.task_id else None
    if wf is None:
        wf = engine.create_workflow(
            {"project_path": str(resolved), "scope": req.scope, "scope_target": req.scope_target, "objective": req.objective},
            dashboard_type="adaptive_engineer",
            project_ref=resolved.name,
        )
    else:
        wf.state_data.update({"scope": req.scope, "scope_target": req.scope_target, "objective": req.objective})

    engine.publish_event(wf, "stage", f"Running isolated repair gate (scope={req.scope})...", new_state=WorkflowState.REPAIRING)
    res = run_sequential_repair(
        project_dir=str(resolved),
        max_attempts=req.max_attempts,
        candidate_overrides=req.candidate_overrides,
        scope=req.scope,
        scope_target=req.scope_target,
        objective=req.objective,
        use_llm=req.use_llm,
    )
    wf.state_data["last_session_id"] = res["session_id"]
    wf.state_data["final_status"] = res["final_status"]
    term_state = (
        WorkflowState.COMPLETED if res["final_status"] == "VERIFIED"
        else WorkflowState.BLOCKED if res["final_status"] == "BLOCKED"
        else WorkflowState.AWAITING_APPROVAL if res["can_apply"]
        else WorkflowState.FAILED
    )
    engine.finish(wf, term_state, f"Repair Gate ended with status {res['final_status']}")
    return {"request_id": request_id, "task_id": wf.workflow_id, **res}


@router.get("/sessions")
def list_repair_sessions() -> Dict[str, Any]:
    return {"sessions": db.list_repair_sessions(limit=30)}


@router.get("/sessions/{session_id}")
def get_repair_session(session_id: str) -> Dict[str, Any]:
    row = db.get_repair_session(session_id)
    if not row:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Repair session '{session_id}' not found.",
            stage="engineer_session",
            status_code=404,
        )
    return row["payload"]


@router.post("/sessions/{session_id}/approve")
def approve_repair(
    session_id: str,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    return {"request_id": request_id, **approve_repair_session(session_id)}


@router.post("/sessions/{session_id}/rollback")
def rollback_repair(
    session_id: str,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    return {"request_id": request_id, **rollback_repair_session(session_id)}


@router.post("/sessions/{session_id}/reject")
def reject_repair(
    session_id: str,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    return {"request_id": request_id, **reject_repair_session(session_id)}
