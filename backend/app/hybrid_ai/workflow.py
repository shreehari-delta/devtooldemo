"""Persistent Task Workflow Engine & Real-Time Event Bus.

Replaces in-memory-only workflow state with SQLite-backed task checkpoints
(`platform_tasks` table) and live SSE subscriber queues so both Adaptive
Engineer and Autonomous Build Studio tasks survive refreshes and restarts.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, Iterator, List, Optional

from backend.app.database import db


class WorkflowState(str, Enum):
    INITIALIZED = "INITIALIZED"
    REQUIREMENTS_EXTRACTED = "REQUIREMENTS_EXTRACTED"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    ARCHITECTURE_DESIGNED = "ARCHITECTURE_DESIGNED"
    PLAN_CREATED = "PLAN_CREATED"
    GENERATING_CODE = "GENERATING_CODE"
    BUILDING = "BUILDING"
    TESTING = "TESTING"
    REPAIRING = "REPAIRING"
    SECURITY_REVIEW = "SECURITY_REVIEW"
    INDEPENDENT_VERIFICATION = "INDEPENDENT_VERIFICATION"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"


@dataclass
class WorkflowNode:
    name: str
    action: Callable[[Dict[str, Any]], Dict[str, Any]]
    next_node: Optional[str] = None


@dataclass
class WorkflowContext:
    workflow_id: str
    current_state: WorkflowState
    dashboard_type: str = "build_studio"
    project_ref: str = ""
    history: List[Dict[str, Any]] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    state_data: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def transition(
        self,
        new_state: WorkflowState,
        summary: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        entry = {
            "from_state": self.current_state.value,
            "to_state": new_state.value,
            "timestamp": ts,
            "summary": summary,
            "metadata": metadata or {},
        }
        self.history.append(entry)
        self.current_state = new_state
        self.emit_event("stage", summary or new_state.value, {"stage": new_state.value, **(metadata or {})})

    def emit_event(
        self,
        event_type: str,
        message: str,
        data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        evt = {
            "seq": len(self.events) + 1,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": event_type,
            "stage": self.current_state.value,
            "message": message,
            "data": data or {},
        }
        self.events.append(evt)
        return evt


class TaskWorkflowEngine:
    """SQLite-persisted sequential state engine with real-time SSE broadcast."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._contexts: Dict[str, WorkflowContext] = {}
        self._subscribers: Dict[str, List[queue.Queue[Optional[Dict[str, Any]]]]] = {}

    def create_workflow(
        self,
        initial_data: Optional[Dict[str, Any]] = None,
        *,
        workflow_id: Optional[str] = None,
        dashboard_type: str = "build_studio",
        project_ref: str = "",
    ) -> WorkflowContext:
        wf_id = workflow_id or str(uuid.uuid4())
        ctx = WorkflowContext(
            workflow_id=wf_id,
            current_state=WorkflowState.INITIALIZED,
            dashboard_type=dashboard_type,
            project_ref=project_ref,
            state_data=dict(initial_data or {}),
        )
        ctx.emit_event("init", f"Initialized {dashboard_type} task {wf_id}")
        with self._lock:
            self._contexts[wf_id] = ctx
        self.persist(ctx)
        return ctx

    def persist(self, ctx: WorkflowContext) -> None:
        status = "RUNNING"
        if ctx.current_state in (WorkflowState.COMPLETED, WorkflowState.FAILED, WorkflowState.BLOCKED):
            status = ctx.current_state.value
        elif ctx.current_state in (WorkflowState.NEEDS_CLARIFICATION, WorkflowState.AWAITING_APPROVAL):
            status = ctx.current_state.value

        db.upsert_platform_task(
            task_id=ctx.workflow_id,
            dashboard_type=ctx.dashboard_type,
            project_ref=ctx.project_ref,
            current_stage=ctx.current_state.value,
            status=status,
            state={
                "state_data": ctx.state_data,
                "history": ctx.history,
                "errors": ctx.errors,
            },
            events=ctx.events[-200:],
            error_message=ctx.errors[-1] if ctx.errors else None,
        )

    def publish_event(
        self,
        ctx: WorkflowContext,
        event_type: str,
        message: str,
        data: Optional[Dict[str, Any]] = None,
        *,
        new_state: Optional[WorkflowState] = None,
    ) -> Dict[str, Any]:
        if new_state is not None and new_state != ctx.current_state:
            ctx.transition(new_state, summary=message, metadata=data)
            evt = ctx.events[-1]
        else:
            evt = ctx.emit_event(event_type, message, data)
        self.persist(ctx)
        with self._lock:
            subs = list(self._subscribers.get(ctx.workflow_id, []))
        for q in subs:
            try:
                q.put_nowait(evt)
            except Exception:
                pass
        return evt

    def finish(self, ctx: WorkflowContext, terminal_state: WorkflowState, message: str = "") -> None:
        self.publish_event(ctx, "done", message or terminal_state.value, {"final_stage": terminal_state.value}, new_state=terminal_state)
        with self._lock:
            subs = list(self._subscribers.get(ctx.workflow_id, []))
        for q in subs:
            try:
                q.put_nowait(None)
            except Exception:
                pass

    def get_workflow(self, workflow_id: str) -> Optional[WorkflowContext]:
        with self._lock:
            if workflow_id in self._contexts:
                return self._contexts[workflow_id]
        row = db.get_platform_task(workflow_id)
        if not row:
            return None
        st = row.get("state") or {}
        try:
            wf_state = WorkflowState(row["current_stage"])
        except ValueError:
            wf_state = WorkflowState.INITIALIZED
        ctx = WorkflowContext(
            workflow_id=workflow_id,
            current_state=wf_state,
            dashboard_type=row["dashboard_type"],
            project_ref=row["project_ref"],
            history=list(st.get("history") or []),
            events=list(row.get("events") or []),
            state_data=dict(st.get("state_data") or {}),
            errors=list(st.get("errors") or []),
        )
        with self._lock:
            self._contexts[workflow_id] = ctx
        return ctx

    def stream_sse(self, workflow_id: str) -> Iterator[str]:
        """Yield Server-Sent Events lines replaying stored history and following live updates."""
        ctx = self.get_workflow(workflow_id)
        if ctx is None:
            yield f"event: error\ndata: {json.dumps({'error': f'Task {workflow_id} not found'})}\n\n"
            return

        q: queue.Queue[Optional[Dict[str, Any]]] = queue.Queue()
        with self._lock:
            self._subscribers.setdefault(workflow_id, []).append(q)
            snapshot_events = list(ctx.events)
            is_terminal = ctx.current_state in (
                WorkflowState.COMPLETED,
                WorkflowState.FAILED,
                WorkflowState.BLOCKED,
                WorkflowState.NEEDS_CLARIFICATION,
            )

        try:
            last_seq = 0
            for evt in snapshot_events:
                last_seq = max(last_seq, int(evt.get("seq", 0)))
                yield f"event: {evt.get('type', 'message')}\ndata: {json.dumps(evt, default=str)}\n\n"
            if is_terminal:
                return
            while True:
                try:
                    evt = q.get(timeout=15.0)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                if evt is None:
                    return
                if int(evt.get("seq", 0)) <= last_seq:
                    continue
                last_seq = int(evt.get("seq", 0))
                yield f"event: {evt.get('type', 'message')}\ndata: {json.dumps(evt, default=str)}\n\n"
                if evt.get("type") == "done":
                    return
        finally:
            with self._lock:
                lst = self._subscribers.get(workflow_id, [])
                if q in lst:
                    lst.remove(q)


engine = TaskWorkflowEngine()
