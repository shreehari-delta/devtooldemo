"""Versioned SQLite database layer for audits, experiments, and model metadata."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.logging import get_logger

logger = get_logger("causalgate.database")

SCHEMA_VERSION = 5


class DatabaseManager:
    """Thread-safe SQLite wrapper with schema versioning and graceful error reporting."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise CausalGateError(
                ErrorCode.DATABASE_ERROR,
                f"Database error: {exc}",
                stage="database",
                recoverable=True,
                status_code=500,
            ) from exc
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )
            cur = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            current_v = int(cur["v"]) if cur and cur["v"] is not None else 0
            if current_v < 1:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audits (
                        id TEXT PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        language TEXT NOT NULL,
                        source_hash TEXT NOT NULL,
                        model_mode TEXT NOT NULL,
                        probability REAL NOT NULL,
                        verdict TEXT NOT NULL,
                        cwe_hint TEXT,
                        processing_time_ms REAL NOT NULL,
                        parser_warning_count INTEGER NOT NULL DEFAULT 0,
                        retained_source TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS experiments (
                        id TEXT PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        experiment_type TEXT NOT NULL,
                        model TEXT NOT NULL,
                        configuration_json TEXT NOT NULL,
                        status TEXT NOT NULL,
                        result_file_ref TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS model_metadata (
                        model_name TEXT PRIMARY KEY,
                        version TEXT NOT NULL,
                        checkpoint_hash TEXT,
                        training_status TEXT NOT NULL,
                        parameter_count INTEGER NOT NULL DEFAULT 0,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (1, datetime.now(timezone.utc).isoformat()),
                )
            if current_v < 2:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS checkpoints (
                        id TEXT PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        source_hash TEXT NOT NULL,
                        language TEXT NOT NULL,
                        risk_tag TEXT NOT NULL,
                        label TEXT,
                        probability REAL NOT NULL,
                        verdict TEXT NOT NULL,
                        iv_b64 TEXT NOT NULL,
                        ciphertext_b64 TEXT NOT NULL,
                        key_id TEXT NOT NULL,
                        metadata_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS pending_approvals (
                        approval_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        status TEXT NOT NULL,
                        language TEXT NOT NULL,
                        target_file TEXT,
                        original_source TEXT NOT NULL,
                        patched_source TEXT NOT NULL,
                        defender_json TEXT NOT NULL,
                        attacker_json TEXT NOT NULL,
                        verification_json TEXT NOT NULL,
                        firewall_json TEXT NOT NULL,
                        token_sha256 TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (2, datetime.now(timezone.utc).isoformat()),
                )
            if current_v < 3:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS repair_sessions (
                        session_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        project_dir TEXT NOT NULL,
                        sandbox_dir TEXT NOT NULL,
                        backup_dir TEXT NOT NULL,
                        project_fingerprint TEXT NOT NULL,
                        final_status TEXT NOT NULL,
                        can_apply INTEGER NOT NULL DEFAULT 0,
                        applied INTEGER NOT NULL DEFAULT 0,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (3, datetime.now(timezone.utc).isoformat()),
                )
            if current_v < 4:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ai_provider_config (
                        config_key TEXT PRIMARY KEY,
                        updated_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS build_projects (
                        project_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        project_name TEXT NOT NULL,
                        project_path TEXT NOT NULL,
                        requirement TEXT NOT NULL,
                        current_stage TEXT NOT NULL,
                        build_status TEXT NOT NULL,
                        approval_status TEXT NOT NULL DEFAULT 'PENDING',
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS platform_tasks (
                        task_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        dashboard_type TEXT NOT NULL,
                        project_ref TEXT NOT NULL,
                        current_stage TEXT NOT NULL,
                        status TEXT NOT NULL,
                        state_json TEXT NOT NULL,
                        events_json TEXT NOT NULL,
                        error_message TEXT
                    )
                    """
                )
                conn.execute(
                    "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (4, datetime.now(timezone.utc).isoformat()),
                )
            if current_v < 5:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS execution_records (
                        exec_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        dashboard_type TEXT NOT NULL,
                        workspace_dir TEXT NOT NULL,
                        command TEXT NOT NULL,
                        isolation_mode TEXT NOT NULL,
                        exit_code INTEGER,
                        duration_ms REAL NOT NULL,
                        stdout TEXT NOT NULL,
                        stderr TEXT NOT NULL,
                        metadata_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, datetime.now(timezone.utc).isoformat()),
                )

    def check_health(self) -> Dict[str, Any]:
        try:
            with self.connect() as conn:
                cnt = conn.execute("SELECT COUNT(*) AS c FROM audits").fetchone()["c"]
                return {
                    "ok": True,
                    "db_path": self.db_path.name,
                    "schema_version": SCHEMA_VERSION,
                    "audit_count": int(cnt),
                }
        except Exception as exc:
            return {"ok": False, "db_path": self.db_path.name, "error": str(exc)}

    def get_audit_stats(self) -> Dict[str, Any]:
        try:
            with self.connect() as conn:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_audits,
                        SUM(CASE WHEN verdict = 'POTENTIALLY_VULNERABLE' THEN 1 ELSE 0 END) AS potential_vulns,
                        AVG(processing_time_ms) AS avg_latency_ms
                    FROM audits
                    """
                ).fetchone()
                return {
                    "total_audits": int(row["total_audits"] or 0),
                    "potential_vulnerabilities": int(row["potential_vulns"] or 0),
                    "avg_latency_ms": round(float(row["avg_latency_ms"]), 2)
                    if row["avg_latency_ms"] is not None
                    else None,
                }
        except Exception:
            return {"total_audits": 0, "potential_vulnerabilities": 0, "avg_latency_ms": None}

    def insert_audit(
        self,
        *,
        language: str,
        source_hash: str,
        model_mode: str,
        probability: float,
        verdict: str,
        cwe_hint: Optional[str],
        processing_time_ms: float,
        parser_warning_count: int,
        retained_source: Optional[str] = None,
    ) -> str:
        audit_id = str(uuid.uuid4())
        ts = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO audits (
                    id, timestamp, language, source_hash, model_mode,
                    probability, verdict, cwe_hint, processing_time_ms,
                    parser_warning_count, retained_source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit_id,
                    ts,
                    language,
                    source_hash,
                    model_mode,
                    float(probability),
                    verdict,
                    cwe_hint,
                    float(processing_time_ms),
                    int(parser_warning_count),
                    retained_source,
                ),
            )
        return audit_id

    def list_audits(
        self,
        *,
        search: Optional[str] = None,
        verdict: Optional[str] = None,
        model: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        query = "SELECT id, timestamp, language, source_hash, model_mode, probability, verdict, cwe_hint, processing_time_ms, parser_warning_count, (retained_source IS NOT NULL) AS has_retained_source, retained_source FROM audits WHERE 1=1"
        params: List[Any] = []
        if verdict:
            query += " AND verdict = ?"
            params.append(verdict)
        if model:
            query += " AND model_mode = ?"
            params.append(model)
        if search:
            query += " AND (source_hash LIKE ? OR cwe_hint LIKE ? OR id LIKE ?)"
            pat = f"%{search}%"
            params.extend([pat, pat, pat])
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(int(limit))

        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            if not d["has_retained_source"]:
                d["retained_source"] = None
            out.append(d)
        return out

    def delete_audit(self, audit_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM audits WHERE id = ?", (audit_id,))
            return cur.rowcount > 0

    def upsert_model_metadata(
        self,
        *,
        model_name: str,
        version: str,
        checkpoint_hash: Optional[str],
        training_status: str,
        parameter_count: int,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO model_metadata (
                    model_name, version, checkpoint_hash, training_status, parameter_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_name) DO UPDATE SET
                    version=excluded.version,
                    checkpoint_hash=excluded.checkpoint_hash,
                    training_status=excluded.training_status,
                    parameter_count=excluded.parameter_count,
                    updated_at=excluded.updated_at
                """,
                (model_name, version, checkpoint_hash, training_status, int(parameter_count), ts),
            )

    def insert_experiment(
        self,
        *,
        experiment_type: str,
        model: str,
        configuration: Dict[str, Any],
        status: str,
        result_file_ref: Optional[str] = None,
    ) -> str:
        exp_id = str(uuid.uuid4())
        ts = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    id, timestamp, experiment_type, model, configuration_json, status, result_file_ref
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (exp_id, ts, experiment_type, model, json.dumps(configuration), status, result_file_ref),
            )
        return exp_id

    def list_experiments(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, timestamp, experiment_type, model, configuration_json, status, result_file_ref FROM experiments ORDER BY timestamp DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["configuration"] = json.loads(d.pop("configuration_json"))
            out.append(d)
        return out

    def insert_checkpoint(
        self,
        *,
        source_hash: str,
        language: str,
        risk_tag: str,
        label: str,
        probability: float,
        verdict: str,
        iv_b64: str,
        ciphertext_b64: str,
        key_id: str,
        metadata: Dict[str, Any],
    ) -> str:
        cp_id = str(uuid.uuid4())
        ts = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO checkpoints (
                    id, timestamp, source_hash, language, risk_tag, label,
                    probability, verdict, iv_b64, ciphertext_b64, key_id, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cp_id,
                    ts,
                    source_hash,
                    language,
                    risk_tag,
                    label,
                    float(probability),
                    verdict,
                    iv_b64,
                    ciphertext_b64,
                    key_id,
                    json.dumps(metadata),
                ),
            )
        return cp_id

    def list_checkpoints(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, source_hash, language, risk_tag, label,
                       probability, verdict, key_id, metadata_json
                FROM checkpoints
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metadata"] = json.loads(d.pop("metadata_json"))
            out.append(d)
        return out

    def get_checkpoint(self, cp_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM checkpoints WHERE id = ?", (cp_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["metadata"] = json.loads(d.pop("metadata_json"))
        return d

    def delete_checkpoint(self, cp_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM checkpoints WHERE id = ?", (cp_id,))
            return cur.rowcount > 0

    def upsert_approval(
        self,
        *,
        approval_id: str,
        status: str,
        language: str,
        target_file: Optional[str],
        original_source: str,
        patched_source: str,
        defender: Dict[str, Any],
        attacker: Dict[str, Any],
        verification: Dict[str, Any],
        firewall: Dict[str, Any],
        token_sha256: str,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO pending_approvals (
                    approval_id, created_at, updated_at, status, language, target_file,
                    original_source, patched_source, defender_json, attacker_json,
                    verification_json, firewall_json, token_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(approval_id) DO UPDATE SET
                    updated_at=excluded.updated_at,
                    status=excluded.status,
                    patched_source=excluded.patched_source,
                    defender_json=excluded.defender_json,
                    attacker_json=excluded.attacker_json,
                    verification_json=excluded.verification_json,
                    firewall_json=excluded.firewall_json
                """,
                (
                    approval_id,
                    ts,
                    ts,
                    status,
                    language,
                    target_file,
                    original_source,
                    patched_source,
                    json.dumps(defender),
                    json.dumps(attacker),
                    json.dumps(verification),
                    json.dumps(firewall),
                    token_sha256,
                ),
            )

    def get_approval(self, approval_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM pending_approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["defender"] = json.loads(d.pop("defender_json"))
        d["attacker"] = json.loads(d.pop("attacker_json"))
        d["verification"] = json.loads(d.pop("verification_json"))
        d["firewall"] = json.loads(d.pop("firewall_json"))
        return d

    def update_approval_status(self, approval_id: str, status: str) -> bool:
        ts = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE pending_approvals SET status = ?, updated_at = ? WHERE approval_id = ?",
                (status, ts, approval_id),
            )
            return cur.rowcount > 0

    def list_approvals(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT approval_id, created_at, updated_at, status, language, target_file, verification_json FROM pending_approvals ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["verification"] = json.loads(d.pop("verification_json"))
            out.append(d)
        return out

    def upsert_repair_session(
        self,
        *,
        session_id: str,
        project_dir: str,
        sandbox_dir: str,
        backup_dir: str,
        project_fingerprint: str,
        final_status: str,
        can_apply: bool,
        applied: bool,
        payload: Dict[str, Any],
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO repair_sessions (
                    session_id, created_at, updated_at, project_dir, sandbox_dir,
                    backup_dir, project_fingerprint, final_status, can_apply, applied, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    updated_at=excluded.updated_at,
                    final_status=excluded.final_status,
                    can_apply=excluded.can_apply,
                    applied=excluded.applied,
                    payload_json=excluded.payload_json
                """,
                (
                    session_id,
                    ts,
                    ts,
                    project_dir,
                    sandbox_dir,
                    backup_dir,
                    project_fingerprint,
                    final_status,
                    1 if can_apply else 0,
                    1 if applied else 0,
                    json.dumps(payload),
                ),
            )

    def get_repair_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM repair_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["can_apply"] = bool(d["can_apply"])
        d["applied"] = bool(d["applied"])
        d["payload"] = json.loads(d.pop("payload_json"))
        return d

    def list_repair_sessions(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT session_id, created_at, updated_at, project_dir, final_status, can_apply, applied FROM repair_sessions ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["can_apply"] = bool(d["can_apply"])
            d["applied"] = bool(d["applied"])
            out.append(d)
        return out

    def upsert_ai_config(self, config_key: str, payload: Dict[str, Any]) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO ai_provider_config (config_key, updated_at, payload_json)
                VALUES (?, ?, ?)
                ON CONFLICT(config_key) DO UPDATE SET
                    updated_at=excluded.updated_at,
                    payload_json=excluded.payload_json
                """,
                (config_key, ts, json.dumps(payload)),
            )

    def get_ai_config(self, config_key: str = "default") -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM ai_provider_config WHERE config_key = ?", (config_key,)
            ).fetchone()
        if not row:
            return None
        return json.loads(row["payload_json"])

    def upsert_build_project(
        self,
        *,
        project_id: str,
        project_name: str,
        project_path: str,
        requirement: str,
        current_stage: str,
        build_status: str,
        approval_status: str = "PENDING",
        payload: Dict[str, Any],
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO build_projects (
                    project_id, created_at, updated_at, project_name, project_path,
                    requirement, current_stage, build_status, approval_status, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    updated_at=excluded.updated_at,
                    project_name=excluded.project_name,
                    project_path=excluded.project_path,
                    requirement=excluded.requirement,
                    current_stage=excluded.current_stage,
                    build_status=excluded.build_status,
                    approval_status=excluded.approval_status,
                    payload_json=excluded.payload_json
                """,
                (
                    project_id,
                    ts,
                    ts,
                    project_name,
                    project_path,
                    requirement,
                    current_stage,
                    build_status,
                    approval_status,
                    json.dumps(payload, default=str),
                ),
            )

    def get_build_project(self, project_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM build_projects WHERE project_id = ?", (project_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        payload = json.loads(d.pop("payload_json"))
        payload.setdefault("created_at", d["created_at"])
        payload["updated_at"] = d["updated_at"]
        return payload

    def list_build_projects(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT project_id, created_at, updated_at, project_name, project_path, requirement, current_stage, build_status, approval_status FROM build_projects ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_platform_task(
        self,
        *,
        task_id: str,
        dashboard_type: str,
        project_ref: str,
        current_stage: str,
        status: str,
        state: Dict[str, Any],
        events: List[Dict[str, Any]],
        error_message: Optional[str] = None,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO platform_tasks (
                    task_id, created_at, updated_at, dashboard_type, project_ref,
                    current_stage, status, state_json, events_json, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    updated_at=excluded.updated_at,
                    project_ref=excluded.project_ref,
                    current_stage=excluded.current_stage,
                    status=excluded.status,
                    state_json=excluded.state_json,
                    events_json=excluded.events_json,
                    error_message=excluded.error_message
                """,
                (
                    task_id,
                    ts,
                    ts,
                    dashboard_type,
                    project_ref,
                    current_stage,
                    status,
                    json.dumps(state, default=str),
                    json.dumps(events, default=str),
                    error_message,
                ),
            )

    def get_platform_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM platform_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["state"] = json.loads(d.pop("state_json"))
        d["events"] = json.loads(d.pop("events_json"))
        return d

    def list_platform_tasks(self, dashboard_type: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if dashboard_type:
                rows = conn.execute(
                    "SELECT task_id, created_at, updated_at, dashboard_type, project_ref, current_stage, status, error_message FROM platform_tasks WHERE dashboard_type = ? ORDER BY updated_at DESC LIMIT ?",
                    (dashboard_type, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT task_id, created_at, updated_at, dashboard_type, project_ref, current_stage, status, error_message FROM platform_tasks ORDER BY updated_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [dict(r) for r in rows]

    def insert_execution_record(
        self,
        *,
        exec_id: str,
        dashboard_type: str,
        workspace_dir: str,
        command: str,
        isolation_mode: str,
        exit_code: Optional[int],
        duration_ms: float,
        stdout: str,
        stderr: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO execution_records (
                    exec_id, created_at, dashboard_type, workspace_dir, command,
                    isolation_mode, exit_code, duration_ms, stdout, stderr, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exec_id,
                    ts,
                    dashboard_type,
                    workspace_dir,
                    command[:1000],
                    isolation_mode,
                    exit_code,
                    float(duration_ms),
                    stdout[:8000],
                    stderr[:4000],
                    json.dumps(metadata or {}, default=str),
                ),
            )

    def list_execution_records(self, limit: int = 30, dashboard_type: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if dashboard_type:
                rows = conn.execute(
                    "SELECT * FROM execution_records WHERE dashboard_type = ? ORDER BY created_at DESC LIMIT ?",
                    (dashboard_type, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM execution_records ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metadata"] = json.loads(d.pop("metadata_json"))
            out.append(d)
        return out


db = DatabaseManager()
