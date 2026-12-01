"""Comprehensive verification suite for Autonomous Build Studio (LLM-driven multi-file synthesis, recovery, review, persistence, SSE)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import httpx
import pytest

from backend.app.build_studio.service import build_service
from backend.app.database import DatabaseManager
from backend.app.hybrid_ai.providers import OllamaProvider
from backend.app.hybrid_ai.router import router
from backend.app.hybrid_ai.workflow import engine


@pytest.fixture()
def isolated_studio_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = DatabaseManager(tmp_path / "studio.db")
    import backend.app.build_studio.service as svc_mod
    import backend.app.config as cfg_mod
    import backend.app.database as db_mod
    import backend.app.hybrid_ai.workflow as wf_mod

    monkeypatch.setattr(cfg_mod.settings, "data_dir", tmp_path)
    monkeypatch.setattr(svc_mod.settings, "data_dir", tmp_path)
    monkeypatch.setattr(db_mod, "db", test_db)
    monkeypatch.setattr(svc_mod, "db", test_db)
    monkeypatch.setattr(wf_mod, "db", test_db)

    router.clear_provider_overrides()
    yield tmp_path, test_db
    router.clear_provider_overrides()


def _mock_ollama(responses_fn) -> OllamaProvider:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:7b"}]})
        if req.url.path == "/api/chat":
            body = json.loads(req.content.decode())
            text = responses_fn(body["messages"])
            return httpx.Response(
                200,
                json={"message": {"content": text}, "done": True, "prompt_eval_count": 20, "eval_count": 30},
            )
        return httpx.Response(404)

    return OllamaProvider(transport=httpx.MockTransport(handler))


def test_build_studio_reports_blocked_when_no_provider_available(isolated_studio_env) -> None:
    """Must NEVER simulate success when no live local/cloud provider is available."""
    def offline(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Ollama offline")

    router.register_provider("ollama", OllamaProvider(transport=httpx.MockTransport(offline)))
    res = build_service.build_project(
        requirement="Build an intrusion monitoring REST service with SQLite persistence",
        project_name="sec-monitor",
    )
    assert res["build_status"] == "BLOCKED"
    assert res["review"]["status"] == "BLOCKED"
    assert res["error"] is not None


def test_build_studio_clarification_multifile_recovery_and_persistence(isolated_studio_env) -> None:
    """Test clarification pause -> resume -> multi-file codegen -> pytest failure -> bounded repair -> VERIFIED + SQLite + SSE."""
    _, test_db = isolated_studio_env
    repair_called = {"count": 0}

    def responder(messages) -> str:
        sys_p = messages[0]["content"]
        usr_p = messages[-1]["content"]

        if "Requirements Intelligence Agent" in sys_p:
            return json.dumps({
                "summary": "SQLite alert store & analyzer",
                "objectives": ["Detect threshold anomalies", "Persist alerts in SQLite"],
                "functional_requirements": ["Record alerts", "Query alerts"],
                "database_needs": {"required": True, "engine": "sqlite3", "entities": ["alerts"]},
                "clarification_questions": ["What severity threshold triggers a critical alert?"],
                "complexity": "complex",
            })

        if "Architecture Agent" in sys_p:
            return json.dumps({
                "project_type": "security",
                "type": "SQLite Security Alert Engine",
                "backend": "Python + SQLite3",
                "frontend": "None (library + CLI)",
                "database": "SQLite3",
                "authentication": "Internal module boundary",
                "file_layout": ["storage.py", "detector.py", "test_detector.py", "README.md"],
            })

        if "Task Planning Agent" in sys_p:
            return json.dumps({
                "tasks": [
                    {"id": "1", "title": "Implement SQLite alert store", "role": "Database", "depends_on": [], "target_files": ["storage.py"]},
                    {"id": "2", "title": "Implement anomaly detector", "role": "Backend", "depends_on": ["1"], "target_files": ["detector.py"]},
                    {"id": "3", "title": "Write pytest verification suite & README", "role": "Testing", "depends_on": ["2"], "target_files": ["test_detector.py", "README.md"]},
                ]
            })

        if "Specialist Code Generation Agent" in sys_p:
            task_info = json.loads(usr_p)["task"]
            tid = task_info["id"]
            if tid == "1":
                return json.dumps({
                    "files": [{
                        "path": "storage.py",
                        "content": (
                            "import sqlite3\nfrom pathlib import Path\n\n"
                            "def init_db(db_path: Path) -> sqlite3.Connection:\n"
                            "    conn = sqlite3.connect(str(db_path))\n"
                            "    conn.execute('CREATE TABLE IF NOT EXISTS alerts (id INTEGER PRIMARY KEY, score INTEGER, level TEXT)')\n"
                            "    return conn\n\n"
                            "def save_alert(conn: sqlite3.Connection, score: int, level: str) -> None:\n"
                            "    conn.execute('INSERT INTO alerts (score, level) VALUES (?, ?)', (score, level))\n"
                            "    conn.commit()\n"
                        ),
                    }]
                })
            if tid == "2":
                # Deliberately inject an off-by-one bug (`>` instead of `>=`) so pytest fails and triggers bounded repair!
                return json.dumps({
                    "files": [{
                        "path": "detector.py",
                        "content": (
                            "from pathlib import Path\nfrom storage import init_db, save_alert\n\n"
                            "def classify_score(score: int) -> str:\n"
                            "    return 'CRITICAL' if score > 90 else 'INFO'\n\n"
                            "def record_event(db_path: Path, score: int) -> str:\n"
                            "    level = classify_score(score)\n"
                            "    conn = init_db(db_path)\n"
                            "    save_alert(conn, score, level)\n"
                            "    conn.close()\n"
                            "    return level\n"
                        ),
                    }]
                })
            return json.dumps({
                "files": [
                    {
                        "path": "test_detector.py",
                        "content": (
                            "from pathlib import Path\nfrom detector import classify_score, record_event\n\n"
                            "def test_boundary_score_is_critical(tmp_path: Path):\n"
                            "    assert classify_score(90) == 'CRITICAL'\n"
                            "    assert record_event(tmp_path / 'a.db', 90) == 'CRITICAL'\n"
                        ),
                    },
                    {"path": "README.md", "content": "# Security Monitor\nRun `pytest -v`.\n"},
                ]
            })

        if "Build Repair Agent" in sys_p:
            repair_called["count"] += 1
            return json.dumps({
                "note": "Fixed threshold boundary from > 90 to >= 90 in detector.py",
                "files": [{
                    "path": "detector.py",
                    "content": (
                        "from pathlib import Path\nfrom storage import init_db, save_alert\n\n"
                        "def classify_score(score: int) -> str:\n"
                        "    return 'CRITICAL' if score >= 90 else 'INFO'\n\n"
                        "def record_event(db_path: Path, score: int) -> str:\n"
                        "    level = classify_score(score)\n"
                        "    conn = init_db(db_path)\n"
                        "    save_alert(conn, score, level)\n"
                        "    conn.close()\n"
                        "    return level\n"
                    ),
                }],
            })

        if "independent QA reviewer" in sys_p:
            return json.dumps({"approved": True, "missing_requirements": [], "notes": "All requirements verified."})

        return "{}"

    router.register_provider("ollama", _mock_ollama(responder))

    # 1. Start build -> pauses for clarification
    initial = build_service.build_project(
        requirement="Build a security alert monitor persisting events in SQLite",
        project_name="sec-monitor",
    )
    assert initial["build_status"] == "NEEDS_CLARIFICATION"
    assert len(initial["clarification_questions"]) == 1

    # 2. Submit clarification -> runs full multi-file codegen -> fails pytest -> repairs -> passes -> VERIFIED!
    final = build_service.submit_clarifications(
        initial["project_id"],
        {"What severity threshold triggers a critical alert?": ">= 90"},
    )
    assert repair_called["count"] == 1
    assert final["build_status"] == "VERIFIED"
    assert final["review"]["status"] == "APPROVED"
    assert {f["path"] for f in final["files"]} == {"README.md", "detector.py", "storage.py", "test_detector.py"}

    # 3. Verify persistence in SQLite + SSE history replay
    persisted = test_db.get_build_project(initial["project_id"])
    assert persisted is not None
    assert persisted["build_status"] == "VERIFIED"
    sse_lines = list(engine.stream_sse(initial["project_id"]))
    assert any("VERIFIED" in ln for ln in sse_lines)


def test_build_studio_review_rejects_unsafe_shell_execution(isolated_studio_env) -> None:
    """Independent review must reject generated files introducing os.system or shell=True."""
    def bad_responder(messages) -> str:
        sys_p = messages[0]["content"]
        if "Requirements Intelligence Agent" in sys_p:
            return json.dumps({"summary": "CLI runner", "functional_requirements": ["Run command"], "clarification_questions": [], "complexity": "simple"})
        if "Architecture Agent" in sys_p:
            return json.dumps({"project_type": "module", "type": "Python Module", "file_layout": ["runner.py", "test_runner.py"]})
        if "Task Planning Agent" in sys_p:
            return json.dumps({"tasks": [{"id": "1", "title": "Generate runner", "role": "Backend", "depends_on": [], "target_files": ["runner.py", "test_runner.py"]}]})
        if "Specialist Code Generation Agent" in sys_p:
            return json.dumps({
                "files": [
                    {"path": "runner.py", "content": "import os\ndef run_cmd(x):\n    os.system(x)\n    return True\n"},
                    {"path": "test_runner.py", "content": "def test_stub():\n    assert True\n"},
                ]
            })
        return json.dumps({"approved": True})

    router.register_provider("ollama", _mock_ollama(bad_responder))
    res = build_service.build_project(requirement="Build a helper module to execute tasks", project_name="bad-runner", skip_clarification=True)
    assert res["build_status"] == "FAILED"
    assert res["review"]["status"] == "REJECTED"
    assert res["review"]["security_clearance"] == "FAILED"
    assert any("os.system" in f for f in res["review"]["findings"])
