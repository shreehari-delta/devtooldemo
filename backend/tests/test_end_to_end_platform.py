"""End-to-end verification tests for CausalGate AI platform:
- Test A: Adaptive Engineer SQL Injection (CWE-89) + Resource Leak (CWE-404) repair & real pytest execution
- Test B: Adaptive Engineer Student Result empty-list ZeroDivisionError repair & regression prevention
- Test C: Autonomous Build Studio full-stack Calculator (HTML/JS + FastAPI + SQLite history + pytest)
- Test D: Multi-provider inference verification, Ollama 0-model rule, Central Registry & Privacy Firewall
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Dict

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.adaptive_engineer.orchestrator import (
    analyze_target_project,
    approve_repair_session,
    rollback_repair_session,
    run_sequential_repair,
)
from backend.app.build_studio.service import build_service
from backend.app.core.security import sha256_text
from backend.app.database import DatabaseManager
from backend.app.hybrid_ai.model_registry import VerificationState, central_registry
from backend.app.hybrid_ai.providers import (
    AnthropicProvider,
    GeminiProvider,
    OllamaProvider,
    OpenAIProvider,
)
from backend.app.hybrid_ai.router import router
from backend.app.main import app


@pytest.fixture()
def isolated_platform_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = DatabaseManager(tmp_path / "platform.db")

    import importlib

    orch_mod = importlib.import_module("backend.app.adaptive_engineer.orchestrator")
    ws_mod = importlib.import_module("backend.app.adaptive_engineer.workspace_sandbox")
    ai_api_mod = importlib.import_module("backend.app.api.ai_settings")
    bs_mod = importlib.import_module("backend.app.build_studio.service")
    cfg_mod = importlib.import_module("backend.app.config")
    db_mod = importlib.import_module("backend.app.database")
    exec_mod = importlib.import_module("backend.app.execution.sandbox")
    reg_mod = importlib.import_module("backend.app.hybrid_ai.model_registry")
    rtr_mod = importlib.import_module("backend.app.hybrid_ai.router")
    ss_mod = importlib.import_module("backend.app.hybrid_ai.settings_store")
    wf_mod = importlib.import_module("backend.app.hybrid_ai.workflow")

    for mod in (cfg_mod, bs_mod, ws_mod):
        monkeypatch.setattr(mod.settings, "data_dir", tmp_path)
    for mod in (db_mod, orch_mod, bs_mod, exec_mod, reg_mod, ss_mod, wf_mod):
        monkeypatch.setattr(mod, "db", test_db)
    monkeypatch.setattr(cfg_mod.settings, "ollama_url", "http://localhost:11434")
    monkeypatch.setattr(ai_api_mod, "ai_router", router)
    monkeypatch.setattr(rtr_mod, "router", router)

    central_registry._records.clear()
    from backend.app.hybrid_ai.model_registry import _seed_catalog
    for m in _seed_catalog():
        central_registry._records[(m.provider, m.model_id)] = m

    router.clear_provider_overrides()
    yield tmp_path, test_db
    router.clear_provider_overrides()


def _make_ollama_mock(responder, models=None) -> OllamaProvider:
    models_list = models if models is not None else ["qwen2.5-coder:3b", "qwen2.5-coder:7b"]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in models_list]})
        if req.url.path == "/api/chat":
            body = json.loads(req.content.decode("utf-8"))
            text = responder(body["messages"], body.get("model", ""))
            return httpx.Response(
                200,
                json={
                    "message": {"content": text},
                    "done": True,
                    "prompt_eval_count": 32,
                    "eval_count": 48,
                },
            )
        return httpx.Response(404)

    return OllamaProvider(transport=httpx.MockTransport(handler))


def test_a_adaptive_engineer_sqli_and_leak_repair_e2e(isolated_platform_env) -> None:
    tmp_path, test_db = isolated_platform_env
    proj = tmp_path / "sqli_repo"
    proj.mkdir()
    vuln_code = (
        "import sqlite3\n\n"
        "def get_user(db_path: str, user_id: str):\n"
        "    conn = sqlite3.connect(db_path)\n"
        "    cur = conn.cursor()\n"
        "    query = f\"SELECT id, username FROM users WHERE id = '{user_id}'\"\n"
        "    cur.execute(query)\n"
        "    return cur.fetchone()\n"
    )
    repo_file = proj / "user_repo.py"
    repo_file.write_text(vuln_code, encoding="utf-8")
    orig_sha = sha256_text(vuln_code)

    # 1. Pre-repair static & security detection catches BOTH SQLi (CWE-89) and unclosed connection (CWE-404)
    baseline = analyze_target_project(str(proj))
    msgs = " ".join(c.get("root_cause", "") for c in baseline["root_causes"])
    assert "CWE-89" in msgs, msgs
    assert "CWE-404" in msgs, msgs

    # 2. Whitespace / blank-line only candidate MUST be rejected
    noop_cand = "\n" + vuln_code.replace("    conn =", "    conn =") + "\n\n"
    noop_res = run_sequential_repair(
        project_dir=str(proj),
        candidate_overrides={"user_repo.py": noop_cand},
        use_llm=False,
    )
    assert noop_res["final_status"] == "FAILED"
    assert noop_res["independent_review"]["decision"] == "REJECTED"
    assert noop_res["can_apply"] is False
    assert any("blank lines" in c.lower() or "whitespace" in c.lower() for c in noop_res["independent_review"]["concerns"])

    # 3. Genuine LLM pipeline (Analyst -> Semantic Repair -> Test Generation -> Distinct Critic)
    fixed_code = (
        "import sqlite3\n\n"
        "def get_user(db_path: str, user_id: str):\n"
        "    conn = sqlite3.connect(db_path)\n"
        "    try:\n"
        "        cur = conn.cursor()\n"
        "        cur.execute(\"SELECT id, username FROM users WHERE id = ?\", (user_id,))\n"
        "        return cur.fetchone()\n"
        "    finally:\n"
        "        conn.close()\n"
    )
    generated_test = (
        "import sqlite3\n"
        "from user_repo import get_user\n\n"
        "def _seed_db(path):\n"
        "    conn = sqlite3.connect(path)\n"
        "    conn.execute('CREATE TABLE users (id TEXT, username TEXT)')\n"
        "    conn.execute(\"INSERT INTO users VALUES ('u1', 'alice')\")\n"
        "    conn.execute(\"INSERT INTO users VALUES ('admin''s', 'quoted_user')\")\n"
        "    conn.commit()\n"
        "    conn.close()\n\n"
        "def test_valid_and_missing_user(tmp_path):\n"
        "    dbp = str(tmp_path / 'users.db')\n"
        "    _seed_db(dbp)\n"
        "    assert get_user(dbp, 'u1') == ('u1', 'alice')\n"
        "    assert get_user(dbp, 'missing') is None\n"
        "    assert get_user(dbp, \"admin's\") == (\"admin's\", 'quoted_user')\n\n"
        "def test_sqli_payload_blocked(tmp_path):\n"
        "    dbp = str(tmp_path / 'users.db')\n"
        "    _seed_db(dbp)\n"
        "    assert get_user(dbp, \"' OR '1'='1\") is None\n"
    )

    def responder(messages, model) -> str:
        sys_p = messages[0]["content"]
        if "Code Analyst" in sys_p:
            return json.dumps({
                "issues": ["SQL injection via f-string query interpolation", "Unclosed sqlite3 connection"],
                "expected_behavior": "Fetch single matching user safely using parameterized SQL and always close DB connection.",
                "regression_risks": ["Breaking tuple return shape for normal IDs"],
                "repair_plan": ["Use ? placeholder binding", "Wrap query execution in try/finally conn.close()"],
            })
        if "Code Repair Agent" in sys_p:
            return json.dumps({"modified_source": fixed_code, "note": "Parameterized SQL query and closed connection cleanly"})
        if "Test Engineer" in sys_p:
            return json.dumps({"test_code": generated_test})
        if "IndependentReviewAgent" in sys_p:
            return json.dumps({"decision": "APPROVED", "concerns": [], "assertions": ["Verified parameterized SQL + resource cleanup"]})
        return "{}"

    router.register_provider("ollama", _make_ollama_mock(responder))
    res = run_sequential_repair(project_dir=str(proj), use_llm=True)

    assert res["final_status"] == "VERIFIED", res["acceptance_gate"]
    assert res["can_apply"] is True
    assert res["applied"] is False
    # Original file remains untouched until explicit developer approval
    assert sha256_text(repo_file.read_text(encoding="utf-8")) == orig_sha
    # Real pytest failed on baseline vulnerable code and passed on candidate
    assert len(res["regression"]["resolved_failures"]) >= 1
    assert res["regression"]["after_passed"] == 2
    assert res["regression"]["skipped_count"] == 0
    assert any(t["stage"] == "adaptive_repair" and t["ok"] for t in res["llm_telemetry"])
    assert any(t["stage"] == "independent_review" and t.get("distinct_from_repair") for t in res["llm_telemetry"])
    assert len(test_db.list_execution_records(dashboard_type="adaptive_engineer")) >= 2

    # Explicit approval & rollback
    app_res = approve_repair_session(res["session_id"])
    assert app_res["applied_files"] == ["user_repo.py"]
    assert "conn.close()" in repo_file.read_text(encoding="utf-8")
    rollback_repair_session(res["session_id"])
    assert sha256_text(repo_file.read_text(encoding="utf-8")) == orig_sha


def test_b_student_result_empty_list_logic_repair_e2e(isolated_platform_env) -> None:
    tmp_path, _ = isolated_platform_env
    proj = tmp_path / "student_grade"
    proj.mkdir()
    buggy_code = (
        "def calculate_average(scores):\n"
        "    return sum(scores) / len(scores)\n"
    )
    grade_file = proj / "grades.py"
    grade_file.write_text(buggy_code, encoding="utf-8")

    # Static detector catches unchecked len(scores) divisor
    baseline = analyze_target_project(str(proj))
    assert any("ZeroDivisionError" in c.get("root_cause", "") or "len" in c.get("root_cause", "") for c in baseline["root_causes"])

    fixed_code = (
        "def calculate_average(scores):\n"
        "    if not scores:\n"
        "        return 0.0\n"
        "    return sum(scores) / len(scores)\n"
    )
    test_suite = (
        "from grades import calculate_average\n\n"
        "def test_valid_averages():\n"
        "    assert calculate_average([80, 90, 100]) == 90.0\n"
        "    assert calculate_average([42]) == 42.0\n\n"
        "def test_empty_scores_safe():\n"
        "    assert calculate_average([]) == 0.0\n"
    )

    def responder(messages, model) -> str:
        sys_p = messages[0]["content"]
        if "Code Analyst" in sys_p:
            return json.dumps({
                "issues": ["ZeroDivisionError when scores is empty"],
                "expected_behavior": "Return valid arithmetic mean for non-empty list and 0.0 for empty list.",
                "regression_risks": ["Altering valid score calculation"],
                "repair_plan": ["Guard empty scores before division"],
            })
        if "Code Repair Agent" in sys_p:
            return json.dumps({"modified_source": fixed_code, "note": "Added empty sequence guard preventing ZeroDivisionError"})
        if "Test Engineer" in sys_p:
            return json.dumps({"test_code": test_suite})
        if "IndependentReviewAgent" in sys_p:
            return json.dumps({"decision": "APPROVED", "concerns": [], "assertions": ["Valid averages preserved and empty input handled"]})
        return "{}"

    router.register_provider("ollama", _make_ollama_mock(responder))
    res = run_sequential_repair(project_dir=str(proj), use_llm=True)

    assert res["final_status"] == "VERIFIED", res["acceptance_gate"]
    assert res["regression"]["baseline_passed"] == 1
    assert len(res["regression"]["resolved_failures"]) == 1
    assert res["regression"]["after_passed"] == 2
    assert res["regression"]["skipped_count"] == 0
    assert grade_file.read_text(encoding="utf-8") == buggy_code


def test_c_build_studio_fullstack_calculator_app_e2e(isolated_platform_env) -> None:
    tmp_path, _ = isolated_platform_env

    calc_py = '''"""Responsive Calculator FastAPI backend with SQLite persistence."""
from __future__ import annotations
import sqlite3
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

def init_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS calc_history (id INTEGER PRIMARY KEY AUTOINCREMENT, expr TEXT, result REAL)"
        )
        conn.commit()
    finally:
        conn.close()

class CalcReq(BaseModel):
    a: float
    b: float
    op: str

def create_router(db_path: Path) -> APIRouter:
    init_db(db_path)
    r = APIRouter()

    @r.post("/calculate")
    def calculate(req: CalcReq):
        if req.op == "add":
            val = req.a + req.b
            sym = "+"
        elif req.op == "sub":
            val = req.a - req.b
            sym = "-"
        elif req.op == "mul":
            val = req.a * req.b
            sym = "*"
        elif req.op == "div":
            if req.b == 0:
                raise HTTPException(status_code=400, detail="Division by zero")
            val = req.a / req.b
            sym = "/"
        else:
            raise HTTPException(status_code=400, detail="Unsupported operator")
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("INSERT INTO calc_history (expr, result) VALUES (?, ?)", (f"{req.a} {sym} {req.b}", val))
            conn.commit()
        finally:
            conn.close()
        return {"result": val}

    @r.get("/history")
    def history():
        conn = sqlite3.connect(str(db_path))
        try:
            rows = conn.execute("SELECT id, expr, result FROM calc_history ORDER BY id DESC").fetchall()
            return {"items": [{"id": row[0], "expr": row[1], "result": row[2]} for row in rows]}
        finally:
            conn.close()

    return r
'''

    index_html = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Calculator</title></head>
<body>
  <main id="calc-app">
    <input id="a" type="number" /><select id="op"><option value="add">+</option><option value="div">/</option></select><input id="b" type="number" />
    <button id="go">Equals</button><div id="out"></div>
  </main>
  <script src="app.js"></script>
</body>
</html>
"""

    app_js = """async function runCalc(a, b, op) {
  const resp = await fetch('/calculate', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({a: Number(a), b: Number(b), op})
  });
  return resp.json();
}
"""

    calc_test = '''from fastapi import FastAPI
from fastapi.testclient import TestClient
from calc_api import create_router

def test_calculator_api_and_sqlite_history(tmp_path):
    app = FastAPI()
    app.include_router(create_router(tmp_path / "hist.db"))
    client = TestClient(app)

    r1 = client.post("/calculate", json={"a": 12, "b": 8, "op": "add"})
    assert r1.status_code == 200
    assert r1.json()["result"] == 20.0

    r2 = client.post("/calculate", json={"a": 6, "b": 7, "op": "mul"})
    assert r2.json()["result"] == 42.0

    r_zero = client.post("/calculate", json={"a": 10, "b": 0, "op": "div"})
    assert r_zero.status_code == 400

    hist = client.get("/history").json()["items"]
    assert len(hist) == 2
'''

    def responder(messages, model) -> str:
        sys_p = messages[0]["content"]
        usr_p = messages[-1]["content"]
        if "Requirements Intelligence Agent" in sys_p:
            return json.dumps({
                "summary": "Full-stack responsive calculator with FastAPI API and SQLite history",
                "objectives": ["Arithmetic API", "SQLite calculation history", "Responsive web UI"],
                "functional_requirements": ["Add/sub/mul/div", "Persist history", "Divide by zero error"],
                "database_needs": {"required": True, "engine": "sqlite3", "entities": ["calc_history"]},
                "apis": ["POST /calculate", "GET /history"],
                "clarification_questions": [],
                "complexity": "complex",
            })
        if "Architecture Agent" in sys_p:
            return json.dumps({
                "project_type": "fullstack",
                "type": "FastAPI + HTML/JS + SQLite Calculator",
                "backend": "FastAPI + SQLite3",
                "frontend": "Responsive HTML5 + Vanilla JS",
                "database": "SQLite3",
                "authentication": "None (public calculator)",
                "security_controls": ["No eval()", "Parameterized SQL"],
                "api_spec": [{"method": "POST", "path": "/calculate", "description": "Compute & log"}],
                "file_layout": ["calc_api.py", "static/index.html", "static/app.js", "tests/test_calculator.py"],
            })
        if "Task Planning Agent" in sys_p:
            return json.dumps({
                "tasks": [
                    {"id": "t1", "title": "Calculator API + SQLite", "role": "backend", "depends_on": [], "target_files": ["calc_api.py"]},
                    {"id": "t2", "title": "Responsive Calculator UI", "role": "frontend", "depends_on": ["t1"], "target_files": ["static/index.html", "static/app.js"]},
                    {"id": "t3", "title": "API + DB Verification Tests", "role": "qa", "depends_on": ["t1"], "target_files": ["tests/test_calculator.py"]},
                ]
            })
        if "Specialist Code Generation Agent" in sys_p:
            if '"id": "t1"' in usr_p:
                return json.dumps({"files": [{"path": "calc_api.py", "content": calc_py}]})
            if '"id": "t2"' in usr_p:
                return json.dumps({"files": [
                    {"path": "static/index.html", "content": index_html},
                    {"path": "static/app.js", "content": app_js},
                ]})
            return json.dumps({"files": [{"path": "tests/test_calculator.py", "content": calc_test}]})
        if "independent QA reviewer" in sys_p:
            return json.dumps({"approved": True, "missing_requirements": [], "notes": "Calculator UI, API, SQLite history, and pytest verified."})
        return "{}"

    router.register_provider("ollama", _make_ollama_mock(responder))
    res = build_service.build_project(
        requirement="Build a responsive calculator web application with frontend UI, Python FastAPI backend API, SQLite calculation history, and automated tests.",
        project_name="calculator-pro",
        skip_clarification=True,
    )

    assert res["build_status"] == "VERIFIED", res
    assert res["review"]["status"] == "APPROVED"
    paths = {f["path"] for f in res["files"]}
    assert {"calc_api.py", "static/index.html", "static/app.js", "tests/test_calculator.py"}.issubset(paths)
    assert any(c["stage"].startswith("codegen:") for c in res["model_calls"])
    assert res["build_evidence"]["passed"] is True
    assert any(c["check"] == "pytest" and c["exit_code"] == 0 for c in res["build_evidence"]["checks"])


def test_d_provider_registry_verification_states_and_privacy(isolated_platform_env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    # 1. Empty Ollama tags -> MODEL_UNAVAILABLE (server up, 0 models)
    router.register_provider("ollama", _make_ollama_mock(lambda m, md: "OK", models=[]))
    av0 = router.test_provider("ollama")
    assert av0.available is False
    assert av0.error_code == "MODEL_UNAVAILABLE"

    snap0 = central_registry.snapshot(live_probes=router.check_all_providers())
    ollama_entries = [m for m in snap0["models"] if m["provider"] == "ollama"]
    assert all(m["verification_state"] == VerificationState.MODEL_UNAVAILABLE.value for m in ollama_entries)
    assert snap0["non_llm_security_models"][0]["name"] == "causalgate"
    assert snap0["host_memory"]["recommended_model"] in {"qwen2.5-coder:1.5b", "qwen2.5-coder:3b", "qwen2.5-coder:7b"}

    # 2. Multi-provider inference verification + AUTH_ERROR / RATE_LIMIT
    def openai_ok(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}]})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        })

    def gemini_ok(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"models": [{"name": "models/gemini-2.5-flash"}]})
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "OK"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 1, "totalTokenCount": 6},
        })

    def anthropic_401(req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid x-api-key"}})

    router.register_provider("openai", OpenAIProvider(api_key="sk-test-1234", transport=httpx.MockTransport(openai_ok)))
    router.register_provider("gemini", GeminiProvider(api_key="AIzaTest1234", transport=httpx.MockTransport(gemini_ok)))
    router.register_provider("anthropic", AnthropicProvider(api_key="sk-ant-bad", transport=httpx.MockTransport(anthropic_401)))

    v_oa = router.verify_inference("openai", "gpt-4o-mini")
    v_gm = router.verify_inference("gemini", "gemini-2.5-flash")
    v_an = router.verify_inference("anthropic", "claude-3-5-sonnet-latest")
    assert v_oa["ok"] is True and v_oa["state"] == VerificationState.INFERENCE_SUCCESS.value
    assert v_gm["ok"] is True and v_gm["state"] == VerificationState.INFERENCE_SUCCESS.value
    assert v_an["ok"] is False and v_an["state"] == VerificationState.INFERENCE_FAILED.value
    assert v_an["error_code"] == "AUTH_ERROR"

    # 3. API endpoints /api/ai/registry and /api/ai/verify-inference via TestClient
    client = TestClient(app)
    r_reg = client.get("/api/ai/registry")
    assert r_reg.status_code == 200
    body = r_reg.json()
    assert body["non_llm_security_models"][0]["name"] == "causalgate"
    assert any(m["provider"] == "openai" and m["verification_state"] == "Inference successful" for m in body["models"])

    # 4. Rate limit on OpenAI + Strict Local Privacy Check
    def openai_429(req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})

    router.register_provider("openai", OpenAIProvider(api_key="sk-test-1234", transport=httpx.MockTransport(openai_429)))
    v_rl = router.verify_inference("openai", "gpt-4o-mini")
    assert v_rl["ok"] is False and v_rl["error_code"] == "RATE_LIMIT"

    from backend.app.hybrid_ai.settings_store import settings_store
    from backend.app.hybrid_ai.providers import ChatMessage
    settings_store.update_settings({"privacy_mode": "strict_local", "preference": "local_first"})
    offline_ollama = OllamaProvider(transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("down"))))
    router.register_provider("ollama", offline_ollama)
    strict_res = router.generate([ChatMessage(role="user", content="secret key sk-1234567890abcdef")], task_name="code_repair")
    assert strict_res.ok is False
