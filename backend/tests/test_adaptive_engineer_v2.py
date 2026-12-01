"""End-to-end API & orchestration tests for Adaptive Engineer Import, Scope, Context Continuation, Edit/Approve/Rollback & AI Settings."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.database import DatabaseManager
from backend.app.hybrid_ai.providers import OllamaProvider
from backend.app.hybrid_ai.router import router
from backend.app.hybrid_ai.settings_store import AISettingsStore
from backend.app.main import app


@pytest.fixture()
def isolated_eng_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import sys

    test_db = DatabaseManager(tmp_path / "eng_v2.db")
    import backend.app.adaptive_engineer.orchestrator as orch_mod
    import backend.app.adaptive_engineer.workspace_sandbox as sb_mod
    import backend.app.api.ai_settings as ai_api_mod
    import backend.app.api.build_studio as bs_api_mod
    import backend.app.api.engineer as eng_api_mod
    import backend.app.config as cfg_mod
    import backend.app.database as db_mod
    import backend.app.hybrid_ai.workflow as wf_mod

    ss_mod = sys.modules["backend.app.hybrid_ai.settings_store"]
    router_mod = sys.modules["backend.app.hybrid_ai.router"]

    monkeypatch.setattr(cfg_mod.settings, "data_dir", tmp_path)
    monkeypatch.setattr(eng_api_mod.settings, "data_dir", tmp_path)
    monkeypatch.setattr(sb_mod, "_SANDBOX_BASE", tmp_path / "engineer_sandboxes")
    monkeypatch.setattr(db_mod, "db", test_db)
    monkeypatch.setattr(orch_mod, "db", test_db)
    monkeypatch.setattr(eng_api_mod, "db", test_db)
    monkeypatch.setattr(bs_api_mod, "db", test_db)
    monkeypatch.setattr(wf_mod, "db", test_db)
    monkeypatch.setattr(ss_mod, "db", test_db)

    store = AISettingsStore()
    monkeypatch.setattr(ss_mod, "settings_store", store)
    monkeypatch.setattr(router_mod, "settings_store", store)
    monkeypatch.setattr(ai_api_mod, "settings_store", store)

    router.clear_provider_overrides()
    yield tmp_path, test_db
    router.clear_provider_overrides()


def test_import_code_scope_continuation_approve_and_rollback(isolated_eng_env) -> None:
    tmp_path, _ = isolated_eng_env
    orig_code = "def compute_ratio(a: int, b: int) -> float:\n    return a / b\n"
    test_code = "import pytest\nfrom ratio import compute_ratio\n\ndef test_ok():\n    assert compute_ratio(6, 2) == 3.0\n\ndef test_zero():\n    with pytest.raises(ValueError):\n        compute_ratio(6, 0)\n"

    def ollama_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:7b"}]})
        if req.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": json.dumps({
                            "modified_source": "def compute_ratio(a: int, b: int) -> float:\n    if b == 0:\n        raise ValueError('denominator must be non-zero')\n    return a / b\n",
                            "note": "Guarded b == 0 with ValueError inside compute_ratio.",
                        })
                    },
                    "done": True,
                },
            )
        return httpx.Response(404)

    router.register_provider("ollama", OllamaProvider(transport=httpx.MockTransport(ollama_handler)))

    with TestClient(app) as client:
        # 1. Import source code via /api/engineer/import-code
        r_imp = client.post(
            "/api/engineer/import-code",
            json={"filename": "ratio.py", "code": orig_code},
        )
        assert r_imp.status_code == 200
        imp = r_imp.json()
        assert imp["loaded"] is True
        assert imp["language"] == "python"
        assert any(s["name"] == "compute_ratio" for s in imp["symbols"])
        task_id = imp["task_id"]
        proj_path = imp["project_path"]

        # 2. Read original file via /api/engineer/file
        r_file = client.get("/api/engineer/file", params={"project_path": proj_path, "file": "ratio.py"})
        assert r_file.status_code == 200
        assert r_file.json()["content"] == orig_code

        # 3. Context continuation attaches missing test file preserving task
        r_ctx = client.post(
            f"/api/engineer/tasks/{task_id}/context",
            json={"files": [{"path": "test_ratio.py", "content": test_code}], "note": "Added unit tests"},
        )
        assert r_ctx.status_code == 200
        assert r_ctx.json()["added_files"] == ["test_ratio.py"]

        # 4. Run repair scoped to function `compute_ratio` using Hybrid AI router
        r_rep = client.post(
            "/api/engineer/repair",
            json={
                "project_path": proj_path,
                "scope": "function",
                "scope_target": "compute_ratio",
                "objective": "error_correction",
                "task_id": task_id,
                "use_llm": True,
            },
        )
        assert r_rep.status_code == 200
        rep = r_rep.json()
        assert rep["final_status"] == "VERIFIED"
        assert rep["can_apply"] is True

        # Original disk file MUST remain unmodified prior to explicit approval!
        disk_ratio = Path(proj_path) / "ratio.py"
        assert disk_ratio.read_text(encoding="utf-8") == orig_code

        # 5. Approve patch -> modifies disk file
        r_app = client.post(f"/api/engineer/sessions/{rep['session_id']}/approve")
        assert r_app.status_code == 200
        assert "raise ValueError" in disk_ratio.read_text(encoding="utf-8")

        # 6. Rollback -> restores exact original file
        r_rb = client.post(f"/api/engineer/sessions/{rep['session_id']}/rollback")
        assert r_rb.status_code == 200
        assert disk_ratio.read_text(encoding="utf-8") == orig_code


def test_import_project_rejects_path_traversal_and_ai_settings_masks_keys(isolated_eng_env) -> None:
    with TestClient(app) as client:
        r_bad = client.post(
            "/api/engineer/import-project",
            json={"project_name": "evil", "files": [{"path": "../../outside.py", "content": "x=1"}]},
        )
        assert r_bad.status_code == 422

        r_set = client.post(
            "/api/ai/settings",
            json={"openai_api_key": "sk-secret-value-5678", "preference": "local_first"},
        )
        assert r_set.status_code == 200
        assert "sk-secret-value-5678" not in r_set.text
        assert r_set.json()["providers"]["openai"]["configured"] is True
        assert r_set.json()["providers"]["openai"]["masked_key"] == "sk-s...5678"
