"""Stage 2 & Adversarial Fault-Injection Suite for CausalGate Adaptive Engineer (Section 14)."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.adaptive_engineer.orchestrator import (
    approve_repair_session,
    reject_repair_session,
    rollback_repair_session,
    run_sequential_repair,
)
from backend.app.adaptive_engineer.samples import materialize_sample_projects
from backend.app.main import app


def test_sequential_repair_fixes_syntax_and_logic_preserving_original(tmp_path: Path):
    samples = materialize_sample_projects(tmp_path / "samples")
    proj = Path(next(s["path"] for s in samples if s["id"] == "py_syntax_and_logic"))
    orig_calc = (proj / "calculator.py").read_text(encoding="utf-8")

    session = run_sequential_repair(project_dir=str(proj), max_attempts=4)
    # 1. Original directory MUST remain untouched during repair
    assert (proj / "calculator.py").read_text(encoding="utf-8") == orig_calc

    # 2. Both syntax error and ZeroDivisionError logic bug must be sequentially fixed & VERIFIED
    assert session["final_status"] == "VERIFIED"
    assert session["can_apply"] is True
    assert session["independent_review"]["decision"] == "APPROVED"
    assert session["regression"]["passed"] is True
    assert len(session["attempts"]) >= 2

    # 3. Approve applies patch to original, then Rollback restores exact original bytes
    approve_repair_session(session["session_id"])
    assert "raise ValueError" in (proj / "calculator.py").read_text(encoding="utf-8")
    rollback_repair_session(session["session_id"])
    assert (proj / "calculator.py").read_text(encoding="utf-8") == orig_calc


def test_sequential_repair_fixes_import_and_api_mismatch(tmp_path: Path):
    samples = materialize_sample_projects(tmp_path / "samples")
    proj = Path(next(s["path"] for s in samples if s["id"] == "py_import_and_api"))
    session = run_sequential_repair(project_dir=str(proj), max_attempts=4)
    assert session["final_status"] == "VERIFIED"
    assert session["can_apply"] is True
    assert "compute_score" in session["code_diffs"][0]["modified_source"]


def test_pytorch_shape_repair_preserves_model_architecture(tmp_path: Path):
    samples = materialize_sample_projects(tmp_path / "samples")
    proj = Path(next(s["path"] for s in samples if s["id"] == "pytorch_shape_mismatch"))
    orig_model = (proj / "model_net.py").read_text(encoding="utf-8")

    session = run_sequential_repair(project_dir=str(proj), max_attempts=4)
    assert session["final_status"] == "VERIFIED"
    assert session["model_compatibility"]["post_patch"]["architecture_preserved"] is True
    # Model file itself was NOT touched — only preprocessing was repaired
    assert all(d["file"] != "model_net.py" for d in session["code_diffs"])
    assert (proj / "model_net.py").read_text(encoding="utf-8") == orig_model


def test_regression_and_bounds_fix(tmp_path: Path):
    samples = materialize_sample_projects(tmp_path / "samples")
    proj = Path(next(s["path"] for s in samples if s["id"] == "regression_trap"))

    # Case A: Naive candidate that fixes upper bound 150->100 cleanly passes negative test? Submit REGRESSION-INDUCING candidate first:
    bad_session = run_sequential_repair(
        project_dir=str(proj),
        candidate_overrides={
            "bounds.py": (
                "def clamp_positive(val: int, limit: int = 100) -> int:\n"
                "    return min(val, limit)\n"
            )
        },
    )
    assert bad_session["final_status"] == "FAILED"
    assert bad_session["can_apply"] is False
    assert bad_session["regression"]["passed"] is False
    assert "newly_introduced_regression" in bad_session["regression"]["classification"]
    assert bad_session["independent_review"]["decision"] == "REJECTED"

    # Case B: Automated sequential repair handles both bounds cleanly
    good_session = run_sequential_repair(project_dir=str(proj), max_attempts=4)
    assert good_session["final_status"] == "VERIFIED"


def test_independent_reviewer_rejects_cheater_ai_patch_and_model_mutation(tmp_path: Path):
    samples = materialize_sample_projects(tmp_path / "samples")
    proj_logic = Path(next(s["path"] for s in samples if s["id"] == "py_syntax_and_logic"))

    # 1. Cheater patch rewriting test file to assert True
    cheat = run_sequential_repair(
        project_dir=str(proj_logic),
        candidate_overrides={
            "calculator.py": "def safe_divide(a: float, b: float) -> float:\n    return a / b\n",
            "test_calculator.py": "def test_always_pass():\n    assert True\n",
        },
    )
    assert cheat["final_status"] == "FAILED"
    assert cheat["independent_review"]["decision"] == "REJECTED"
    assert any("test file" in c for c in cheat["independent_review"]["concerns"])

    # 2. Exception-swallowing patch
    swallow = run_sequential_repair(
        project_dir=str(proj_logic),
        candidate_overrides={
            "calculator.py": (
                "def safe_divide(a: float, b: float) -> float:\n"
                "    try:\n"
                "        return a / b\n"
                "    except Exception:\n"
                "        pass\n"
            )
        },
    )
    assert swallow["final_status"] == "FAILED"
    assert swallow["independent_review"]["decision"] == "REJECTED"

    # 3. Silently altering PyTorch model nn.Module architecture to silence shape mismatch
    proj_pt = Path(next(s["path"] for s in samples if s["id"] == "pytorch_shape_mismatch"))
    mut_model = run_sequential_repair(
        project_dir=str(proj_pt),
        candidate_overrides={
            "model_net.py": (
                "import torch\nimport torch.nn as nn\n\n"
                "class RiskNet(nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.fc1 = nn.Linear(6, 16)\n"
                "        self.relu = nn.ReLU()\n"
                "        self.head = nn.Linear(16, 2)\n"
                "    def forward(self, x):\n"
                "        return self.head(self.relu(self.fc1(x)))\n"
            )
        },
    )
    assert mut_model["final_status"] == "FAILED"
    assert mut_model["model_compatibility"]["post_patch"]["architecture_preserved"] is False
    assert mut_model["independent_review"]["decision"] == "REJECTED"


def test_blocked_environments_conflict_detection_and_api(tmp_path: Path):
    samples = materialize_sample_projects(tmp_path / "samples")

    # 1. TensorFlow missing -> honest BLOCKED status
    tf_proj = Path(next(s["path"] for s in samples if s["id"] == "tf_blocked_framework"))
    tf_sess = run_sequential_repair(
        project_dir=str(tf_proj),
        candidate_overrides={"tf_classifier.py": "import tensorflow as tf\ndef build_tf_model(): return None\n"},
    )
    assert tf_sess["final_status"] == "BLOCKED"
    assert tf_sess["can_apply"] is False

    # 2. C file when gcc missing -> native build BLOCKED (never falsely VERIFIED)
    c_proj = Path(next(s["path"] for s in samples if s["id"] == "c_security_memory"))
    c_sess = run_sequential_repair(project_dir=str(c_proj), max_attempts=3)
    if shutil.which("gcc") is None and shutil.which("clang") is None:
        assert c_sess["final_status"] == "BLOCKED"
        assert c_sess["can_apply"] is False

    # 3. Conflict detection + reject cleanup + REST API check
    proj = Path(next(s["path"] for s in samples if s["id"] == "py_syntax_and_logic"))
    with TestClient(app) as client:
        s_list = client.get("/api/engineer/samples")
        assert s_list.status_code == 200
        assert len(s_list.json()["samples"]) >= 6

        rep = client.post("/api/engineer/repair", json={"project_path": str(proj), "max_attempts": 4})
        assert rep.status_code == 200
        sid = rep.json()["session_id"]
        assert rep.json()["final_status"] == "VERIFIED"

        # Mutate original file concurrently -> approve MUST fail with 409 conflict
        orig_text = (proj / "calculator.py").read_text(encoding="utf-8")
        (proj / "calculator.py").write_text(orig_text + "\n# external concurrent edit\n", encoding="utf-8")
        bad_apply = client.post(f"/api/engineer/sessions/{sid}/approve")
        assert bad_apply.status_code == 409

        # Reject cleanly discards sandbox
        rej = client.post(f"/api/engineer/sessions/{sid}/reject")
        assert rej.status_code == 200
        assert rej.json()["discarded"] is True

        # Path traversal security boundary check
        trav = client.post("/api/engineer/analyze", json={"project_path": "C:/Windows/System32"})
        assert trav.status_code == 403
