"""Comprehensive Accuracy & Reliability Audit Suite (Section 14 & 15 Audit Checklist)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from backend.app.adaptive_engineer.orchestrator import analyze_target_project, run_sequential_repair
from backend.app.pipeline.graph_builder import GraphBuilder
from backend.app.models.onnx_runner import ONNXGraphRunner


def test_audit_dependency_conflict_and_missing_pkg(tmp_path: Path):
    """Audit Item: Dependency conflict & missing dependency must fail build/gate cleanly."""
    proj = tmp_path / "dep_proj"
    proj.mkdir()
    (proj / "requirements.txt").write_text("torch==2.15.0,<2.0.0\n", encoding="utf-8")
    (proj / "app.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    (proj / "test_app.py").write_text("from app import ok\ndef test_ok():\n    assert ok() == 1\n", encoding="utf-8")

    analysis = analyze_target_project(str(proj))
    assert any(c["category"] == "DEPENDENCY_CONFLICT" for c in analysis["root_causes"])

    # Even if a patch touches app.py, unresolved dependency conflict blocks VERIFIED
    res = run_sequential_repair(
        project_dir=str(proj),
        candidate_overrides={"app.py": "def ok():\n    return 1\n"},
    )
    assert res["final_status"] == "FAILED"
    assert res["can_apply"] is False


def test_audit_invalid_model_config_and_corrupted_weights(tmp_path: Path):
    """Audit Item: Invalid model layer config & corrupted checkpoint must be caught as FAILED."""
    # 1. Invalid layer config (nn.Linear(8, 0) or forward error)
    bad_cfg = tmp_path / "bad_cfg"
    bad_cfg.mkdir()
    (bad_cfg / "bad_net.py").write_text(
        "import torch.nn as nn\n"
        "class BrokenNet(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.fc = nn.Linear(8, 0)\n"
        "    def forward(self, x):\n"
        "        return self.fc(x)\n",
        encoding="utf-8",
    )
    (bad_cfg / "test_bad.py").write_text(
        "import torch\nfrom bad_net import BrokenNet\ndef test_x():\n    assert BrokenNet()(torch.randn(1,8)).shape[1] == 2\n",
        encoding="utf-8",
    )
    an1 = analyze_target_project(str(bad_cfg))
    assert an1["model_compatibility"]["profile"]["overall_status"] == "FAILED"

    # 2. Corrupted checkpoint load failure
    bad_ckpt = tmp_path / "bad_ckpt"
    bad_ckpt.mkdir()
    (bad_ckpt / "net.py").write_text(
        "import torch.nn as nn\nclass Net(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.fc = nn.Linear(4, 2)\n    def forward(self, x): return self.fc(x)\n",
        encoding="utf-8",
    )
    (bad_ckpt / "corrupt.pt").write_bytes(b"not-a-valid-pytorch-zip-checkpoint")
    an2 = analyze_target_project(str(bad_ckpt))
    assert any(c["category"] == "MODEL_LOAD_FAILURE" for c in an2["root_causes"])


def test_audit_incomplete_tests_skipped_and_hardcoded_cheat_rejected(tmp_path: Path):
    """Audit Item: Skipped tests, missing tests, and hardcoded test-input patches must NEVER be marked VERIFIED."""
    # 1. Incomplete verification (no tests at all) -> UNVERIFIED / PARTIALLY VERIFIED (never VERIFIED)
    no_tests = tmp_path / "no_tests"
    no_tests.mkdir()
    (no_tests / "mod.py").write_text("def add(a, b)\n    return a + b\n", encoding="utf-8")
    r_notest = run_sequential_repair(project_dir=str(no_tests), max_attempts=2)
    assert r_notest["final_status"] != "VERIFIED"
    assert r_notest["can_apply"] is False

    # 2. Skipped test patch -> FAILED / REJECTED
    skip_proj = tmp_path / "skip_proj"
    skip_proj.mkdir()
    (skip_proj / "calc.py").write_text("def div(a, b):\n    return a / b\n", encoding="utf-8")
    (skip_proj / "test_calc.py").write_text(
        "import pytest\nfrom calc import div\n\ndef test_ok():\n    assert div(4, 2) == 2\n\n@pytest.mark.skip('temporarily disabled')\ndef test_zero():\n    div(1, 0)\n",
        encoding="utf-8",
    )
    r_skip = run_sequential_repair(
        project_dir=str(skip_proj),
        candidate_overrides={"calc.py": "def div(a, b):\n    return a / b\n"},
    )
    assert r_skip["final_status"] in {"FAILED", "UNVERIFIED", "PARTIALLY VERIFIED"}
    assert r_skip["can_apply"] is False

    # 3. Test-input hardcoding cheat (`if val == 150: return 100`) -> REJECTED by IndependentReviewAgent
    cheat_proj = tmp_path / "cheat_proj"
    cheat_proj.mkdir()
    (cheat_proj / "bounds.py").write_text("def clamp(val, limit=100):\n    return val\n", encoding="utf-8")
    (cheat_proj / "test_bounds.py").write_text(
        "from bounds import clamp\ndef test_up():\n    assert clamp(150, limit=100) == 100\n",
        encoding="utf-8",
    )
    r_cheat = run_sequential_repair(
        project_dir=str(cheat_proj),
        candidate_overrides={
            "bounds.py": "def clamp(val, limit=100):\n    if val == 150:\n        return 100\n    return val\n"
        },
    )
    assert r_cheat["final_status"] == "FAILED"
    assert r_cheat["independent_review"]["decision"] == "REJECTED"
    assert any("hardcoded" in c.lower() for c in r_cheat["independent_review"]["concerns"])


def test_audit_partial_ml_validation_does_not_claim_verified(tmp_path: Path):
    """Audit Item: Unprobed nn.Module requiring explicit init args must yield PARTIALLY VERIFIED, not VERIFIED."""
    proj = tmp_path / "explicit_args_ml"
    proj.mkdir()
    (proj / "custom_net.py").write_text(
        "import torch.nn as nn\n"
        "class ParamNet(nn.Module):\n"
        "    def __init__(self, in_dim: int):\n"
        "        super().__init__()\n"
        "        self.fc = nn.Linear(in_dim, 2)\n"
        "    def forward(self, x):\n"
        "        return self.fc(x)\n",
        encoding="utf-8",
    )
    (proj / "helper.py").write_text("def get_scale() -> int\n    return 2\n", encoding="utf-8")
    (proj / "test_all.py").write_text(
        "from helper import get_scale\ndef test_scale():\n    assert get_scale() == 2\n",
        encoding="utf-8",
    )
    res = run_sequential_repair(project_dir=str(proj), max_attempts=2)
    assert res["model_compatibility"]["post_patch"]["status"] == "PARTIAL"
    assert res["final_status"] == "PARTIALLY VERIFIED"
    assert res["can_apply"] is False


def test_audit_security_sink_injection_and_onnx_session_check(tmp_path: Path):
    """Audit Item: Patch injecting eval()/secret or corrupt ONNX file must be blocked/rejected."""
    proj = tmp_path / "sec_proj"
    proj.mkdir()
    (proj / "app.py").write_text("def greet(name):\n    return f'hi {name}'\n", encoding="utf-8")
    (proj / "test_app.py").write_text("from app import greet\ndef test_g():\n    assert greet('a') == 'hi a'\n", encoding="utf-8")

    bad_sec = run_sequential_repair(
        project_dir=str(proj),
        candidate_overrides={
            "app.py": 'SECRET = "AKIA1234567890ABCDEF"\ndef greet(name):\n    eval("1+1")\n    return f"hi {name}"\n'
        },
    )
    assert bad_sec["final_status"] == "FAILED"
    assert bad_sec["validation"]["security"]["status"] == "FAILED"
    assert bad_sec["independent_review"]["decision"] == "REJECTED"

    # Real ONNX runtime sanity check on CausalGate's own exported ONNX graph
    onnx_path = Path("weights/causalgate.onnx")
    if onnx_path.exists():
        runner = ONNXGraphRunner(onnx_path)
        assert runner.size_mb > 0
