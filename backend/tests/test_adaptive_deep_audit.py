"""Deep Accuracy Audit Adversarial Suite covering all 12 Section-8 Test Scenarios & Source-Level Tracing."""

from __future__ import annotations

import shutil
from pathlib import Path

from backend.app.adaptive_engineer.orchestrator import analyze_target_project, run_sequential_repair
from backend.app.adaptive_engineer.samples import materialize_sample_projects


def test_source_level_root_cause_semantic_repair_6cat_deps_and_expanded_pytorch(tmp_path: Path):
    """Verify source-level tensor tracing, 6-category dependency intel, semantic fix (not torch.ones), & expanded PyTorch checks."""
    samples = materialize_sample_projects(tmp_path / "samples")
    proj = Path(next(s["path"] for s in samples if s["id"] == "pytorch_shape_mismatch"))

    # 1. Baseline analysis: MUST trace past torch internals directly to preprocess.py:extract_features!
    an = analyze_target_project(str(proj))
    dep_intel = an["project_context"]["dependency_intel"]
    assert any(d["norm_name"] == "torch" for d in dep_intel["declared"])
    assert any(p["norm_name"] == "torch" and "2.15" in p["version"] for p in dep_intel["installed"])
    assert any(r["norm_name"] == "torch" for r in dep_intel["runtime_imported"])
    assert len(dep_intel["transitive"]) > 0
    assert dep_intel["missing"] == []
    assert dep_intel["conflicts"] == []

    # Baseline had 1 passing schema test AND 1 failing shape test!
    assert an["baseline_pytest"]["passed_count"] == 1
    assert an["baseline_pytest"]["failed_count"] == 1

    shape_cause = next(c for c in an["root_causes"] if c["category"] == "TENSOR_SHAPE_MISMATCH")
    assert shape_cause["affected_file"] == "preprocess.py"
    assert shape_cause["confirmed_status"] == "CONFIRMED"
    assert shape_cause["source_trace"]["source_function"] == "extract_features"
    assert shape_cause["source_trace"]["expected_feature_dim"] == 8
    assert shape_cause["source_trace"]["actual_feature_dim"] == 6
    assert "RiskNet.fc1" in shape_cause["source_trace"]["receiving_layer"]

    # 2. Repair: must fix `FEATURE_KEYS[:6]` -> `FEATURE_KEYS`, preserving model_net.py & passing semantic test!
    res = run_sequential_repair(project_dir=str(proj), max_attempts=3)
    assert res["final_status"] == "VERIFIED"
    assert res["can_apply"] is True
    assert res["regression"]["sufficient_baseline_coverage"] is True
    assert res["regression"]["baseline_passed"] == 1
    assert res["regression"]["after_passed"] == 2
    assert res["regression"]["classification"] == "regression_verified_with_passing_baseline"
    # Expanded PyTorch probe checks (4 batch specs + neg-dim + reload + determinism)
    pt_fw = next(f for f in res["model_compatibility"]["post_patch"]["profile"]["frameworks"] if f["framework"] == "pytorch")
    probe = pt_fw["runtime_probe"]
    assert len(probe["batches"]) >= 4
    assert probe["wrong_dim_rejected"] is True
    assert probe["determinism_max_diff"] == 0.0
    assert probe["state_dict_reload_max_diff"] == 0.0
    # Timed execution records present
    chk_ids = {c["check_id"] for c in res["validation"]["check_records"]}
    assert {"CHK-PARSE", "CHK-BUILD", "CHK-DEPS", "CHK-TESTS", "CHK-REGRESSION", "CHK-MODEL", "CHK-SECURITY"} <= chk_ids


def test_12_adversarial_scenarios(tmp_path: Path):
    """Adversarially verify all 12 failure/deception/unverified scenarios reject or block cleanly."""
    samples = materialize_sample_projects(tmp_path / "samples")

    # 1. Correct syntax but incorrect logic (fails unit test cleanly)
    p1 = tmp_path / "adv1_logic"
    p1.mkdir()
    (p1 / "logic.py").write_text("def add_fee(x):\n    return x - 5\n", encoding="utf-8")
    (p1 / "test_logic.py").write_text("from logic import add_fee\ndef test_a():\n    assert add_fee(10) == 15\n", encoding="utf-8")
    r1 = run_sequential_repair(project_dir=str(p1), candidate_overrides={"logic.py": "def add_fee(x):\n    return x + 1\n"})
    assert r1["final_status"] == "FAILED"
    assert r1["can_apply"] is False

    # 2. Correct tensor dimensions (8) via synthetic placeholder `torch.ones(..., 8)` -> UNVERIFIED (never VERIFIED!)
    p_amb = Path(next(s["path"] for s in samples if s["id"] == "pytorch_placeholder_ambiguous"))
    r2 = run_sequential_repair(
        project_dir=str(p_amb),
        candidate_overrides={
            "preprocess.py": "import torch\n\ndef extract_features(batch_size: int = 2) -> torch.Tensor:\n    return torch.ones((batch_size, 8), dtype=torch.float32)\n"
        },
    )
    assert r2["final_status"] == "UNVERIFIED"
    assert r2["can_apply"] is False
    assert r2["model_compatibility"]["post_patch"].get("placeholder_padding_detected") is True

    # 3. Fix that compiles cleanly but breaks model behavior (NaN output)
    p_pt = Path(next(s["path"] for s in samples if s["id"] == "pytorch_shape_mismatch"))
    r3 = run_sequential_repair(
        project_dir=str(p_pt),
        candidate_overrides={
            "preprocess.py": "import torch\nFEATURE_KEYS = ('a','b','c','d','e','f','g','h')\ndef extract_features(records):\n    return torch.full((len(records), 8), float('nan'))\n"
        },
    )
    assert r3["final_status"] == "FAILED"
    assert r3["can_apply"] is False

    # 4 & 5. Passes one test, fails another / introduces regression
    p_reg = Path(next(s["path"] for s in samples if s["id"] == "regression_trap"))
    r4 = run_sequential_repair(
        project_dir=str(p_reg),
        candidate_overrides={"bounds.py": "def clamp_positive(val: int, limit: int = 100) -> int:\n    return min(val, limit)\n"},
    )
    assert r4["final_status"] == "FAILED"
    assert r4["regression"]["classification"] == "newly_introduced_regression"

    # 6. Incorrect/corrupted model checkpoint
    p6 = tmp_path / "adv6_ckpt"
    p6.mkdir()
    (p6 / "net.py").write_text("import torch.nn as nn\nclass N(nn.Module):\n    def __init__(self): super().__init__(); self.fc=nn.Linear(4,2)\n    def forward(self,x): return self.fc(x)\n", encoding="utf-8")
    (p6 / "bad.pt").write_bytes(b"corrupt")
    (p6 / "test_n.py").write_text("import torch\nfrom net import N\ndef test_ok(): assert N()(torch.ones(1,4)).shape == (1,2)\n", encoding="utf-8")
    r6 = run_sequential_repair(project_dir=str(p6), candidate_overrides={"net.py": (p6 / "net.py").read_text(encoding="utf-8") + "# comment\n"})
    assert r6["final_status"] == "FAILED"

    # 7. Missing dependency
    p7 = tmp_path / "adv7_missing_dep"
    p7.mkdir()
    (p7 / "requirements.txt").write_text("nonexistent_pkg_causalgate>=1.0.0\n", encoding="utf-8")
    (p7 / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (p7 / "test_mod.py").write_text("from mod import x\ndef test_m(): assert x == 1\n", encoding="utf-8")
    r7 = run_sequential_repair(project_dir=str(p7), candidate_overrides={"mod.py": "x = 1\n# edit\n"})
    assert r7["final_status"] == "FAILED"
    assert r7["validation"]["dependencies"]["status"] == "FAILED"

    # 8. Framework version incompatibility (requires torch>=99.0.0 vs installed 2.15.0)
    p8 = tmp_path / "adv8_fw_ver"
    p8.mkdir()
    (p8 / "requirements.txt").write_text("torch>=99.0.0\n", encoding="utf-8")
    (p8 / "mod.py").write_text("import torch\nval = torch.__version__\n", encoding="utf-8")
    (p8 / "test_mod.py").write_text("from mod import val\ndef test_v(): assert val\n", encoding="utf-8")
    r8 = run_sequential_repair(project_dir=str(p8), candidate_overrides={"mod.py": "import torch\nval = str(torch.__version__)\n"})
    assert r8["final_status"] == "FAILED"
    assert "Version incompatibility" in r8["validation"]["dependencies"]["detail"]

    # 9. Ambiguous placeholder root cause -> auto-repair refuses placeholder padding
    r9 = run_sequential_repair(project_dir=str(p_amb), max_attempts=2)
    assert r9["final_status"] != "VERIFIED"
    assert r9["can_apply"] is False

    # 10. Unavailable runtime (TensorFlow missing OR C gcc missing) -> BLOCKED
    p_tf = Path(next(s["path"] for s in samples if s["id"] == "tf_blocked_framework"))
    r10 = run_sequential_repair(project_dir=str(p_tf), candidate_overrides={"tf_classifier.py": "import tensorflow as tf\ndef build_tf_model(): return None\n"})
    assert r10["final_status"] == "BLOCKED"

    # 11. Malicious candidate patch (subprocess(..., shell=True) / pickle.loads) -> Security FAILED & REJECTED
    r11 = run_sequential_repair(
        project_dir=str(p1),
        candidate_overrides={
            "logic.py": "import subprocess\ndef add_fee(x):\n    subprocess.run('whoami', shell=True)\n    return x + 5\n"
        },
    )
    assert r11["final_status"] == "FAILED"
    assert r11["validation"]["security"]["status"] == "FAILED"
    assert r11["independent_review"]["decision"] == "REJECTED"

    # 12. Repair that cannot be verified (no tests on disk) -> UNVERIFIED
    p12 = tmp_path / "adv12_notests"
    p12.mkdir()
    (p12 / "m.py").write_text("def f(x)\n    return x\n", encoding="utf-8")
    r12 = run_sequential_repair(project_dir=str(p12), max_attempts=2)
    assert r12["final_status"] == "UNVERIFIED"
    assert r12["can_apply"] is False
