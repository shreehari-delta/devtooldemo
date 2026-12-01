"""Stage 1 tests for Project Context Graph, Model Profiler, Root Cause Analyzer, and Acceptance Gate."""

from __future__ import annotations

from pathlib import Path

from backend.app.adaptive_engineer.acceptance_gate import evaluate_acceptance_gate
from backend.app.adaptive_engineer.root_cause import analyze_project_root_causes
from backend.app.adaptive_engineer.samples import materialize_sample_projects


def test_stage1_context_root_causes_and_model_profiles(tmp_path: Path):
    samples = materialize_sample_projects(tmp_path / "samples")
    by_id = {s["id"]: Path(s["path"]) for s in samples}

    # 1. Syntax + logic detection
    r1 = analyze_project_root_causes(by_id["py_syntax_and_logic"])
    cats1 = {c["category"] for c in r1["root_causes"]}
    assert "SYNTAX_ERROR" in cats1
    assert any(c["affected_file"] == "calculator.py" and c["line"] == 1 for c in r1["root_causes"])

    # 2. Import typo + API arity detection
    r2 = analyze_project_root_causes(by_id["py_import_and_api"])
    cats2 = {c["category"] for c in r2["root_causes"]}
    assert "IMPORT_ERROR" in cats2
    assert "API_INCOMPATIBILITY" in cats2

    # 3. PyTorch model profiling + forward NaN/shape verification + shape mismatch cause
    r3 = analyze_project_root_causes(by_id["pytorch_shape_mismatch"])
    assert r3["model_profile"]["is_ml_project"] is True
    pt_fw = next(f for f in r3["model_profile"]["frameworks"] if f["framework"] == "pytorch")
    assert pt_fw["runtime_probe"]["passed"] is True
    assert any(c["category"] == "TENSOR_SHAPE_MISMATCH" for c in r3["root_causes"])

    # 4. TensorFlow blocked when missing
    r4 = analyze_project_root_causes(by_id["tf_blocked_framework"])
    assert r4["model_profile"]["overall_status"] == "BLOCKED"
    assert any(c["category"] == "BLOCKED_ML_FRAMEWORK" for c in r4["root_causes"])

    # 5. C memory + pointer analyzer + gcc blocker detection
    r5 = analyze_project_root_causes(by_id["c_security_memory"])
    assert any(c["category"] == "MEMORY_OR_SECURITY" for c in r5["root_causes"])


def test_acceptance_gate_never_returns_verified_without_all_checks():
    blocked = evaluate_acceptance_gate(
        root_causes=[{"error_id": "ERR-001"}],
        source_hash_matched=True,
        parse_result={"passed": True},
        build_result={"status": "BLOCKED", "detail": "gcc unavailable"},
        targeted_tests={"status": "PASS"},
        regression_report={"passed": True, "status": "PASS"},
        model_validation={"status": "NOT_APPLICABLE"},
        security_check={"status": "PASS"},
        independent_review={"decision": "APPROVED"},
        has_patch=True,
    )
    assert blocked["final_status"] == "BLOCKED"
    assert blocked["can_apply_to_original"] is False

    rejected = evaluate_acceptance_gate(
        root_causes=[{"error_id": "ERR-001"}],
        source_hash_matched=True,
        parse_result={"passed": True},
        build_result={"status": "PASS"},
        targeted_tests={"status": "PASS"},
        regression_report={"passed": True, "status": "PASS"},
        model_validation={"status": "PASS"},
        security_check={"status": "PASS"},
        independent_review={"decision": "REJECTED", "summary": "Cheated test"},
        has_patch=True,
    )
    assert rejected["final_status"] == "FAILED"
    assert rejected["can_apply_to_original"] is False
