"""Unit tests for benign transformations, patch-flip, CFS, conformal calibration, and explainability."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from backend.app.core.exceptions import CausalGateError
from backend.app.pipeline.feature_encoder import CodeTokenizer, GraphFeatureEncoder
from backend.app.pipeline.graph_builder import GraphBuilder
from backend.app.services.calibration import calibrate_model_scores, compute_conformal_quantile
from backend.app.services.explanation import evaluate_line_explanation
from backend.app.services.patchflip import extract_changed_lines
from backend.app.services.redteam import bootstrap_ci, compute_cfs
from backend.app.services.robustness import apply_benign_transformation, validate_c_cpp_syntax


VULN_CODE = """
void copy_name(char *input_str) {
    char name_buf[16];
    int flag = 1;
    int count = 0;
    if (flag == 1) {
        strcpy(name_buf, input_str);
    }
}
"""

FIXED_CODE = """
void copy_name(char *input_str) {
    char name_buf[16];
    int flag = 1;
    int count = 0;
    if (flag == 1) {
        snprintf(name_buf, sizeof(name_buf), "%s", input_str);
    }
}
"""


def test_benign_transformations_preserve_original_and_validate() -> None:
    original_snapshot = str(VULN_CODE)
    for tname in (
        "rename_local_vars",
        "whitespace_reformat",
        "insert_benign_comment",
        "brace_style",
        "unused_local_var",
        "unreachable_dead_branch",
        "reorder_independent_decls",
        "equivalent_condition_rewrite",
    ):
        res = apply_benign_transformation(VULN_CODE, tname, language="c")
        assert VULN_CODE == original_snapshot
        assert res.applied is True
        assert res.validation_status in {"VALIDATED_AST", "VALIDATED_COMPILER"}
        assert res.transformed_source != VULN_CODE


def test_syntax_validation_rejects_malformed_code() -> None:
    status, _ = validate_c_cpp_syntax("void f( { int x = ;", "c")
    assert status == "REJECTED"


def test_patch_diff_extracts_changed_lines() -> None:
    diff = extract_changed_lines(VULN_CODE, FIXED_CODE)
    assert 7 in diff["vulnerable_changed_lines"]
    assert 7 in diff["fixed_changed_lines"]


def test_cfs_prevents_degenerate_safe_model_gaming() -> None:
    assert compute_cfs(0.0, 1.0) == 0.0
    assert compute_cfs(1.0, 0.0) == 0.0
    assert abs(compute_cfs(0.8, 0.8) - 0.8) < 1e-5
    ci = bootstrap_ci([0.7, 0.8, 0.9, 0.75, 0.85])
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]


def test_conformal_quantile_math_and_calibration(tmp_path: Path) -> None:
    scores = [0.05, 0.10, 0.12, 0.18, 0.22, 0.30, 0.35, 0.40, 0.45, 0.60]
    # n=10, alpha=0.10 -> ceil(11 * 0.9) = ceil(9.9) = 10 -> sorted[9] = 0.60
    q10 = compute_conformal_quantile(scores, 0.10)
    assert abs(q10 - 0.60) < 1e-6

    # n=10, alpha=0.01 -> ceil(11 * 0.99) = 11 > n -> 1.0
    q01 = compute_conformal_quantile(scores, 0.01)
    assert q01 == 1.0

    with pytest.raises(CausalGateError):
        compute_conformal_quantile([], 0.05)

    cal = calibrate_model_scores(
        "causalgate",
        scores,
        seen_test_safe_scores=[0.1, 0.7],
        unseen_test_safe_scores=[0.2, 0.8, 0.9],
        out_dir=tmp_path,
    )
    assert cal["calibration_sample_count"] == 10
    assert (tmp_path / "conformal_causalgate.json").exists()


def test_explanation_line_eval_metrics() -> None:
    line_scores = {2: 0.1, 3: 0.2, 7: 0.95, 8: 0.4}
    ev = evaluate_line_explanation(line_scores, ground_truth_lines=[7], total_lines=10, k=3)
    assert ev["evaluated"] is True
    assert ev["hit_at_k"] == 1.0
    assert ev["iou"] > 0.0
