"""Vulnerable vs Fixed patch-flip evaluation service."""

from __future__ import annotations

import difflib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.app.services.inference import run_model_on_source


def extract_changed_lines(vulnerable_source: str, fixed_source: str) -> Dict[str, Any]:
    """Compute exact changed line numbers between vulnerable and fixed code."""
    v_lines = vulnerable_source.splitlines()
    f_lines = fixed_source.splitlines()
    sm = difflib.SequenceMatcher(None, v_lines, f_lines)

    removed_or_modified_vuln: List[int] = []
    added_or_modified_fixed: List[int] = []
    hunks: List[Dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag in {"replace", "delete"}:
            removed_or_modified_vuln.extend(range(i1 + 1, i2 + 1))
        if tag in {"replace", "insert"}:
            added_or_modified_fixed.extend(range(j1 + 1, j2 + 1))
        hunks.append(
            {
                "op": tag,
                "vuln_lines": [i1 + 1, i2],
                "fixed_lines": [j1 + 1, j2],
                "vuln_snippet": "\n".join(v_lines[i1:i2]),
                "fixed_snippet": "\n".join(f_lines[j1:j2]),
            }
        )

    return {
        "vulnerable_changed_lines": removed_or_modified_vuln,
        "fixed_changed_lines": added_or_modified_fixed,
        "hunks": hunks,
    }


def compare_patch_pair(
    vulnerable_source: str,
    fixed_source: str,
    *,
    language: str = "c",
    model_name: str = "causalgate",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Run the same model on vulnerable and fixed versions and compare probabilities/verdicts."""
    v_res = run_model_on_source(vulnerable_source, language=language, model_name=model_name, alpha=alpha)
    f_res = run_model_on_source(fixed_source, language=language, model_name=model_name, alpha=alpha)
    diff_info = extract_changed_lines(vulnerable_source, fixed_source)

    score_diff = v_res["probability"] - f_res["probability"]
    verdict_flipped = (
        v_res["verdict"] == "POTENTIALLY_VULNERABLE" and f_res["verdict"] == "SAFE"
    )
    direction_correct = v_res["probability"] > f_res["probability"]

    return {
        "model_name": model_name,
        "vulnerable_probability": v_res["probability"],
        "fixed_probability": f_res["probability"],
        "score_diff": round(score_diff, 6),
        "vulnerable_verdict": v_res["verdict"],
        "fixed_verdict": f_res["verdict"],
        "verdict_flipped": verdict_flipped,
        "direction_correct": direction_correct,
        "changed_lines": diff_info,
    }


def evaluate_patch_pairs_batch(
    pairs: List[Tuple[str, str, str]],  # (vuln_source, fixed_source, language)
    *,
    model_name: str = "causalgate",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Evaluate paired accuracy P_pair = mean(1[score(vuln) > score(fixed)]) and verdict flip rate."""
    if not pairs:
        return {
            "pair_count": 0,
            "pair_accuracy": 0.0,
            "verdict_flip_rate": 0.0,
            "mean_score_diff": 0.0,
        }
    correct: List[int] = []
    flips: List[int] = []
    diffs: List[float] = []
    for vuln_src, fix_src, lang in pairs:
        res = compare_patch_pair(vuln_src, fix_src, language=lang, model_name=model_name, alpha=alpha)
        correct.append(1 if res["direction_correct"] else 0)
        flips.append(1 if res["verdict_flipped"] else 0)
        diffs.append(res["score_diff"])

    return {
        "pair_count": len(pairs),
        "pair_accuracy": round(float(np.mean(correct)), 4),
        "verdict_flip_rate": round(float(np.mean(flips)), 4),
        "mean_score_diff": round(float(np.mean(diffs)), 4),
    }
