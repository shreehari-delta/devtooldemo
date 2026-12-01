"""Defensive Bounded Robustness Search, Benign-Transformation Verdict-Flip Rate, and CFS."""

from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Optional

import numpy as np

from backend.app.config import settings
from backend.app.services.inference import run_model_on_source
from backend.app.services.robustness import TRANSFORM_TYPES, apply_benign_transformation


def compute_cfs(p_pair: float, r_robust: float, eps: float = 1e-8) -> float:
    """Compute Causal Fidelity Score: 2 * P_pair * R_robust / (P_pair + R_robust + eps).

    A degenerate model predicting everything as safe gets P_pair = 0 -> CFS = 0.
    """
    if p_pair <= 0.0 or r_robust <= 0.0:
        return 0.0
    return float((2.0 * p_pair * r_robust) / (p_pair + r_robust + eps))


def bootstrap_ci(values: List[float], n_boot: int = 500, seed: int = 42) -> Dict[str, float]:
    """Compute 95% bootstrap confidence interval for a metric sample."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 1:
        v = float(arr[0])
        return {"mean": v, "ci_low": v, "ci_high": v}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(arr)
    for i in range(n_boot):
        sample = arr[rng.integers(0, n, size=n)]
        means[i] = np.mean(sample)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci_low": round(float(np.percentile(means, 2.5)), 4),
        "ci_high": round(float(np.percentile(means, 97.5)), 4),
    }


def run_bounded_robustness_search(
    source: str,
    *,
    language: str = "c",
    model_name: str = "causalgate",
    alpha: float = 0.05,
    max_depth: Optional[int] = None,
    max_attempts: Optional[int] = None,
    timeout_sec: Optional[float] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Defensive bounded greedy search + random baseline over validated benign transformations.

    Searches for a minimal edit sequence (depth <= K=10) that flips the model's verdict.
    Never performs exploit generation; only semantics-preserving benign transforms.
    """
    k_limit = min(10, int(max_depth or settings.search_max_depth))
    attempt_limit = min(80, int(max_attempts or settings.search_max_attempts))
    time_limit = float(timeout_sec or settings.search_timeout_sec)

    start_t = time.perf_counter()
    orig_res = run_model_on_source(source, language=language, model_name=model_name, alpha=alpha)
    orig_prob = orig_res["probability"]
    orig_verdict = orig_res["verdict"]
    is_orig_vuln = orig_verdict == "POTENTIALLY_VULNERABLE"

    # Greedy search state
    cur_source = source
    cur_prob = orig_prob
    attempts = 0
    accepted = 0
    rejected = 0
    edit_sequence: List[Dict[str, Any]] = []
    verdict_flipped = False
    modified_prob = orig_prob
    modified_verdict = orig_verdict
    min_edits_found: Optional[int] = None
    curve: List[Dict[str, Any]] = [{"step": 0, "probability": orig_prob, "flipped": False}]

    for depth in range(1, k_limit + 1):
        if attempts >= attempt_limit or (time.perf_counter() - start_t) >= time_limit:
            break

        best_step: Optional[Dict[str, Any]] = None
        for tname in TRANSFORM_TYPES:
            if attempts >= attempt_limit or (time.perf_counter() - start_t) >= time_limit:
                break
            attempts += 1
            tr = apply_benign_transformation(cur_source, tname, language=language, variant=depth)
            if not tr.applied:
                rejected += 1
                continue
            accepted += 1
            cand_res = run_model_on_source(
                tr.transformed_source, language=language, model_name=model_name, alpha=alpha
            )
            cand_prob = cand_res["probability"]
            cand_verdict = cand_res["verdict"]
            # Greedy score movement toward flipping original verdict
            progress = (orig_prob - cand_prob) if is_orig_vuln else (cand_prob - orig_prob)
            if best_step is None or progress > best_step["progress"]:
                best_step = {
                    "transform_name": tname,
                    "source": tr.transformed_source,
                    "prob": cand_prob,
                    "verdict": cand_verdict,
                    "validation_status": tr.validation_status,
                    "progress": progress,
                }
            if cand_verdict != orig_verdict:
                verdict_flipped = True
                min_edits_found = depth
                modified_prob = cand_prob
                modified_verdict = cand_verdict
                edit_sequence.append(
                    {
                        "step": depth,
                        "transform_name": tname,
                        "validation_status": tr.validation_status,
                        "probability": cand_prob,
                        "verdict": cand_verdict,
                    }
                )
                curve.append({"step": depth, "probability": cand_prob, "flipped": True})
                cur_source = tr.transformed_source
                break

        if verdict_flipped:
            break

        if best_step is not None and best_step["progress"] > 0:
            cur_source = best_step["source"]
            cur_prob = best_step["prob"]
            modified_prob = cur_prob
            modified_verdict = best_step["verdict"]
            edit_sequence.append(
                {
                    "step": depth,
                    "transform_name": best_step["transform_name"],
                    "validation_status": best_step["validation_status"],
                    "probability": cur_prob,
                    "verdict": best_step["verdict"],
                }
            )
            curve.append({"step": depth, "probability": cur_prob, "flipped": False})
        else:
            curve.append({"step": depth, "probability": cur_prob, "flipped": False})

    # Random-search baseline with same depth cap (single trajectory)
    rng = random.Random(seed)
    rand_source = source
    rand_flipped = False
    rand_min_edits: Optional[int] = None
    rand_attempts = 0
    for r_step in range(1, min(k_limit, 5) + 1):
        if (time.perf_counter() - start_t) >= time_limit:
            break
        rand_attempts += 1
        tname = rng.choice(TRANSFORM_TYPES)
        tr = apply_benign_transformation(rand_source, tname, language=language, variant=r_step + 10)
        if tr.applied:
            rand_source = tr.transformed_source
            r_res = run_model_on_source(rand_source, language=language, model_name=model_name, alpha=alpha)
            if r_res["verdict"] != orig_verdict:
                rand_flipped = True
                rand_min_edits = r_step
                break

    # Build ASR@k curve (for this sample: 0 before flip, 1 at/after min_edits_found)
    asr_curve = []
    for k in range(1, k_limit + 1):
        flipped_by_k = 1.0 if (min_edits_found is not None and min_edits_found <= k) else 0.0
        asr_curve.append({"k": k, "benign_verdict_flip_rate": flipped_by_k})

    return {
        "model_name": model_name,
        "metric_name": "Benign-Transformation Verdict-Flip Rate",
        "search_budget": {"max_depth": k_limit, "max_attempts": attempt_limit, "timeout_sec": time_limit},
        "elapsed_ms": round((time.perf_counter() - start_t) * 1000.0, 2),
        "attempts": attempts,
        "accepted_transformations": accepted,
        "rejected_transformations": rejected,
        "minimum_edit_count": min_edits_found,
        "verdict_changed": verdict_flipped,
        "original_score": orig_prob,
        "modified_score": modified_prob,
        "original_verdict": orig_verdict,
        "modified_verdict": modified_verdict,
        "edit_sequence": edit_sequence,
        "trajectory": curve,
        "asr_curve": asr_curve,
        "random_baseline": {
            "attempts": rand_attempts,
            "verdict_changed": rand_flipped,
            "minimum_edit_count": rand_min_edits,
        },
        "modified_source": cur_source,
    }
