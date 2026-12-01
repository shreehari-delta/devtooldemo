"""Split-conformal risk calibration on a dedicated safe calibration split."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.security import atomic_write_json

SUPPORTED_ALPHAS = (0.01, 0.05, 0.10, 0.20)


def compute_conformal_quantile(safe_scores: List[float], alpha: float) -> float:
    """Compute finite-sample split-conformal quantile over safe calibration probabilities.

    Given n safe calibration scores s_1..s_n and target false-alarm rate alpha in (0, 1):
    rank k = ceil((n + 1) * (1 - alpha))
    threshold = sorted_scores[min(n - 1, max(0, k - 1))] (clamped to 1.0 when k > n).
    """
    if not (0.0 < alpha < 1.0):
        raise CausalGateError(
            ErrorCode.CALIBRATION_ERROR,
            f"alpha must be in (0, 1), got {alpha}",
            stage="calibration",
        )
    if not safe_scores:
        raise CausalGateError(
            ErrorCode.CALIBRATION_ERROR,
            "Cannot calibrate on empty safe calibration scores.",
            stage="calibration",
        )
    arr = np.sort(np.asarray(safe_scores, dtype=np.float64))
    n = len(arr)
    q_level = math.ceil((n + 1) * (1.0 - alpha))
    if q_level > n:
        return 1.0
    idx = max(0, q_level - 1)
    return float(min(1.0, max(0.0, arr[idx])))


def calibrate_model_scores(
    model_name: str,
    safe_cal_scores: List[float],
    seen_test_safe_scores: Optional[List[float]] = None,
    unseen_test_safe_scores: Optional[List[float]] = None,
    alphas: tuple[float, ...] = SUPPORTED_ALPHAS,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run split-conformal calibration for target alphas and persist results."""
    if not safe_cal_scores:
        raise CausalGateError(
            ErrorCode.CALIBRATION_ERROR,
            "No safe samples available in dedicated calibration split.",
            stage="calibration",
        )

    levels: Dict[str, Any] = {}
    for alpha in alphas:
        thresh = compute_conformal_quantile(safe_cal_scores, alpha)
        seen_far = (
            float(np.mean(np.asarray(seen_test_safe_scores) > thresh))
            if seen_test_safe_scores
            else None
        )
        unseen_far = (
            float(np.mean(np.asarray(unseen_test_safe_scores) > thresh))
            if unseen_test_safe_scores
            else None
        )
        levels[f"{alpha:.2f}"] = {
            "alpha": float(alpha),
            "threshold": round(thresh, 6),
            "calibration_count": len(safe_cal_scores),
            "observed_seen_false_alarm_rate": round(seen_far, 4) if seen_far is not None else None,
            "observed_unseen_false_alarm_rate": round(unseen_far, 4) if unseen_far is not None else None,
        }

    artifact = {
        "model_name": model_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "calibration_sample_count": len(safe_cal_scores),
        "seen_safe_test_count": len(seen_test_safe_scores) if seen_test_safe_scores else 0,
        "unseen_safe_test_count": len(unseen_test_safe_scores) if unseen_test_safe_scores else 0,
        "levels": levels,
        "exchangeability_assumption": (
            "Split-conformal coverage assumes test samples are exchangeable with the safe calibration "
            "distribution. Cross-project distribution shift (unseen projects) can invalidate the target "
            "false-alarm guarantee; this is NOT universal false-positive control."
        ),
    }
    cdir = out_dir or (settings.results_dir / "calibration")
    cdir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(cdir / f"conformal_{model_name}.json", artifact)
    return artifact


def load_calibration(model_name: str, cal_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    cdir = cal_dir or (settings.results_dir / "calibration")
    p = cdir / f"conformal_{model_name}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def lookup_threshold_for_alpha(
    model_name: str,
    alpha: float = 0.05,
    cal_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Return calibrated threshold for alpha, or honest uncalibrated fallback (0.50)."""
    cal = load_calibration(model_name, cal_dir=cal_dir)
    if cal is None:
        return {
            "calibrated": False,
            "model_name": model_name,
            "alpha": float(alpha),
            "threshold": 0.5,
            "calibration_sample_count": 0,
            "observed_seen_false_alarm_rate": None,
            "observed_unseen_false_alarm_rate": None,
            "warning": (
                f"No split-conformal calibration artifact found for '{model_name}'; "
                "using uncalibrated threshold 0.50."
            ),
            "exchangeability_warning": (
                "Uncalibrated default threshold. Run calibration on dedicated safe split first."
            ),
        }

    levels = cal.get("levels", {})
    key = f"{alpha:.2f}"
    if key in levels:
        entry = levels[key]
    else:
        # Interpolate/select nearest calibrated alpha
        nearest_key = min(levels.keys(), key=lambda k: abs(float(k) - alpha))
        entry = levels[nearest_key]

    return {
        "calibrated": True,
        "model_name": model_name,
        "alpha": float(entry["alpha"]),
        "threshold": float(entry["threshold"]),
        "calibration_sample_count": int(cal["calibration_sample_count"]),
        "observed_seen_false_alarm_rate": entry.get("observed_seen_false_alarm_rate"),
        "observed_unseen_false_alarm_rate": entry.get("observed_unseen_false_alarm_rate"),
        "warning": None,
        "exchangeability_warning": cal["exchangeability_assumption"],
    }
