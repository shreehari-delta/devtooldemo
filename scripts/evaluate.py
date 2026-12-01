"""Evaluate trained models across seen/unseen splits, patch-flip, robustness, calibration, and generate RESULTS.md."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.config import ROOT_DIR, settings
from backend.app.core.monitoring import get_system_resources
from backend.app.core.security import atomic_write_json
from backend.app.models.registry import ModelState, SUPPORTED_MODELS, registry
from backend.app.pipeline.splitting import load_split
from backend.app.services.calibration import calibrate_model_scores
from backend.app.services.explanation import evaluate_line_explanation, explain_prediction
from backend.app.services.inference import run_model_on_source
from backend.app.services.patchflip import evaluate_patch_pairs_batch
from backend.app.services.presets import load_presets
from backend.app.services.redteam import bootstrap_ci, compute_cfs, run_bounded_robustness_search


def _compute_classification_metrics(y_true: List[int], y_prob: List[float], threshold: float = 0.5) -> Dict[str, Any]:
    if not y_true:
        return {"sample_count": 0}
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    yhat = (yp >= threshold).astype(np.int64)

    n_unique = len(np.unique(yt))
    pr_auc = float(average_precision_score(yt, yp)) if n_unique == 2 else float(yt.mean())
    roc_auc = float(roc_auc_score(yt, yp)) if n_unique == 2 else 0.5
    cm = confusion_matrix(yt, yhat, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    fpr = fp / max(1, fp + tn)

    # Sampled PR curve points (up to 25 points) for chart rendering
    pr_curve = []
    if n_unique == 2:
        precs, recs, _ = precision_recall_curve(yt, yp)
        step = max(1, len(precs) // 25)
        for p, r in zip(precs[::step], recs[::step]):
            pr_curve.append({"recall": round(float(r), 4), "precision": round(float(p), 4)})

    return {
        "sample_count": int(len(yt)),
        "positive_count": int((yt == 1).sum()),
        "negative_count": int((yt == 0).sum()),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "precision": round(float(precision_score(yt, yhat, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yhat, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, yhat, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(yt, yhat)) if len(np.unique(yhat)) > 1 and n_unique > 1 else 0.0, 4),
        "false_positive_rate": round(float(fpr), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "pr_curve": pr_curve,
    }


def _collect_eval_pairs(records) -> List[Tuple[str, str, str]]:
    by_group = defaultdict(dict)
    for rec in records:
        if rec.pair_id and rec.pair_role in {"vulnerable", "fixed"}:
            by_group[rec.pair_id][rec.pair_role] = rec
        elif rec.project != "unknown" and not rec.commit_id.startswith("unknown_"):
            key = f"{rec.project}:{rec.commit_id}"
            role = "vulnerable" if rec.label == 1 else "fixed"
            if role not in by_group[key]:
                by_group[key][role] = rec
    pairs: List[Tuple[str, str, str]] = []
    for grp in by_group.values():
        if "vulnerable" in grp and "fixed" in grp:
            pairs.append((grp["vulnerable"].cleaned_code, grp["fixed"].cleaned_code, grp["vulnerable"].language))
    # Also include curated paired presets (labeled clearly) if dataset has fewer than 4 pairs
    if len(pairs) < 4:
        for p in load_presets():
            if p.get("fixed_source"):
                pairs.append((p["source"], p["fixed_source"], p["language"]))
    return pairs


def generate_results_markdown(eval_report: Dict[str, Any]) -> str:
    lines = [
        "# CausalGate Experimental Results",
        "",
        f"> Generated automatically on `{eval_report['generated_at']}` from measured JSON artifacts in `results/`.",
        "",
        "> **Disclaimer**: Research prototype. Triage aid, not a replacement for security review. Expect false positives.",
        "",
        "## Hardware & Environment",
        "",
        f"- **Device**: `{eval_report['hardware']['device']}` (`{eval_report['hardware']['cpu_info']}`)",
        f"- **Logical Cores**: `{eval_report['hardware']['cpu_cores_logical']}`",
        f"- **RAM**: `{eval_report['hardware']['total_ram_gb']} GB`",
        f"- **Seeds Evaluated**: `{eval_report['seeds_evaluated']}`",
        "",
        "## Model Comparison (Seen vs Unseen Projects)",
        "",
        "| Model | Status | Params | Seen PR-AUC | Seen F1 | Unseen PR-AUC | Unseen F1 | P_pair | R_robust | CFS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mname, mres in eval_report["models"].items():
        seen = mres.get("test_seen", {})
        unseen = mres.get("test_unseen", {})
        pf = mres.get("patch_flip", {})
        rob = mres.get("robustness", {})
        lines.append(
            f"| `{mname}` | {mres['training_status']} | {mres['parameter_count']:,} | "
            f"{seen.get('pr_auc', 'N/A')} | {seen.get('f1', 'N/A')} | "
            f"{unseen.get('pr_auc', 'N/A')} | {unseen.get('f1', 'N/A')} | "
            f"{pf.get('pair_accuracy', 'N/A')} | {rob.get('r_robust', 'N/A')} | {rob.get('cfs', 'N/A')} |"
        )
    lines.extend(["", "## Calibration & Benchmarks", ""])
    for mname, mres in eval_report["models"].items():
        cal = mres.get("calibration_summary", {})
        if cal:
            lvl = cal.get("levels", {}).get("0.05", {})
            lines.append(
                f"- **`{mname}` (alpha=0.05)**: threshold=`{lvl.get('threshold')}`, "
                f"cal_n=`{cal.get('calibration_sample_count')}`, "
                f"seen_FAR=`{lvl.get('observed_seen_false_alarm_rate')}`, "
                f"unseen_FAR=`{lvl.get('observed_unseen_false_alarm_rate')}`"
            )
    lines.extend(["", "## Limitations & Honest Reporting", ""])
    for note in eval_report.get("limitations", []):
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained models and generate RESULTS.md.")
    parser.add_argument("--max-test", type=int, default=300)
    parser.add_argument("--robustness-samples", type=int, default=12)
    args = parser.parse_args()

    registry.startup()
    seen_recs = load_split("test_seen")[: args.max_test]
    unseen_recs = load_split("test_unseen")[: args.max_test]
    cal_recs = [r for r in load_split("calibration") if r.label == 0][: args.max_test]

    if not seen_recs:
        print("Error: test_seen split not found. Run scripts/prepare_data.py first.", file=sys.stderr)
        return 1

    all_pairs = _collect_eval_pairs(seen_recs + unseen_recs)[:30]
    models_out: Dict[str, Any] = {}

    for mname in SUPPORTED_MODELS:
        reg = registry.models[mname]
        if reg.state not in (ModelState.READY, ModelState.DEMO):
            print(f"Skipping {mname} (state={reg.state.value})")
            continue

        print(f"Evaluating {mname}...")
        # Calibration first
        cal_scores = [
            run_model_on_source(r.cleaned_code, language=r.language, model_name=mname)["probability"]
            for r in cal_recs
        ]
        seen_safe_scores = [
            run_model_on_source(r.cleaned_code, language=r.language, model_name=mname)["probability"]
            for r in seen_recs
            if r.label == 0
        ]
        unseen_safe_scores = [
            run_model_on_source(r.cleaned_code, language=r.language, model_name=mname)["probability"]
            for r in unseen_recs
            if r.label == 0
        ]
        cal_artifact = (
            calibrate_model_scores(
                mname,
                cal_scores,
                seen_test_safe_scores=seen_safe_scores,
                unseen_test_safe_scores=unseen_safe_scores,
            )
            if cal_scores
            else None
        )

        # Seen & unseen classification
        seen_probs = [
            run_model_on_source(r.cleaned_code, language=r.language, model_name=mname)["probability"]
            for r in seen_recs
        ]
        seen_metrics = _compute_classification_metrics([r.label for r in seen_recs], seen_probs)

        unseen_probs = [
            run_model_on_source(r.cleaned_code, language=r.language, model_name=mname)["probability"]
            for r in unseen_recs
        ]
        unseen_metrics = _compute_classification_metrics([r.label for r in unseen_recs], unseen_probs)

        # Patch-flip
        pf_metrics = evaluate_patch_pairs_batch(all_pairs, model_name=mname)

        # Bounded robustness search
        rob_recs = (seen_recs + unseen_recs)[: args.robustness_samples]
        flips: List[float] = []
        for r in rob_recs:
            rt = run_bounded_robustness_search(
                r.cleaned_code, language=r.language, model_name=mname, max_depth=4, max_attempts=16
            )
            flips.append(1.0 if rt["verdict_changed"] else 0.0)
        asr = float(np.mean(flips)) if flips else 0.0
        r_robust = 1.0 - asr
        cfs = compute_cfs(pf_metrics["pair_accuracy"], r_robust)
        rob_metrics = {
            "sample_count": len(flips),
            "asr_at_k": round(asr, 4),
            "r_robust": round(r_robust, 4),
            "cfs": round(cfs, 4),
            "r_robust_ci": bootstrap_ci([1.0 - f for f in flips]),
        }

        # Explanation evaluation on presets with known flaw_lines
        exp_hits: List[float] = []
        exp_ious: List[float] = []
        exp_rand_hits: List[float] = []
        for p in load_presets():
            if p.get("flaw_lines"):
                inf = run_model_on_source(p["source"], language=p["language"], model_name=mname)
                exp = explain_prediction(inf["code_graph"], inf["data"], p["source"], model_name=mname)
                ls = {int(k): float(v) for k, v in exp["line_scores"].items()}
                ev = evaluate_line_explanation(ls, p["flaw_lines"], inf["code_graph"].total_lines, k=5)
                if ev.get("evaluated"):
                    exp_hits.append(ev["hit_at_k"])
                    exp_ious.append(ev["iou"])
                    exp_rand_hits.append(ev["random_baseline_hit_at_k"])

        exp_summary = {
            "sample_count": len(exp_hits),
            "hit_at_5": round(float(np.mean(exp_hits)), 4) if exp_hits else None,
            "iou": round(float(np.mean(exp_ious)), 4) if exp_ious else None,
            "random_hit_at_5": round(float(np.mean(exp_rand_hits)), 4) if exp_rand_hits else None,
        }

        models_out[mname] = {
            "training_status": reg.training_status,
            "parameter_count": reg.parameter_count,
            "checkpoint_size_bytes": reg.checkpoint_size_bytes,
            "test_seen": seen_metrics,
            "test_unseen": unseen_metrics,
            "patch_flip": pf_metrics,
            "robustness": rob_metrics,
            "explanation_eval": exp_summary,
            "calibration_summary": cal_artifact,
        }

    eval_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seeds_evaluated": 1,
        "hardware": get_system_resources(),
        "models": models_out,
        "limitations": [
            "Evaluation reflects actual CPU run; multi-seed variance requires running 3+ seeds.",
            "CFG and DFG are intraprocedural Tree-sitter approximations, not full compiler IR.",
            "Project distribution shift on unseen repositories can violate split-conformal exchangeability.",
        ],
    }

    atomic_write_json(settings.results_dir / "evaluation" / "model_comparison.json", eval_report)
    # Write robustness & explanation summaries to their dedicated folders as well
    atomic_write_json(
        settings.results_dir / "robustness" / "robustness_summary.json",
        {m: d["robustness"] for m, d in models_out.items()},
    )
    atomic_write_json(
        settings.results_dir / "explanations" / "explanation_eval.json",
        {m: d["explanation_eval"] for m, d in models_out.items()},
    )

    md = generate_results_markdown(eval_report)
    (ROOT_DIR / "RESULTS.md").write_text(md, encoding="utf-8")
    print(f"Saved evaluation results and updated {ROOT_DIR / 'RESULTS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
