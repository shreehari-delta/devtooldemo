"""Run CausalGate ablation experiments (no causal attention, no KB, no auxiliary losses)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.config import settings
from backend.app.core.security import atomic_write_json
from backend.app.models.losses import LossWeights
from backend.app.models.training import TrainingConfig, train_model
from backend.app.pipeline.feature_encoder import CodeTokenizer, GraphFeatureEncoder
from backend.app.pipeline.graph_builder import GraphBuilder
from backend.app.pipeline.splitting import load_split
from scripts.evaluate import _compute_classification_metrics
from scripts.train import _build_consistency_pairs, _build_vuln_fixed_pairs, _encode_records


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CausalGate ablations.")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max-train", type=int, default=200)
    parser.add_argument("--max-val", type=int, default=80)
    args = parser.parse_args()

    raw_train = load_split("train")
    raw_val = load_split("val")
    if not raw_train or not raw_val:
        print("Splits missing; run prepare_data.py first.", file=sys.stderr)
        return 1

    pos_t = [r for r in raw_train if r.label == 1][: args.max_train // 2]
    neg_t = [r for r in raw_train if r.label == 0][: args.max_train - len(pos_t)]
    train_recs = pos_t + neg_t

    pos_v = [r for r in raw_val if r.label == 1][: args.max_val // 2]
    neg_v = [r for r in raw_val if r.label == 0][: args.max_val - len(pos_v)]
    val_recs = pos_v + neg_v

    tok = CodeTokenizer.load_or_create(allow_hf_download=False)
    gb = GraphBuilder()
    enc = GraphFeatureEncoder(tok)
    train_data = _encode_records(train_recs, gb, enc)
    val_data = _encode_records(val_recs, gb, enc)
    cons_pairs = _build_consistency_pairs(train_recs, gb, enc, limit=40)
    vf_pairs = _build_vuln_fixed_pairs(raw_train, gb, enc, limit=40)

    variants = [
        ("full_causalgate", TrainingConfig(model_name="causalgate", epochs=args.epochs, training_status="Ablation run"), LossWeights()),
        ("no_causal_attention", TrainingConfig(model_name="causalgate", epochs=args.epochs, disable_causal_attention=True, training_status="Ablation run"), LossWeights()),
        ("no_kb_features", TrainingConfig(model_name="causalgate", epochs=args.epochs, use_kb_features=False, training_status="Ablation run"), LossWeights()),
        ("no_consistency_loss", TrainingConfig(model_name="causalgate", epochs=args.epochs, training_status="Ablation run"), LossWeights(lambda_consistency=0.0)),
        ("no_pair_loss", TrainingConfig(model_name="causalgate", epochs=args.epochs, training_status="Ablation run"), LossWeights(lambda_pair=0.0)),
        ("no_intervention_loss", TrainingConfig(model_name="causalgate", epochs=args.epochs, training_status="Ablation run"), LossWeights(lambda_intervention=0.0)),
    ]

    results = {}
    tmp_dir = settings.results_dir / "evaluation" / "_ablation_ckpts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for name, cfg, lw in variants:
        print(f"Running ablation: {name}...", flush=True)
        summary = train_model(
            train_data,
            val_data,
            vocab_size=tok.vocab_size,
            pad_id=tok.pad_id,
            config=cfg,
            loss_weights=lw,
            consistency_pairs=cons_pairs,
            vuln_fixed_pairs=vf_pairs,
            checkpoint_path=tmp_dir / f"{name}.pt",
            history_path=tmp_dir / f"{name}_history.json",
            register_manifest=False,
        )
        results[name] = {
            "best_val_pr_auc": summary["best_val_pr_auc"],
            "best_epoch": summary["best_epoch"],
            "parameter_count": summary["parameter_count"],
        }

    out_path = settings.results_dir / "evaluation" / "ablations.json"
    atomic_write_json(out_path, {"ablations": results})
    print(f"Saved ablation results -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
