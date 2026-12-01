"""Train BoW-MLP, GCN, VulGNN_Edge, and CausalGate on prepared dataset splits."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torch_geometric.data import Data

from backend.app.config import settings
from backend.app.models.losses import LossWeights
from backend.app.models.registry import SUPPORTED_MODELS
from backend.app.models.training import TrainingConfig, train_model
from backend.app.pipeline.feature_encoder import CodeTokenizer, GraphFeatureEncoder
from backend.app.pipeline.graph_builder import GraphBuilder
from backend.app.pipeline.splitting import load_split
from backend.app.services.robustness import apply_benign_transformation


def _encode_records(records, builder: GraphBuilder, encoder: GraphFeatureEncoder) -> List[Data]:
    out: List[Data] = []
    for rec in records:
        try:
            g = builder.build_from_source(rec.cleaned_code, rec.language, strip_comments_for_model=False)
            d = encoder.encode(g, label=rec.label)
            out.append(d)
        except Exception:
            continue
    return out


def _build_consistency_pairs(
    records,
    builder: GraphBuilder,
    encoder: GraphFeatureEncoder,
    limit: int = 200,
) -> List[Tuple[Data, Data]]:
    pairs: List[Tuple[Data, Data]] = []
    for rec in records[:limit]:
        try:
            tr = apply_benign_transformation(rec.cleaned_code, "rename_local_vars", language=rec.language)
            if not tr.applied:
                continue
            g1 = builder.build_from_source(rec.cleaned_code, rec.language, strip_comments_for_model=False)
            g2 = builder.build_from_source(tr.transformed_source, rec.language, strip_comments_for_model=False)
            if g1.num_nodes == g2.num_nodes:
                pairs.append((encoder.encode(g1), encoder.encode(g2)))
        except Exception:
            continue
    return pairs


def _build_vuln_fixed_pairs(
    records,
    builder: GraphBuilder,
    encoder: GraphFeatureEncoder,
    limit: int = 200,
) -> List[Tuple[Data, Data]]:
    by_group = defaultdict(dict)
    for rec in records:
        if rec.pair_id and rec.pair_role in {"vulnerable", "fixed"}:
            by_group[rec.pair_id][rec.pair_role] = rec
        elif rec.project != "unknown" and not rec.commit_id.startswith("unknown_"):
            key = f"{rec.project}:{rec.commit_id}"
            role = "vulnerable" if rec.label == 1 else "fixed"
            if role not in by_group[key]:
                by_group[key][role] = rec

    pairs: List[Tuple[Data, Data]] = []
    for grp in by_group.values():
        if "vulnerable" in grp and "fixed" in grp:
            try:
                gv = builder.build_from_source(grp["vulnerable"].cleaned_code, grp["vulnerable"].language, strip_comments_for_model=False)
                gf = builder.build_from_source(grp["fixed"].cleaned_code, grp["fixed"].language, strip_comments_for_model=False)
                pairs.append((encoder.encode(gv), encoder.encode(gf)))
            except Exception:
                continue
        if len(pairs) >= limit:
            break
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description="Train CausalGate and baseline models.")
    parser.add_argument("--models", nargs="+", default=list(SUPPORTED_MODELS))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demo", action="store_true", help="Label checkpoint as DEMO (5-minute CPU run)")
    parser.add_argument(
        "--dual-branch",
        action="store_true",
        help="Apply dual-branch causal disentanglement loss to vulgnn_edge in addition to causalgate",
    )
    parser.add_argument(
        "--onnx-export",
        action="store_true",
        help="Export trained GNN models (causalgate / vulgnn_edge) to ONNX after training",
    )
    args = parser.parse_args()

    train_recs = load_split("train")
    val_recs = load_split("val")
    if not train_recs or not val_recs:
        print("Error: Splits not found. Run scripts/prepare_data.py first.", file=sys.stderr)
        return 1

    if args.max_train:
        # Balanced subsample up to max_train
        pos = [r for r in train_recs if r.label == 1]
        neg = [r for r in train_recs if r.label == 0]
        half = args.max_train // 2
        train_recs = pos[:half] + neg[: (args.max_train - min(len(pos), half))]
        if len(train_recs) < args.max_train:
            extra = [r for r in (pos[half:] + neg[half:])][: args.max_train - len(train_recs)]
            train_recs.extend(extra)

    if args.max_val:
        pos_v = [r for r in val_recs if r.label == 1]
        neg_v = [r for r in val_recs if r.label == 0]
        half_v = args.max_val // 2
        val_recs = pos_v[:half_v] + neg_v[: (args.max_val - min(len(pos_v), half_v))]

    tok = CodeTokenizer.load_or_create(allow_hf_download=False)
    gb = GraphBuilder()
    enc = GraphFeatureEncoder(tok)

    print(f"Encoding {len(train_recs)} train and {len(val_recs)} val graphs...")
    train_data = _encode_records(train_recs, gb, enc)
    val_data = _encode_records(val_recs, gb, enc)
    cons_pairs = _build_consistency_pairs(train_recs, gb, enc, limit=min(120, len(train_recs)))
    vf_pairs = _build_vuln_fixed_pairs(train_recs, gb, enc, limit=min(120, len(train_recs)))
    print(f"Auxiliary pairs: consistency={len(cons_pairs)}, vuln_fixed={len(vf_pairs)}")

    status_label = "DEMO (5-minute CPU run)" if args.demo else "Fully trained"

    for mname in args.models:
        if mname not in SUPPORTED_MODELS:
            print(f"Skipping unknown model {mname}")
            continue
        print(f"Training {mname} ({status_label})...")
        use_dual = mname == "causalgate" or (args.dual_branch and mname == "vulgnn_edge")
        cfg = TrainingConfig(
            model_name=mname,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            num_layers=6 if mname == "vulgnn_edge" else 5,
            training_status=status_label,
            dataset_version=f"diversevul_split_n={len(train_data)}",
        )
        lw = LossWeights() if use_dual else LossWeights(
            lambda_consistency=0.0, lambda_pair=0.0, lambda_intervention=0.0, lambda_regularization=0.0
        )
        summary = train_model(
            train_data,
            val_data,
            vocab_size=tok.vocab_size,
            pad_id=tok.pad_id,
            config=cfg,
            loss_weights=lw,
            consistency_pairs=cons_pairs if use_dual else None,
            vuln_fixed_pairs=vf_pairs if use_dual else None,
        )
        print(
            f"  -> {mname}: params={summary['parameter_count']:,}, "
            f"best_epoch={summary['best_epoch']}, best_val_pr_auc={summary['best_val_pr_auc']:.4f}"
        )
        if args.onnx_export and mname in {"causalgate", "vulgnn_edge"}:
            from backend.app.models.onnx_runner import export_model_to_onnx

            exp = export_model_to_onnx(mname)
            print(
                f"  -> ONNX exported: {exp['onnx_path']} ({exp['onnx_size_mb']} MB, diff={exp['max_abs_diff']:.2e})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
