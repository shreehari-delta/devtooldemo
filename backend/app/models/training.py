"""CPU-safe (and optional CUDA AMP) training loop with collapse/NaN monitors and checkpointing."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from backend.app.config import settings
from backend.app.core.integrity import record_artifact_in_manifest
from backend.app.core.logging import get_logger
from backend.app.core.security import atomic_write_bytes, atomic_write_json
from backend.app.models.common import count_parameters
from backend.app.models.losses import CausalGateLossBundle, LossWeights, compute_class_pos_weight
from backend.app.models.registry import build_model_instance
from backend.app.pipeline.cleaning import clean_source

logger = get_logger("causalgate.training")


@dataclass
class TrainingConfig:
    model_name: str = "causalgate"
    epochs: int = 12
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 4
    seed: int = 42
    embed_dim: int = 16
    hidden_dim: int = 128
    edge_dim: int = 32
    num_layers: int = 5
    dropout: float = 0.08
    disable_causal_attention: bool = False
    use_kb_features: bool = True
    training_status: str = "Fully trained"
    dataset_version: str = "1.0.0"
    use_amp: bool = False


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: CausalGateLossBundle,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    all_probs: List[float] = []
    all_targets: List[int] = []
    losses: List[float] = []

    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            targets = batch.y.view(-1)
            l_sup = loss_fn.supervised_loss(out["logits"], targets)
            losses.append(float(l_sup.item()))
            all_probs.extend(out["probs"].detach().cpu().tolist())
            all_targets.extend([int(y) for y in targets.detach().cpu().tolist()])

    if not all_targets:
        return {"loss": 0.0, "pr_auc": 0.0, "roc_auc": 0.5, "f1": 0.0, "prob_std": 0.0}

    y_true = np.array(all_targets, dtype=np.int64)
    y_prob = np.array(all_probs, dtype=np.float64)
    y_pred = (y_prob >= 0.5).astype(np.int64)

    n_unique = len(np.unique(y_true))
    pr_auc = float(average_precision_score(y_true, y_prob)) if n_unique == 2 else float(y_true.mean())
    roc_auc = float(roc_auc_score(y_true, y_prob)) if n_unique == 2 else 0.5
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "prob_std": float(np.std(y_prob)),
        "pos_pred_rate": float(np.mean(y_pred)),
    }


def save_checkpoint_atomic(
    path: Path,
    model: nn.Module,
    model_config: Dict[str, Any],
    training_config: TrainingConfig,
    epoch: int,
    best_val_pr_auc: float,
    history: List[Dict[str, Any]],
    *,
    register_manifest: bool = True,
    artifact_id: Optional[str] = None,
) -> Path:
    """Atomically write checkpoint using pure tensor state_dict + JSON-safe metadata."""
    import io

    buf = io.BytesIO()
    # Save pure tensor dicts so weights_only=True loads cleanly without unsafe pickle
    payload = {
        "model_name": training_config.model_name,
        "model_config": model_config,
        "training_status": training_config.training_status,
        "dataset_version": training_config.dataset_version,
        "epoch": int(epoch),
        "best_val_pr_auc": float(best_val_pr_auc),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, buf)
    atomic_write_bytes(path, buf.getvalue())

    if register_manifest:
        aid = artifact_id or f"model_{training_config.model_name}"
        record_artifact_in_manifest(
            aid,
            path,
            kind="checkpoint",
            model_name=training_config.model_name,
            training_status=training_config.training_status,
            metadata={
                "parameter_count": count_parameters(model)["total_parameters"],
                "best_val_pr_auc": round(float(best_val_pr_auc), 4),
                "dataset_version": training_config.dataset_version,
            },
        )
    return path


def train_model(
    train_data: List[Data],
    val_data: List[Data],
    *,
    vocab_size: int,
    pad_id: int = 0,
    config: Optional[TrainingConfig] = None,
    loss_weights: Optional[LossWeights] = None,
    consistency_pairs: Optional[List[Tuple[Data, Data]]] = None,
    vuln_fixed_pairs: Optional[List[Tuple[Data, Data]]] = None,
    checkpoint_path: Optional[Path] = None,
    history_path: Optional[Path] = None,
    register_manifest: bool = True,
    artifact_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Train a CausalGate or baseline model with early stopping on validation PR-AUC."""
    cfg = config or TrainingConfig()
    lw = loss_weights or LossWeights()
    set_deterministic_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.use_amp and device.type == "cuda")

    model_config = {
        "vocab_size": int(vocab_size),
        "embed_dim": cfg.embed_dim,
        "hidden_dim": cfg.hidden_dim,
        "edge_dim": cfg.edge_dim,
        "num_layers": cfg.num_layers,
        "dropout": cfg.dropout,
        "pad_id": int(pad_id),
        "disable_causal_attention": cfg.disable_causal_attention,
        "use_kb_features": cfg.use_kb_features,
    }
    model = build_model_instance(cfg.model_name, model_config).to(device)
    params_info = count_parameters(model)

    train_labels = [int(d.y.item()) for d in train_data]
    pos_weight = compute_class_pos_weight(train_labels)
    loss_fn = CausalGateLossBundle(pos_weight=pos_weight, weights=lw).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.learning_rate * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=cfg.batch_size, shuffle=False)

    # Prepare auxiliary pair iterators if provided (use smaller batch size for CPU efficiency)
    aux_bs = min(8, cfg.batch_size)
    cons_loader = (
        DataLoader(consistency_pairs, batch_size=min(aux_bs, len(consistency_pairs)), shuffle=True)
        if consistency_pairs
        else None
    )
    pair_loader = (
        DataLoader(vuln_fixed_pairs, batch_size=min(aux_bs, len(vuln_fixed_pairs)), shuffle=True)
        if vuln_fixed_pairs
        else None
    )

    best_val_pr_auc = -1.0
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0
    history: List[Dict[str, Any]] = []
    warnings_log: List[str] = []

    ckpt_target = checkpoint_path or (settings.weights_dir / f"{cfg.model_name}.pt")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_losses = {
            "total": [],
            "supervised": [],
            "consistency": [],
            "pair": [],
            "intervention": [],
            "regularization": [],
        }
        grad_norms: List[float] = []

        cons_iter = iter(cons_loader) if cons_loader is not None else None
        pair_iter = iter(pair_loader) if pair_loader is not None else None

        for batch in train_loader:
            if batch.num_nodes == 0:
                warnings_log.append(f"Epoch {epoch}: skipped empty batch")
                continue

            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)

            # Optional consistency / intervention pair
            p_orig = p_trans = ac_orig = ac_trans = as_orig = as_trans = None
            if cons_iter is not None and cfg.model_name in {"causalgate", "vulgnn_edge", "gcn"}:
                try:
                    b_orig, b_trans = next(cons_iter)
                except StopIteration:
                    cons_iter = iter(cons_loader)
                    b_orig, b_trans = next(cons_iter)
                b_orig = b_orig.to(device)
                b_trans = b_trans.to(device)
                out_o = model(b_orig)
                out_t = model(b_trans)
                p_orig, p_trans = out_o["probs"], out_t["probs"]
                if "alpha_c" in out_o and "alpha_c" in out_t and out_o["alpha_c"].shape == out_t["alpha_c"].shape:
                    ac_orig, ac_trans = out_o["alpha_c"], out_t["alpha_c"]
                    as_orig, as_trans = out_o["alpha_s"], out_t["alpha_s"]

            # Optional vulnerable/fixed pair
            l_vuln = l_fixed = None
            if pair_iter is not None:
                try:
                    b_v, b_f = next(pair_iter)
                except StopIteration:
                    pair_iter = iter(pair_loader)
                    b_v, b_f = next(pair_iter)
                b_v = b_v.to(device)
                b_f = b_f.to(device)
                l_vuln = model(b_v)["logits"]
                l_fixed = model(b_f)["logits"]

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(batch)
                loss_dict = loss_fn(
                    out["logits"],
                    batch.y,
                    p_orig=p_orig,
                    p_trans=p_trans,
                    logits_vuln=l_vuln,
                    logits_fixed=l_fixed,
                    alpha_c_orig=ac_orig,
                    alpha_c_trans=ac_trans,
                    alpha_s_orig=as_orig,
                    alpha_s_trans=as_trans,
                    alpha_c=out.get("alpha_c"),
                    alpha_s=out.get("alpha_s"),
                )
                total_loss = loss_dict["total"]

            if torch.isnan(total_loss) or torch.isinf(total_loss):
                warnings_log.append(f"Epoch {epoch}: detected NaN/Inf loss; skipping batch.")
                continue

            if scaler is not None and use_amp:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                gnorm = float(nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                gnorm = float(nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
                optimizer.step()

            if math.isfinite(gnorm):
                grad_norms.append(gnorm)
                if gnorm > cfg.grad_clip * 50:
                    warnings_log.append(f"Epoch {epoch}: high pre-clip grad norm {gnorm:.2f}")

            for k, v in loss_dict.items():
                epoch_losses[k].append(float(v.detach().item()))

        scheduler.step()
        val_metrics = _evaluate_loader(model, val_loader, loss_fn, device)

        # Collapse diagnostics
        if val_metrics["prob_std"] < 1e-4:
            warnings_log.append(
                f"Epoch {epoch}: potential class/probability collapse (val prob std={val_metrics['prob_std']:.6f})."
            )

        epoch_record = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss_total": float(np.mean(epoch_losses["total"])) if epoch_losses["total"] else 0.0,
            "train_loss_supervised": float(np.mean(epoch_losses["supervised"])) if epoch_losses["supervised"] else 0.0,
            "train_loss_consistency": float(np.mean(epoch_losses["consistency"])) if epoch_losses["consistency"] else 0.0,
            "train_loss_pair": float(np.mean(epoch_losses["pair"])) if epoch_losses["pair"] else 0.0,
            "train_loss_intervention": float(np.mean(epoch_losses["intervention"])) if epoch_losses["intervention"] else 0.0,
            "train_loss_regularization": float(np.mean(epoch_losses["regularization"])) if epoch_losses["regularization"] else 0.0,
            "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "val_loss": val_metrics["loss"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_f1": val_metrics["f1"],
            "val_prob_std": val_metrics["prob_std"],
        }
        history.append(epoch_record)
        print(
            f"  [{cfg.model_name}] epoch {epoch}/{cfg.epochs} "
            f"loss={epoch_record['train_loss_total']:.4f} val_pr_auc={val_metrics['pr_auc']:.4f}",
            flush=True,
        )

        if val_metrics["pr_auc"] > best_val_pr_auc:
            best_val_pr_auc = val_metrics["pr_auc"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    save_checkpoint_atomic(
        ckpt_target,
        model,
        model_config,
        cfg,
        best_epoch,
        best_val_pr_auc,
        history,
        register_manifest=register_manifest,
        artifact_id=artifact_id,
    )

    summary = {
        "model_name": cfg.model_name,
        "training_status": cfg.training_status,
        "dataset_version": cfg.dataset_version,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "pos_weight": pos_weight,
        "parameter_count": params_info["total_parameters"],
        "trainable_parameters": params_info["trainable_parameters"],
        "checkpoint_path": str(ckpt_target),
        "checkpoint_size_bytes": ckpt_target.stat().st_size,
        "best_epoch": best_epoch,
        "best_val_pr_auc": round(float(best_val_pr_auc), 4),
        "training_config": asdict(cfg),
        "loss_weights": asdict(lw),
        "warnings": warnings_log,
        "epochs": history,
    }
    hist_target = history_path or (settings.results_dir / "training" / f"{cfg.model_name}_history.json")
    atomic_write_json(hist_target, summary)
    return summary
