"""Mathematical training objectives for CausalGate and baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LossWeights:
    """Configurable objective weights (all logged separately during training)."""

    lambda_consistency: float = 0.2
    lambda_pair: float = 0.3
    lambda_intervention: float = 0.25
    lambda_regularization: float = 0.05
    pair_margin: float = 1.0
    intervention_margin: float = 0.02


def compute_class_pos_weight(labels: np.ndarray | list[int]) -> float:
    """Compute positive class weight from training split only: n_neg / max(1, n_pos)."""
    arr = np.asarray(labels, dtype=np.int64)
    n_pos = int((arr == 1).sum())
    n_neg = int((arr == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 1.0
    # Cap extreme weights at 10.0 to stabilize gradients on imbalanced code datasets
    return float(min(10.0, max(0.1, n_neg / n_pos)))


class CausalGateLossBundle(nn.Module):
    """Combines supervised BCE with optional consistency, pairwise, intervention, and reg terms."""

    def __init__(self, pos_weight: float = 1.0, weights: Optional[LossWeights] = None) -> None:
        super().__init__()
        self.weights = weights or LossWeights()
        self.register_buffer("pos_weight", torch.tensor([float(pos_weight)], dtype=torch.float32))

    def supervised_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            logits.view(-1),
            targets.view(-1).float(),
            pos_weight=self.pos_weight.to(logits.device),
        )

    @staticmethod
    def consistency_loss(p_orig: torch.Tensor, p_trans: torch.Tensor) -> torch.Tensor:
        """L_consistency = mean((p(original) - p(transformed))^2)."""
        return torch.mean((p_orig.view(-1) - p_trans.view(-1)) ** 2)

    @staticmethod
    def pair_ranking_loss(
        logits_vuln: torch.Tensor,
        logits_fixed: torch.Tensor,
        margin: float = 1.0,
    ) -> torch.Tensor:
        """L_pair = mean(max(0, margin - score(vulnerable) + score(fixed)))."""
        return torch.mean(F.relu(margin - logits_vuln.view(-1) + logits_fixed.view(-1)))

    @staticmethod
    def intervention_loss(
        alpha_c_orig: torch.Tensor,
        alpha_c_trans: torch.Tensor,
        alpha_s_orig: torch.Tensor,
        alpha_s_trans: torch.Tensor,
        margin: float = 0.02,
    ) -> torch.Tensor:
        """Measure whether benign syntactic changes shift alpha_s more than alpha_c.

        Penalizes instability of alpha_c and encourages |delta alpha_c| < |delta alpha_s| - margin
        without forcing alpha_s to collapse to zero.
        """
        delta_c = torch.mean(torch.abs(alpha_c_orig.view(-1) - alpha_c_trans.view(-1)))
        delta_s = torch.mean(torch.abs(alpha_s_orig.view(-1) - alpha_s_trans.view(-1)))
        return delta_c + F.relu(delta_c - delta_s + margin)

    @staticmethod
    def attention_entropy_reg(alpha_c: torch.Tensor, alpha_s: torch.Tensor) -> torch.Tensor:
        """Mild anti-collapse penalty preventing degenerate single-node spikes when graphs are large."""
        eps = 1e-8
        ac = alpha_c.view(-1).clamp(min=eps)
        as_ = alpha_s.view(-1).clamp(min=eps)
        # Encourage bounded L2 norm of attention weights (softer than full uniform)
        return torch.mean(ac * ac) + torch.mean(as_ * as_)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        p_orig: Optional[torch.Tensor] = None,
        p_trans: Optional[torch.Tensor] = None,
        logits_vuln: Optional[torch.Tensor] = None,
        logits_fixed: Optional[torch.Tensor] = None,
        alpha_c_orig: Optional[torch.Tensor] = None,
        alpha_c_trans: Optional[torch.Tensor] = None,
        alpha_s_orig: Optional[torch.Tensor] = None,
        alpha_s_trans: Optional[torch.Tensor] = None,
        alpha_c: Optional[torch.Tensor] = None,
        alpha_s: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        l_sup = self.supervised_loss(logits, targets)
        zero = torch.zeros((), dtype=logits.dtype, device=logits.device)

        l_cons = (
            self.consistency_loss(p_orig, p_trans)
            if (p_orig is not None and p_trans is not None and self.weights.lambda_consistency > 0)
            else zero
        )
        l_pair = (
            self.pair_ranking_loss(logits_vuln, logits_fixed, self.weights.pair_margin)
            if (logits_vuln is not None and logits_fixed is not None and self.weights.lambda_pair > 0)
            else zero
        )
        l_int = (
            self.intervention_loss(
                alpha_c_orig,
                alpha_c_trans,
                alpha_s_orig,
                alpha_s_trans,
                self.weights.intervention_margin,
            )
            if (
                alpha_c_orig is not None
                and alpha_c_trans is not None
                and alpha_s_orig is not None
                and alpha_s_trans is not None
                and self.weights.lambda_intervention > 0
            )
            else zero
        )
        l_reg = (
            self.attention_entropy_reg(alpha_c, alpha_s)
            if (alpha_c is not None and alpha_s is not None and self.weights.lambda_regularization > 0)
            else zero
        )

        total = (
            l_sup
            + self.weights.lambda_consistency * l_cons
            + self.weights.lambda_pair * l_pair
            + self.weights.lambda_intervention * l_int
            + self.weights.lambda_regularization * l_reg
        )
        return {
            "total": total,
            "supervised": l_sup,
            "consistency": l_cons,
            "pair": l_pair,
            "intervention": l_int,
            "regularization": l_reg,
        }
