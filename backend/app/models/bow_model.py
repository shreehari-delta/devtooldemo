"""Model A: Graph-agnostic Bag-of-Tokens MLP baseline."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool

from backend.app.models.common import ensure_batch_vector, masked_mean_token_pool


class BoWMLP(nn.Module):
    """Pooled token embedding + MLP binary classifier (ignores graph edges)."""

    model_name = "bow_mlp"

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 16,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, data: Data) -> Dict[str, torch.Tensor]:
        x_tok = masked_mean_token_pool(
            self.token_emb,
            data.node_tokens,
            getattr(data, "node_token_mask", None),
        )
        batch = ensure_batch_vector(data, x_tok.size(0), x_tok.device)
        pooled = global_mean_pool(x_tok, batch)
        logits = self.net(pooled).squeeze(-1)
        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "graph_emb": pooled,
        }
