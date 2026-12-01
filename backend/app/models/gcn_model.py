"""Model B: Standard GCN baseline over AST/CFG/DFG topology."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, GraphNorm, global_mean_pool

from backend.app.models.common import ensure_batch_vector, masked_mean_token_pool, safe_edge_index
from backend.app.pipeline.feature_encoder import POS_ENC_DIM
from backend.app.pipeline.graph_builder import NODE_TYPES


class GCNBaseline(nn.Module):
    """Multi-layer GCN with token + node-type + positional features."""

    model_name = "gcn"

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 16,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.node_type_emb = nn.Embedding(len(NODE_TYPES), embed_dim)
        in_dim = embed_dim * 2 + POS_ENC_DIM
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([GraphNorm(hidden_dim) for _ in range(num_layers)])
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, data: Data) -> Dict[str, torch.Tensor]:
        tok_vec = masked_mean_token_pool(
            self.token_emb,
            data.node_tokens,
            getattr(data, "node_token_mask", None),
        )
        nt_vec = self.node_type_emb(data.node_type_id)
        h = torch.cat([tok_vec, nt_vec, data.pos_enc], dim=-1)
        h = self.input_proj(h)

        batch = ensure_batch_vector(data, h.size(0), h.device)
        edge_index, has_edges = safe_edge_index(data, h.size(0), h.device)

        for conv, norm in zip(self.convs, self.norms):
            if has_edges:
                h_next = conv(h, edge_index)
            else:
                h_next = h
            h_next = norm(h_next, batch)
            h_next = self.act(h_next)
            h_next = self.drop(h_next)
            h = h + h_next

        pooled = global_mean_pool(h, batch)
        logits = self.classifier(pooled).squeeze(-1)
        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "graph_emb": pooled,
            "node_emb": h,
        }
