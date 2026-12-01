"""Model C: VulGNN_Edge — lightweight edge-conditioned GeneralConv GNN."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GeneralConv, GraphNorm, global_mean_pool

from backend.app.models.common import ensure_batch_vector, masked_mean_token_pool, safe_edge_index
from backend.app.pipeline.feature_encoder import EDGE_ATTR_DIM, POS_ENC_DIM
from backend.app.pipeline.graph_builder import EDGE_TYPES, NODE_TYPES


class VulGNNEdge(nn.Module):
    """Lightweight 5-layer edge-aware GNN inspired by VulGNN."""

    model_name = "vulgnn_edge"

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 16,
        hidden_dim: int = 128,
        edge_dim: int = 32,
        num_layers: int = 6,
        dropout: float = 0.08,
        pad_id: int = 0,
        attention_type: str = "dot_product",
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.node_type_emb = nn.Embedding(len(NODE_TYPES), embed_dim)
        self.edge_type_emb = nn.Embedding(len(EDGE_TYPES), embed_dim)

        node_in_dim = embed_dim * 2 + POS_ENC_DIM + 1  # +1 for kb_risk scalar
        self.node_proj = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.PReLU(),
        )

        edge_in_dim = embed_dim * 2 + EDGE_ATTR_DIM
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_in_dim, edge_dim),
            nn.PReLU(),
        )

        self.convs = nn.ModuleList(
            [
                GeneralConv(
                    hidden_dim,
                    hidden_dim,
                    in_edge_channels=edge_dim,
                    aggr="add",
                    directed_msg=True,
                    heads=2,
                    attention=True,
                    attention_type=attention_type,
                )
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([GraphNorm(hidden_dim) for _ in range(num_layers)])
        self.acts = nn.ModuleList([nn.PReLU() for _ in range(num_layers)])
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, 1)

    def _encode_edges(self, data: Data, device: torch.device) -> torch.Tensor:
        edge_tokens = getattr(data, "edge_tokens", None)
        if edge_tokens is not None and edge_tokens.numel() > 0:
            etok = masked_mean_token_pool(self.token_emb, edge_tokens)
        else:
            etok = torch.zeros((data.edge_index.size(1), self.token_emb.embedding_dim), device=device)
        etype = self.edge_type_emb(data.edge_type_id)
        e_raw = torch.cat([etok, etype, data.edge_attr], dim=-1)
        return self.edge_proj(e_raw)

    def forward(self, data: Data) -> Dict[str, torch.Tensor]:
        tok_vec = masked_mean_token_pool(
            self.token_emb,
            data.node_tokens,
            getattr(data, "node_token_mask", None),
        )
        nt_vec = self.node_type_emb(data.node_type_id)
        kb_scalar = data.x_sec[:, 22:23]
        h = self.node_proj(torch.cat([tok_vec, nt_vec, data.pos_enc, kb_scalar], dim=-1))

        in_onnx = torch.onnx.is_in_onnx_export()
        batch = ensure_batch_vector(data, h.size(0), h.device)
        edge_index, has_edges = safe_edge_index(data, h.size(0), h.device)
        edge_feat = self._encode_edges(data, h.device) if (in_onnx or has_edges) else None

        for conv, norm, act in zip(self.convs, self.norms, self.acts):
            if (in_onnx or has_edges) and edge_feat is not None:
                h_next = conv(h, edge_index, edge_attr=edge_feat)
            else:
                h_next = h
            h_next = norm(h_next, None if in_onnx else batch)
            h_next = act(h_next)
            h_next = self.drop(h_next)
            h = h + h_next

        pooled = h.mean(dim=0, keepdim=True) if in_onnx else global_mean_pool(h, batch)
        logits = self.classifier(pooled).squeeze(-1)
        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "graph_emb": pooled,
            "node_emb": h,
        }
