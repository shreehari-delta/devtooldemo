"""Model D: CausalGate — Causal-inspired dual-branch security-semantic GNN."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GeneralConv, GraphNorm, global_mean_pool

from backend.app.models.common import (
    ensure_batch_vector,
    graph_node_counts,
    masked_graph_softmax,
    masked_mean_token_pool,
    safe_edge_index,
)
from backend.app.pipeline.feature_encoder import EDGE_ATTR_DIM, POS_ENC_DIM, SEC_FEAT_DIM
from backend.app.pipeline.graph_builder import EDGE_TYPES, NODE_TYPES


class CausalGateModel(nn.Module):
    """Dual-branch graph architecture separating original token syntax from structural security semantics.

    Branch 1 (h_orig): Raw source token embeddings + positional encoding.
    Branch 2 (h_security): Structural AST/CFG/DFG + node-type + KB risk features (zero identifier names).
    Dual Attention: alpha_c (security-semantic) and alpha_s (original/syntax-sensitive).
    """

    model_name = "causalgate"

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 16,
        hidden_dim: int = 128,
        edge_dim: int = 32,
        num_layers: int = 5,
        dropout: float = 0.08,
        pad_id: int = 0,
        disable_causal_attention: bool = False,
        use_kb_features: bool = True,
        attention_type: str = "additive",
    ) -> None:
        super().__init__()
        self.disable_causal_attention = disable_causal_attention
        self.use_kb_features = use_kb_features

        self.token_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.node_type_emb = nn.Embedding(len(NODE_TYPES), embed_dim)
        self.edge_type_emb = nn.Embedding(len(EDGE_TYPES), embed_dim)

        # Branch 1: Original / syntax-sensitive representation
        orig_in_dim = embed_dim + POS_ENC_DIM
        self.branch_orig = nn.Sequential(
            nn.Linear(orig_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Branch 2: Security-semantic representation (invariant to variable renaming)
        sec_in_dim = SEC_FEAT_DIM + embed_dim + POS_ENC_DIM
        self.branch_security = nn.Sequential(
            nn.Linear(sec_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Dual node attention scorers
        self.attn_c_scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.attn_s_scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Fusion projection
        self.fusion_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.PReLU(),
        )

        edge_in_dim = embed_dim + EDGE_ATTR_DIM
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

    def forward(self, data: Data) -> Dict[str, torch.Tensor]:
        in_onnx = torch.onnx.is_in_onnx_export()
        n_nodes = data.node_tokens.size(0)
        device = data.node_tokens.device
        batch = ensure_batch_vector(data, n_nodes, device)
        num_graphs = 1 if in_onnx else (int(batch.max().item() + 1) if n_nodes > 0 else 1)

        # Branch 1: Original token representation
        tok_vec = masked_mean_token_pool(
            self.token_emb,
            data.node_tokens,
            getattr(data, "node_token_mask", None),
        )
        h_orig = self.branch_orig(torch.cat([tok_vec, data.pos_enc], dim=-1))

        # Branch 2: Security-semantic structural representation
        x_sec = data.x_sec
        if not self.use_kb_features:
            x_sec = x_sec.clone()
            x_sec[:, 22] = 0.0
        nt_vec = self.node_type_emb(data.node_type_id)
        h_security = self.branch_security(torch.cat([x_sec, nt_vec, data.pos_enc], dim=-1))

        # Dual attention distributions
        if self.disable_causal_attention:
            counts = graph_node_counts(batch, num_graphs)
            uniform = 1.0 / counts
            alpha_c = uniform
            alpha_s = uniform
        else:
            alpha_c = masked_graph_softmax(self.attn_c_scorer(h_security), batch, num_graphs)
            alpha_s = masked_graph_softmax(self.attn_s_scorer(h_orig), batch, num_graphs)

        # Scale by N_g so graph size does not vanish magnitudes before mean pooling
        n_g = graph_node_counts(batch, num_graphs)
        weighted_sec = (n_g * alpha_c) * h_security
        weighted_orig = (n_g * alpha_s) * h_orig
        h = self.fusion_proj(torch.cat([weighted_sec, weighted_orig], dim=-1))

        edge_index, has_edges = safe_edge_index(data, n_nodes, device)
        if has_edges:
            etype_vec = self.edge_type_emb(data.edge_type_id)
            edge_feat = self.edge_proj(torch.cat([etype_vec, data.edge_attr], dim=-1))
        else:
            edge_feat = None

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
            "alpha_c": alpha_c.squeeze(-1),
            "alpha_s": alpha_s.squeeze(-1),
            "h_orig": h_orig,
            "h_security": h_security,
            "node_emb": h,
            "graph_emb": pooled,
        }
