"""Shared neural building blocks, masked softmax, and parameter counting."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import softmax as pyg_softmax


def masked_mean_token_pool(
    token_emb_layer: nn.Embedding,
    token_ids: torch.Tensor,
    token_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Embed token_ids [N, L] and average only non-padded positions -> [N, D]."""
    emb = token_emb_layer(token_ids)  # [N, L, D]
    if token_mask is None:
        return emb.mean(dim=1)
    mask_f = token_mask.unsqueeze(-1).to(emb.dtype)  # [N, L, 1]
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    return (emb * mask_f).sum(dim=1) / denom


def ensure_batch_vector(data: Data, num_nodes: int, device: torch.device) -> torch.Tensor:
    """Return valid batch vector [N] for either single Data or PyG Batch."""
    batch = getattr(data, "batch", None)
    if batch is None:
        return torch.zeros(num_nodes, dtype=torch.long, device=device)
    return batch


def masked_graph_softmax(
    logits: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: Optional[int] = None,
) -> torch.Tensor:
    """Compute per-graph softmax over node attention logits [N, 1] -> [N, 1]."""
    if torch.onnx.is_in_onnx_export():
        return torch.softmax(logits, dim=0)
    if logits.numel() == 0:
        return logits
    flat = logits.squeeze(-1)
    probs = pyg_softmax(flat, batch, num_nodes=num_graphs)
    return probs.unsqueeze(-1)


def graph_node_counts(batch: torch.Tensor, num_graphs: Optional[int] = None) -> torch.Tensor:
    """Compute per-node graph size N_{g(i)} as float tensor [N, 1] for scale-preserving weighting."""
    if torch.onnx.is_in_onnx_export():
        ones = torch.ones_like(batch, dtype=torch.float32).unsqueeze(-1)
        return ones * ones.sum(dim=0, keepdim=True)
    if batch.numel() == 0:
        return torch.ones((0, 1), dtype=torch.float32, device=batch.device)
    n_g = int(num_graphs if num_graphs is not None else (batch.max().item() + 1))
    ones = torch.ones((batch.numel(),), dtype=torch.float32, device=batch.device)
    counts = torch.zeros((n_g,), dtype=torch.float32, device=batch.device).scatter_add_(0, batch, ones).clamp(min=1.0)
    return counts[batch].unsqueeze(-1)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Measure exact total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_parameters": int(total), "trainable_parameters": int(trainable)}


def safe_edge_index(data: Data, num_nodes: int, device: torch.device) -> Tuple[torch.Tensor, bool]:
    """Return valid edge_index [2, E] and flag indicating if graph has edges."""
    edge_index = getattr(data, "edge_index", None)
    if edge_index is None or edge_index.numel() == 0:
        return torch.zeros((2, 0), dtype=torch.long, device=device), False
    return edge_index, True
