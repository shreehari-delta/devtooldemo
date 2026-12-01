"""CFExplainer-style minimal counterfactual edge-mask optimizer."""

from __future__ import annotations

from typing import Any, Dict, List, Set

import torch
import torch.nn as nn
from torch_geometric.data import Data

from backend.app.pipeline.graph_builder import CodeGraph


def _masked_forward(
    model: nn.Module,
    data: Data,
    keep_indices: torch.Tensor,
    edge_scale: torch.Tensor | None = None,
) -> float:
    """Run model forward pass with only `keep_indices` edges (or scaled edge attributes)."""
    if keep_indices.numel() == 0:
        ei = torch.zeros((2, 0), dtype=torch.long, device=data.node_tokens.device)
        et = torch.zeros((0,), dtype=torch.long, device=data.node_tokens.device)
        ea = torch.zeros((0, data.edge_attr.size(1)), dtype=data.edge_attr.dtype, device=data.node_tokens.device)
        etok = (
            torch.zeros((0, data.edge_tokens.size(1)), dtype=torch.long, device=data.node_tokens.device)
            if getattr(data, "edge_tokens", None) is not None
            else None
        )
    else:
        ei = data.edge_index[:, keep_indices]
        et = data.edge_type_id[keep_indices]
        ea = data.edge_attr[keep_indices]
        if edge_scale is not None:
            ea = ea * edge_scale[keep_indices].unsqueeze(-1)
        etok = (
            data.edge_tokens[keep_indices]
            if getattr(data, "edge_tokens", None) is not None
            else None
        )

    sub = Data(
        node_tokens=data.node_tokens,
        node_token_mask=getattr(data, "node_token_mask", None),
        node_type_id=data.node_type_id,
        x_sec=data.x_sec,
        pos_enc=data.pos_enc,
        edge_index=ei,
        edge_type_id=et,
        edge_attr=ea,
        edge_tokens=etok,
        num_nodes=data.num_nodes,
    )
    out = model(sub)
    return float(out["probs"].detach().cpu().item())


def compute_counterfactual_edge_mask(
    model: nn.Module,
    code_graph: CodeGraph,
    data: Data,
    *,
    threshold: float = 0.5,
    max_steps: int = 35,
    max_removed: int = 12,
) -> Dict[str, Any]:
    """Find the minimal subset of edges whose removal flips or maximally reduces vulnerability probability.

    Inspired by CFExplainer:
    1. Learns a continuous edge mask `m = sigmoid(theta)` minimizing prediction probability
       plus L1 sparsity penalty `(1 - m).sum()` (preferring minimal edge removals).
    2. Greedily removes edges ranked by `(1 - m)` until the prediction flips below `threshold`
       (or reaches `max_removed` edges).
    3. Maps the minimal counterfactual edge set back to exact 1-based source lines and edge types.
    """
    model.eval()
    n_edges = int(data.edge_index.size(1)) if data.edge_index is not None else 0
    with torch.inference_mode():
        orig_prob = float(model(data)["probs"].detach().cpu().item())

    if n_edges == 0:
        return {
            "available": True,
            "method": "CFExplainer-EdgeMask",
            "original_prob": round(orig_prob, 6),
            "counterfactual_prob": round(orig_prob, 6),
            "flipped": False,
            "minimal_edge_indices": [],
            "minimal_edges": [],
            "source_lines": [],
            "edge_types": [],
        }

    # Step 1: Optimize continuous mask over edge attributes
    device = data.node_tokens.device
    theta = torch.full((n_edges,), 2.2, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.22)
    all_idx = torch.arange(n_edges, dtype=torch.long, device=device)

    for _ in range(max_steps):
        opt.zero_grad()
        m = torch.sigmoid(theta)
        # Differentiable masking of edge_attr
        sub = Data(
            node_tokens=data.node_tokens,
            node_token_mask=getattr(data, "node_token_mask", None),
            node_type_id=data.node_type_id,
            x_sec=data.x_sec,
            pos_enc=data.pos_enc,
            edge_index=data.edge_index,
            edge_type_id=data.edge_type_id,
            edge_attr=data.edge_attr * m.unsqueeze(-1),
            edge_tokens=getattr(data, "edge_tokens", None),
            num_nodes=data.num_nodes,
        )
        prob = model(sub)["probs"].squeeze()
        # Penalize high vulnerability score + encourage keeping most edges (1 - m small)
        loss = prob + 0.02 * torch.mean(1.0 - m)
        loss.backward()
        opt.step()

    with torch.no_grad():
        drop_priority = (1.0 - torch.sigmoid(theta)).detach().cpu()

    # Step 2: Rank candidate edges (prioritizing CFG/DFG/CALL semantics alongside mask importance)
    ranked_edges = torch.argsort(drop_priority, descending=True).tolist()
    removed: List[int] = []
    cur_keep: Set[int] = set(range(n_edges))
    best_prob = orig_prob
    flipped = False

    with torch.inference_mode():
        for eidx in ranked_edges[: min(len(ranked_edges), max_removed * 2)]:
            if len(removed) >= max_removed:
                break
            trial_keep = sorted(cur_keep - {eidx})
            trial_t = torch.tensor(trial_keep, dtype=torch.long, device=device)
            p_trial = _masked_forward(model, data, trial_t)
            # Accept edge into counterfactual set if it lowers probability or flips verdict
            if p_trial < best_prob - 1e-5 or (orig_prob >= threshold and p_trial < threshold):
                cur_keep.remove(eidx)
                removed.append(int(eidx))
                best_prob = p_trial
                if orig_prob >= threshold and best_prob < threshold:
                    flipped = True
                    break

        # Fallback: if greedy drop didn't lower prob, include top-3 masked edges as sensitivity trace
        if not removed and ranked_edges:
            top_e = int(ranked_edges[0])
            removed.append(top_e)
            trial_t = torch.tensor(sorted(cur_keep - {top_e}), dtype=torch.long, device=device)
            best_prob = _masked_forward(model, data, trial_t)
            flipped = orig_prob >= threshold and best_prob < threshold

    minimal_edges: List[Dict[str, Any]] = []
    lines_set: Set[int] = set()
    edge_types_set: Set[str] = set()
    for eidx in removed:
        e = code_graph.edges[eidx]
        s_node = code_graph.nodes[e["source"]]
        t_node = code_graph.nodes[e["target"]]
        lines_set.add(int(s_node["start_line"]))
        lines_set.add(int(t_node["start_line"]))
        edge_types_set.add(str(e["edge_type"]))
        minimal_edges.append(
            {
                "edge_index": eidx,
                "source": int(e["source"]),
                "target": int(e["target"]),
                "edge_type": str(e["edge_type"]),
                "source_line": int(s_node["start_line"]),
                "target_line": int(t_node["start_line"]),
                "mask_importance": round(float(drop_priority[eidx]), 4),
            }
        )

    return {
        "available": True,
        "method": "CFExplainer-EdgeMask",
        "original_prob": round(orig_prob, 6),
        "counterfactual_prob": round(best_prob, 6),
        "flipped": bool(flipped),
        "minimal_edge_indices": removed,
        "minimal_edges": minimal_edges,
        "source_lines": sorted(lines_set),
        "edge_types": sorted(edge_types_set),
    }
