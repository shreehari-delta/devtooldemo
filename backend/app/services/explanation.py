"""Genuine graph explainability (Gradient x Input + Attention + PyG GNNExplainer) and evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GNNExplainer

from backend.app.models.common import ensure_batch_vector, masked_mean_token_pool, safe_edge_index
from backend.app.models.registry import registry
from backend.app.pipeline.graph_builder import CodeGraph
from backend.app.pipeline.source_mapper import aggregate_node_scores_to_lines, top_suspicious_lines
from backend.app.services.counterfactual import compute_counterfactual_edge_mask


def _normalize_scores(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    mx = float(np.max(arr))
    mn = float(np.min(arr))
    if mx - mn < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


def _compute_gradient_attribution(
    model: nn.Module,
    data: Data,
    model_name: str,
) -> Tuple[np.ndarray, np.ndarray, str, List[str]]:
    """Compute real gradient-based node and edge attribution scores."""
    warnings: List[str] = []
    n_nodes = data.num_nodes
    n_edges = data.edge_index.size(1) if data.edge_index is not None else 0

    # Clone tensors to enable gradients on continuous inputs / embeddings
    x_sec = data.x_sec.detach().clone().requires_grad_(True)
    pos_enc = data.pos_enc.detach().clone().requires_grad_(True)
    edge_attr = (
        data.edge_attr.detach().clone().requires_grad_(True)
        if n_edges > 0
        else data.edge_attr.detach().clone()
    )

    model.eval()
    model.zero_grad(set_to_none=True)

    # Register hook on token_emb output so discrete token IDs get continuous gradient attribution
    tok_activations: List[torch.Tensor] = []

    def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        out.retain_grad()
        tok_activations.append(out)

    handle = model.token_emb.register_forward_hook(_hook)
    try:
        clone_data = Data(
            node_tokens=data.node_tokens,
            node_token_mask=getattr(data, "node_token_mask", None),
            node_type_id=data.node_type_id,
            x_sec=x_sec,
            pos_enc=pos_enc,
            edge_index=data.edge_index,
            edge_type_id=data.edge_type_id,
            edge_attr=edge_attr,
            edge_tokens=getattr(data, "edge_tokens", None),
            num_nodes=n_nodes,
        )
        out = model(clone_data)
        target_logit = out["logits"].sum()
        target_logit.backward()
    finally:
        handle.remove()

    node_scores = np.zeros(n_nodes, dtype=np.float32)
    if x_sec.grad is not None:
        node_scores += (x_sec.grad * x_sec).abs().sum(dim=-1).detach().cpu().numpy()
    if pos_enc.grad is not None:
        node_scores += (pos_enc.grad * pos_enc).abs().sum(dim=-1).detach().cpu().numpy()
    if tok_activations and tok_activations[0].grad is not None:
        # tok_activations[0] corresponds to node_tokens [N, L, D]
        t_act = tok_activations[0]
        if t_act.shape[0] == n_nodes:
            node_scores += (t_act.grad * t_act).abs().sum(dim=(1, 2)).detach().cpu().numpy()

    # Combine with CausalGate security-semantic attention alpha_c if available
    if "alpha_c" in out and out["alpha_c"] is not None:
        ac = out["alpha_c"].detach().cpu().numpy()
        node_scores = 0.55 * _normalize_scores(node_scores) + 0.45 * _normalize_scores(ac)
        method = "Gradient x Input + CausalGate alpha_c"
    else:
        node_scores = _normalize_scores(node_scores)
        method = "Gradient x Input"

    # Edge attribution: gradient x input on edge_attr + endpoint node score geometric mean
    if n_edges > 0:
        if edge_attr.grad is not None and model_name != "bow_mlp":
            e_grad = (edge_attr.grad * edge_attr).abs().sum(dim=-1).detach().cpu().numpy()
            src_idx = data.edge_index[0].detach().cpu().numpy()
            dst_idx = data.edge_index[1].detach().cpu().numpy()
            ep_score = 0.5 * (node_scores[src_idx] + node_scores[dst_idx])
            edge_scores = _normalize_scores(0.6 * _normalize_scores(e_grad) + 0.4 * ep_score)
        elif model_name == "bow_mlp":
            edge_scores = np.zeros(n_edges, dtype=np.float32)
            warnings.append("BoW-MLP ignores graph topology; edge importance scores are 0.")
        else:
            src_idx = data.edge_index[0].detach().cpu().numpy()
            dst_idx = data.edge_index[1].detach().cpu().numpy()
            edge_scores = _normalize_scores(0.5 * (node_scores[src_idx] + node_scores[dst_idx]))
    else:
        edge_scores = np.zeros(0, dtype=np.float32)

    return node_scores, edge_scores, method, warnings


class _TensorGraphWrapper(nn.Module):
    """Adapter exposing (x, edge_index) signature for PyTorch Geometric GNNExplainer."""

    def __init__(self, base_model: nn.Module, template_data: Data) -> None:
        super().__init__()
        self.base_model = base_model
        self.template = template_data

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # Modulate x_sec by maskable continuous tensor x [N, SEC_FEAT_DIM]
        d = Data(
            node_tokens=self.template.node_tokens,
            node_token_mask=getattr(self.template, "node_token_mask", None),
            node_type_id=self.template.node_type_id,
            x_sec=x,
            pos_enc=self.template.pos_enc,
            edge_index=edge_index,
            edge_type_id=self.template.edge_type_id[: edge_index.size(1)]
            if self.template.edge_type_id.numel() >= edge_index.size(1)
            else torch.zeros((edge_index.size(1),), dtype=torch.long, device=x.device),
            edge_attr=self.template.edge_attr[: edge_index.size(1)]
            if self.template.edge_attr.size(0) >= edge_index.size(1)
            else torch.zeros((edge_index.size(1), self.template.edge_attr.size(1)), device=x.device),
            edge_tokens=self.template.edge_tokens[: edge_index.size(1)]
            if getattr(self.template, "edge_tokens", None) is not None
            and self.template.edge_tokens.size(0) >= edge_index.size(1)
            else None,
            num_nodes=x.size(0),
        )
        return self.base_model(d)["logits"].view(-1, 1)


def _compute_gnn_explainer(
    model: nn.Module,
    data: Data,
    epochs: int = 35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run PyG GNNExplainer over structural node features and edge masks."""
    wrapper = _TensorGraphWrapper(model, data)
    explainer = Explainer(
        model=wrapper,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="binary_classification",
            task_level="graph",
            return_type="raw",
        ),
    )
    explanation = explainer(data.x_sec, data.edge_index)
    n_mask = explanation.node_mask
    node_scores = (
        _normalize_scores(n_mask.abs().mean(dim=-1).detach().cpu().numpy())
        if n_mask is not None
        else np.zeros(data.num_nodes, dtype=np.float32)
    )
    e_mask = explanation.edge_mask
    edge_scores = (
        _normalize_scores(e_mask.detach().cpu().numpy())
        if e_mask is not None
        else np.zeros(data.edge_index.size(1), dtype=np.float32)
    )
    return node_scores, edge_scores


def explain_prediction(
    code_graph: CodeGraph,
    data: Data,
    source: str,
    *,
    model_name: str = "causalgate",
    method: str = "gradient",
    top_k_nodes: int = 12,
    top_k_edges: int = 20,
) -> Dict[str, Any]:
    """Generate node, edge, trigger-subgraph, and line-level explanations."""
    reg = registry.get_ready_model(model_name)
    assert reg.model is not None

    warnings: List[str] = []
    used_method = "Gradient x Input"
    counterfactual_info: Optional[Dict[str, Any]] = None

    try:
        if method == "gnn_explainer" and model_name != "bow_mlp" and data.edge_index.size(1) > 0:
            node_scores, edge_scores = _compute_gnn_explainer(reg.model, data)
            used_method = "PyTorch Geometric GNNExplainer"
        else:
            node_scores, edge_scores, used_method, w_list = _compute_gradient_attribution(
                reg.model, data, model_name
            )
            warnings.extend(w_list)
            if method == "counterfactual":
                counterfactual_info = compute_counterfactual_edge_mask(
                    reg.model, code_graph, data, threshold=0.5
                )
                used_method = "CFExplainer Counterfactual + Gradient Attribution"
                # Boost edge scores for minimal counterfactual edges
                for e_item in counterfactual_info.get("minimal_edges", []):
                    eidx = int(e_item["edge_index"])
                    if 0 <= eidx < len(edge_scores):
                        edge_scores[eidx] = max(
                            float(edge_scores[eidx]), float(e_item["mask_importance"])
                        )
    except Exception as exc:
        warnings.append(f"Primary explainer failed ({exc}); fell back to gradient attribution.")
        node_scores, edge_scores, used_method, w_list = _compute_gradient_attribution(
            reg.model, data, model_name
        )
        warnings.extend(w_list)

    # Rank nodes & edges
    n_idx_sorted = np.argsort(-node_scores)[:top_k_nodes]
    important_nodes = [
        {
            "node_id": int(idx),
            "node_type": code_graph.nodes[int(idx)]["node_type"],
            "token_repr": code_graph.nodes[int(idx)]["token_repr"],
            "start_line": int(code_graph.nodes[int(idx)]["start_line"]),
            "end_line": int(code_graph.nodes[int(idx)]["end_line"]),
            "score": round(float(node_scores[int(idx)]), 4),
        }
        for idx in n_idx_sorted
    ]

    important_edges: List[Dict[str, Any]] = []
    if len(edge_scores) > 0:
        e_idx_sorted = np.argsort(-edge_scores)[:top_k_edges]
        for eidx in e_idx_sorted:
            edge = code_graph.edges[int(eidx)]
            important_edges.append(
                {
                    "edge_index": int(eidx),
                    "source": int(edge["source"]),
                    "target": int(edge["target"]),
                    "edge_type": edge["edge_type"],
                    "score": round(float(edge_scores[int(eidx)]), 4),
                }
            )

    # Trigger subgraph node IDs (top nodes + endpoints of top edges)
    trigger_node_ids: Set[int] = {item["node_id"] for item in important_nodes[:8]}
    for eitem in important_edges[:10]:
        if eitem["score"] > 0.25:
            trigger_node_ids.add(eitem["source"])
            trigger_node_ids.add(eitem["target"])

    line_scores = aggregate_node_scores_to_lines(
        code_graph.nodes, node_scores.tolist(), code_graph.total_lines
    )
    suspicious_lines = top_suspicious_lines(line_scores, source.splitlines(), top_k=8)

    return {
        "available": True,
        "method": used_method,
        "warnings": warnings,
        "disclaimer": "Model interpretation only; highlighted structures are NOT proof of vulnerability.",
        "node_scores": [round(float(x), 4) for x in node_scores.tolist()],
        "edge_scores": [round(float(x), 4) for x in edge_scores.tolist()],
        "line_scores": {str(k): round(float(v), 4) for k, v in line_scores.items()},
        "suspicious_lines": suspicious_lines,
        "important_nodes": important_nodes,
        "important_edges": important_edges,
        "trigger_subgraph_nodes": sorted(trigger_node_ids),
        "counterfactual": counterfactual_info,
    }


def evaluate_line_explanation(
    predicted_line_scores: Dict[int, float],
    ground_truth_lines: Sequence[int],
    total_lines: int,
    *,
    k: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate explanation line alignment via Hit@k and IoU vs Random baseline."""
    gt = set(int(x) for x in ground_truth_lines if 1 <= int(x) <= total_lines)
    if not gt:
        return {"evaluated": False, "reason": "No ground-truth FLAW/diff lines available."}

    ranked_lines = [
        ln for ln, _ in sorted(predicted_line_scores.items(), key=lambda x: x[1], reverse=True)
    ]
    top_k = set(ranked_lines[:k])
    hit_at_k = 1.0 if (top_k & gt) else 0.0
    union = top_k | gt
    iou = len(top_k & gt) / len(union) if union else 0.0

    # Random baseline expectation (Monte Carlo 200 draws)
    rng = np.random.default_rng(seed)
    all_lines = list(range(1, max(1, total_lines) + 1))
    rand_hits = []
    rand_ious = []
    draw_k = min(k, len(all_lines))
    for _ in range(200):
        pick = set(int(x) for x in rng.choice(all_lines, size=draw_k, replace=False))
        rand_hits.append(1.0 if (pick & gt) else 0.0)
        u = pick | gt
        rand_ious.append(len(pick & gt) / len(u) if u else 0.0)

    return {
        "evaluated": True,
        "k": k,
        "hit_at_k": round(hit_at_k, 4),
        "iou": round(iou, 4),
        "random_baseline_hit_at_k": round(float(np.mean(rand_hits)), 4),
        "random_baseline_iou": round(float(np.mean(rand_ious)), 4),
        "ground_truth_lines": sorted(gt),
        "predicted_top_k_lines": sorted(top_k),
    }
