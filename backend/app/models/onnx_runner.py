"""ONNX export and onnxruntime CPU inference runner for CausalGate and VulGNN_Edge."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from torch_geometric.data import Data

from backend.app.config import settings
from backend.app.core.integrity import record_artifact_in_manifest
from backend.app.pipeline.feature_encoder import EDGE_ATTR_DIM, POS_ENC_DIM, SEC_FEAT_DIM


class _ONNXModelWrapper(nn.Module):
    """Flat-tensor forward wrapper around CausalGateModel / VulGNNEdge for clean ONNX export."""

    def __init__(self, base_model: nn.Module, model_name: str) -> None:
        super().__init__()
        self.base_model = base_model
        self.model_name = model_name

    def forward(
        self,
        node_tokens: torch.Tensor,
        node_token_mask: torch.Tensor,
        node_type_id: torch.Tensor,
        x_sec: torch.Tensor,
        pos_enc: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type_id: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        data = Data(
            node_tokens=node_tokens,
            node_token_mask=node_token_mask,
            node_type_id=node_type_id,
            x_sec=x_sec,
            pos_enc=pos_enc,
            edge_index=edge_index,
            edge_type_id=edge_type_id,
            edge_attr=edge_attr,
            edge_tokens=edge_tokens,
            num_nodes=node_tokens.size(0),
        )
        out = self.base_model(data)
        logits = out["logits"].view(1)
        probs = out["probs"].view(1)
        alpha_c = out["alpha_c"] if "alpha_c" in out else torch.zeros(node_tokens.size(0), dtype=torch.float32)
        alpha_s = out["alpha_s"] if "alpha_s" in out else torch.zeros(node_tokens.size(0), dtype=torch.float32)
        return logits, probs, alpha_c, alpha_s


def export_model_to_onnx(
    model: nn.Module,
    model_name: str,
    out_path: Optional[Path] = None,
    *,
    register_manifest: bool = True,
) -> Path:
    """Export a trained PyTorch graph model to ONNX format with dynamic node/edge axes."""
    target = out_path or (settings.weights_dir / f"{model_name}.onnx")
    target.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    wrapper = _ONNXModelWrapper(model_cpu, model_name).eval()

    n_nodes = 10
    n_edges = 12
    dummy = (
        torch.ones((n_nodes, settings.node_token_limit), dtype=torch.long),
        torch.ones((n_nodes, settings.node_token_limit), dtype=torch.bool),
        torch.zeros((n_nodes,), dtype=torch.long),
        torch.zeros((n_nodes, SEC_FEAT_DIM), dtype=torch.float32),
        torch.zeros((n_nodes, POS_ENC_DIM), dtype=torch.float32),
        torch.tensor(
            [[i % n_nodes for i in range(n_edges)], [(i + 1) % n_nodes for i in range(n_edges)]],
            dtype=torch.long,
        ),
        torch.zeros((n_edges,), dtype=torch.long),
        torch.zeros((n_edges, EDGE_ATTR_DIM), dtype=torch.float32),
        torch.ones((n_edges, settings.edge_token_limit), dtype=torch.long),
    )

    input_names = [
        "node_tokens",
        "node_token_mask",
        "node_type_id",
        "x_sec",
        "pos_enc",
        "edge_index",
        "edge_type_id",
        "edge_attr",
        "edge_tokens",
    ]
    output_names = ["logits", "probs", "alpha_c", "alpha_s"]
    dynamic_axes = {
        "node_tokens": {0: "num_nodes"},
        "node_token_mask": {0: "num_nodes"},
        "node_type_id": {0: "num_nodes"},
        "x_sec": {0: "num_nodes"},
        "pos_enc": {0: "num_nodes"},
        "edge_index": {1: "num_edges"},
        "edge_type_id": {0: "num_edges"},
        "edge_attr": {0: "num_edges"},
        "edge_tokens": {0: "num_edges"},
        "alpha_c": {0: "num_nodes"},
        "alpha_s": {0: "num_nodes"},
    }

    tmp_path = target.with_suffix(".onnx.tmp")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            str(tmp_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    tmp_path.replace(target)

    if register_manifest:
        record_artifact_in_manifest(
            f"onnx_{model_name}",
            target,
            kind="onnx",
            model_name=model_name,
            metadata={"opset_version": 17},
        )
    return target


class ONNXGraphRunner:
    """CPU/WebGPU-ready onnxruntime inference session for exported CausalGate/VulGNN models."""

    def __init__(self, onnx_path: Path) -> None:
        self.onnx_path = onnx_path
        self.size_bytes = onnx_path.stat().st_size
        self.size_mb = round(self.size_bytes / (1024 * 1024), 3)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.expected_inputs = {inp.name for inp in self.session.get_inputs()}

    def predict(self, data: Data) -> Dict[str, Any]:
        """Run fast ONNX inference on a single PyG Data graph."""
        n = int(data.num_nodes)
        has_edges = data.edge_index is not None and data.edge_index.numel() > 0
        if has_edges:
            edge_index = data.edge_index.detach().cpu().numpy().astype(np.int64)
            edge_type_id = data.edge_type_id.detach().cpu().numpy().astype(np.int64)
            edge_attr = data.edge_attr.detach().cpu().numpy().astype(np.float32)
            edge_tokens = (
                data.edge_tokens.detach().cpu().numpy().astype(np.int64)
                if getattr(data, "edge_tokens", None) is not None
                else np.zeros((edge_index.shape[1], settings.edge_token_limit), dtype=np.int64)
            )
        else:
            # Guard empty-edge graphs with a zero-attribute self-loop for ONNX shape safety
            edge_index = np.array([[0], [0]], dtype=np.int64)
            edge_type_id = np.zeros((1,), dtype=np.int64)
            edge_attr = np.zeros((1, EDGE_ATTR_DIM), dtype=np.float32)
            edge_tokens = np.zeros((1, settings.edge_token_limit), dtype=np.int64)

        feed = {
            "node_tokens": data.node_tokens.detach().cpu().numpy().astype(np.int64),
            "node_token_mask": data.node_token_mask.detach().cpu().numpy().astype(bool),
            "node_type_id": data.node_type_id.detach().cpu().numpy().astype(np.int64),
            "x_sec": data.x_sec.detach().cpu().numpy().astype(np.float32),
            "pos_enc": data.pos_enc.detach().cpu().numpy().astype(np.float32),
            "edge_index": edge_index,
            "edge_type_id": edge_type_id,
            "edge_attr": edge_attr,
            "edge_tokens": edge_tokens,
        }
        filtered_feed = {k: v for k, v in feed.items() if k in self.expected_inputs}
        outputs = self.session.run(None, filtered_feed)
        logits = outputs[0]
        probs = outputs[1]
        alpha_c = outputs[2] if len(outputs) > 2 else np.zeros((n,), dtype=np.float32)
        alpha_s = outputs[3] if len(outputs) > 3 else np.zeros((n,), dtype=np.float32)
        return {
            "logit": float(logits[0]),
            "prob": float(probs[0]),
            "alpha_c": [round(float(x), 6) for x in alpha_c.tolist()[:n]],
            "alpha_s": [round(float(x), 6) for x in alpha_s.tolist()[:n]],
        }
