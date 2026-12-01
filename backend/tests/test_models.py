"""Unit tests for all 4 ML architectures, losses, training loop, and checkpoint integrity."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch, Data

from backend.app.core.integrity import verify_artifact
from backend.app.models.bow_model import BoWMLP
from backend.app.models.causalgate import CausalGateModel
from backend.app.models.common import count_parameters
from backend.app.models.gcn_model import GCNBaseline
from backend.app.models.losses import CausalGateLossBundle, LossWeights, compute_class_pos_weight
from backend.app.models.registry import build_model_instance
from backend.app.models.training import TrainingConfig, train_model
from backend.app.models.vulgnn_edge import VulGNNEdge
from backend.app.pipeline.feature_encoder import CodeTokenizer, EDGE_ATTR_DIM, POS_ENC_DIM, SEC_FEAT_DIM, GraphFeatureEncoder
from backend.app.pipeline.graph_builder import GraphBuilder


def _make_sample_graphs():
    builder = GraphBuilder()
    tok = CodeTokenizer.load_or_create()
    enc = GraphFeatureEncoder(tok)
    samples = [
        ("void v1(char *s) { char b[8]; strcpy(b, s); }", 1),
        ("void v2(char *p) { free(p); p[0] = 'a'; }", 1),
        ("int s1(int a, int b) { return a + b; }", 0),
        ("void s2(char *d, const char *s, size_t n) { if (d && s && n > 0) d[0] = s[0]; }", 0),
    ]
    data_list = [enc.encode(builder.build_from_source(src, "c"), label=lbl) for src, lbl in samples]
    return data_list, tok


@pytest.mark.parametrize("model_name", ["bow_mlp", "gcn", "vulgnn_edge", "causalgate"])
def test_forward_batch_and_gradients(model_name: str) -> None:
    data_list, tok = _make_sample_graphs()
    batch = Batch.from_data_list(data_list)
    cfg = {
        "vocab_size": tok.vocab_size,
        "embed_dim": 16,
        "hidden_dim": 64,
        "edge_dim": 16,
        "num_layers": 2,
        "dropout": 0.08,
        "pad_id": tok.pad_id,
    }
    model = build_model_instance(model_name, cfg)
    params = count_parameters(model)
    assert params["total_parameters"] > 0

    out = model(batch)
    assert out["logits"].shape == (4,)
    assert out["probs"].shape == (4,)
    assert not torch.isnan(out["logits"]).any()
    assert bool(((out["probs"] >= 0.0) & (out["probs"] <= 1.0)).all())

    if model_name == "causalgate":
        assert out["alpha_c"].shape == (batch.num_nodes,)
        assert out["alpha_s"].shape == (batch.num_nodes,)
        # Each graph's attention sums to ~1.0
        for g_idx in range(4):
            mask = batch.batch == g_idx
            assert abs(float(out["alpha_c"][mask].sum()) - 1.0) < 1e-4
            assert abs(float(out["alpha_s"][mask].sum()) - 1.0) < 1e-4

    loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], batch.y)
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad


@pytest.mark.parametrize("model_name", ["bow_mlp", "gcn", "vulgnn_edge", "causalgate"])
def test_empty_edges_safety(model_name: str) -> None:
    d = Data(
        node_tokens=torch.ones((3, 8), dtype=torch.long),
        node_token_mask=torch.ones((3, 8), dtype=torch.bool),
        node_type_id=torch.zeros((3,), dtype=torch.long),
        x_sec=torch.zeros((3, SEC_FEAT_DIM), dtype=torch.float32),
        pos_enc=torch.zeros((3, POS_ENC_DIM), dtype=torch.float32),
        edge_index=torch.zeros((2, 0), dtype=torch.long),
        edge_type_id=torch.zeros((0,), dtype=torch.long),
        edge_attr=torch.zeros((0, EDGE_ATTR_DIM), dtype=torch.float32),
        edge_tokens=torch.zeros((0, 16), dtype=torch.long),
        num_nodes=3,
    )
    model = build_model_instance(
        model_name,
        {"vocab_size": 256, "embed_dim": 16, "hidden_dim": 32, "edge_dim": 16, "num_layers": 2},
    )
    model.eval()
    with torch.inference_mode():
        out = model(d)
    assert out["probs"].shape == (1,)
    assert not torch.isnan(out["probs"]).any()


def test_loss_bundle_and_training_checkpoint(tmp_path: Path) -> None:
    data_list, tok = _make_sample_graphs()
    pos_w = compute_class_pos_weight([1, 1, 0, 0])
    assert abs(pos_w - 1.0) < 1e-5

    bundle = CausalGateLossBundle(pos_weight=pos_w, weights=LossWeights())
    logits = torch.tensor([1.2, -0.5, 0.3, -1.0])
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0])
    ld = bundle(
        logits,
        targets,
        p_orig=torch.sigmoid(logits),
        p_trans=torch.sigmoid(logits - 0.05),
        logits_vuln=torch.tensor([1.0]),
        logits_fixed=torch.tensor([-1.0]),
        alpha_c_orig=torch.tensor([0.5, 0.5]),
        alpha_c_trans=torch.tensor([0.5, 0.5]),
        alpha_s_orig=torch.tensor([0.8, 0.2]),
        alpha_s_trans=torch.tensor([0.4, 0.6]),
        alpha_c=torch.tensor([0.5, 0.5]),
        alpha_s=torch.tensor([0.8, 0.2]),
    )
    assert ld["total"] > 0

    ckpt = tmp_path / "causalgate_test.pt"
    hist = tmp_path / "causalgate_hist.json"
    summary = train_model(
        data_list,
        data_list,
        vocab_size=tok.vocab_size,
        pad_id=tok.pad_id,
        config=TrainingConfig(
            model_name="causalgate",
            epochs=2,
            batch_size=2,
            hidden_dim=32,
            edge_dim=16,
            num_layers=2,
            training_status="DEMO (unit test)",
        ),
        checkpoint_path=ckpt,
        history_path=hist,
        register_manifest=False,
    )
    assert ckpt.exists()
    assert hist.exists()
    assert len(summary["epochs"]) == 2
    assert summary["parameter_count"] > 0
