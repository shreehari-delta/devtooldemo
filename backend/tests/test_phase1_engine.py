"""Phase 1 tests: ONNX edge inference parity, CFExplainer, Secret Firewall, Selective RAG, Verify-Patch."""

from __future__ import annotations

import torch
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.models.registry import registry
from backend.app.pipeline.feature_encoder import CodeTokenizer, GraphFeatureEncoder
from backend.app.pipeline.graph_builder import GraphBuilder
from backend.app.services.counterfactual import compute_counterfactual_edge_mask
from backend.app.services.local_rag import LocalBM25Store, ensure_seed_advisories, selective_rag_lookup
from backend.app.services.secret_firewall import sanitize_context


def test_secret_firewall_masks_credentials_and_preserves_structure():
    src = (
        'const char *aws_key = "AKIA1234567890ABCDEF";\n'
        'const char *gh = "ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789";\n'
        'const char *password = "SuperSecretPass98765";\n'
        "void copy_input(char *dst, const char *src) { strcpy(dst, src); }\n"
    )
    fw = sanitize_context(src)
    assert fw["had_secrets"] is True
    assert fw["masked_count"] >= 3
    assert "AKIA1234567890ABCDEF" not in fw["sanitized_text"]
    assert "ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789" not in fw["sanitized_text"]
    assert "SuperSecretPass98765" not in fw["sanitized_text"]
    assert "<SECRET_" in fw["sanitized_text"]
    assert "strcpy(dst, src)" in fw["sanitized_text"]


def test_selective_rag_skips_when_benign_and_retrieves_when_flagged():
    ensure_seed_advisories()
    skipped = selective_rag_lookup(
        code_slice="int add(int a, int b) { return a + b; }",
        is_flagged=False,
        cwe_hints=[],
        use_ollama=False,
    )
    assert skipped["triggered"] is False
    assert skipped["advisories"] == []

    flagged = selective_rag_lookup(
        code_slice='char buf[8]; strcpy(buf, argv[1]); const char *k = "AKIA1234567890ABCDEF";',
        is_flagged=True,
        cwe_hints=["CWE-120"],
        use_ollama=False,
    )
    assert flagged["triggered"] is True
    assert len(flagged["advisories"]) >= 1
    assert flagged["secrets_masked"] >= 1
    assert flagged["provider"] == "local_bm25"
    store = LocalBM25Store()
    assert len(store.chunks) >= 6


def test_onnx_runtime_loaded_and_matches_pytorch():
    registry.startup()

    gb = GraphBuilder()
    src = "void f(char *s) { char buf[16]; strcpy(buf, s); }"
    g = gb.build_from_source(src, "c")
    assert registry.encoder is not None
    data = registry.encoder.encode(g)

    for mname in ("causalgate", "vulgnn_edge"):
        reg = registry.get_ready_model(mname)
        assert reg.onnx_runner is not None, f"Expected verified ONNX runner for {mname}"
        with torch.inference_mode():
            pt_out = reg.model(data)
        ort_out = reg.onnx_runner.predict(data)
        pt_prob = float(pt_out["probs"].detach().cpu().item())
        ort_prob = float(ort_out["prob"])
        assert abs(pt_prob - ort_prob) < 1e-4


def test_cf_explainer_returns_real_graph_trace():
    if not registry.initialized:
        registry.startup()
    reg = registry.get_ready_model("causalgate")
    assert reg.model is not None and registry.encoder is not None
    gb = GraphBuilder()
    src = (
        "void copy_user(char *in) {\n"
        "  char buf[16];\n"
        "  strcpy(buf, in);\n"
        "}\n"
    )
    g = gb.build_from_source(src, "c")
    data = registry.encoder.encode(g)
    cf = compute_counterfactual_edge_mask(reg.model, g, data, threshold=0.5, max_steps=15)
    assert "original_prob" in cf
    assert "counterfactual_prob" in cf
    assert "minimal_edges" in cf
    assert "source_lines" in cf
    assert isinstance(cf["minimal_edges"], list)


def test_phase1_api_endpoints_audit_firewall_rag_verify_patch():
    vuln_src = (
        "void process(char *user_input) {\n"
        "  char buf[16];\n"
        "  strcpy(buf, user_input);\n"
        "}\n"
    )
    fixed_src = (
        "void process(const char *user_input) {\n"
        "  char buf[16];\n"
        "  if (user_input == NULL) return;\n"
        "  snprintf(buf, sizeof(buf), \"%s\", user_input);\n"
        "}\n"
    )
    with TestClient(app) as client:
        audit_resp = client.post(
            "/api/audit",
            json={
                "source": vuln_src,
                "language": "c",
                "model_name": "causalgate",
                "explanation_method": "counterfactual",
            },
        )
        assert audit_resp.status_code == 200
        body = audit_resp.json()
        assert body["telemetry"]["inference_engine"] == "onnxruntime"
        assert body["telemetry"]["onnx_model_size_mb"] is not None
        assert body["telemetry"]["trust_boundary"] == "on_device"
        assert body["explanation"]["counterfactual"] is not None

        fw_resp = client.post(
            "/api/firewall/preview",
            json={
                "source": 'const char *tok = "ghp_1234567890abcdef1234567890abcdef1234";\n' + vuln_src,
                "suspicious_lines": [4],
                "cwe_hints": ["CWE-120"],
            },
        )
        assert fw_resp.status_code == 200
        fw_json = fw_resp.json()
        assert fw_json["stays_private_locally"]["secret_findings_count"] >= 1
        assert "ghp_1234567890" not in fw_json["travels_to_agent"]["sanitized_slice"]

        vp_resp = client.post(
            "/api/verify-patch",
            json={
                "vulnerable_source": vuln_src,
                "patched_source": fixed_src,
                "language": "c",
                "model_name": "causalgate",
            },
        )
        assert vp_resp.status_code == 200
        vp = vp_resp.json()
        assert "vulnerable_probability" in vp
        assert "patched_probability" in vp
        assert "verified_safe" in vp
