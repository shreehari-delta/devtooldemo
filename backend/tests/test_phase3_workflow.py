"""Phase 3 & 4 tests: AES-GCM Checkpoints, 2-Agent Safe Patch Gate, Replay Cards, CVE Normalizer, and MCP tools."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.mcp_server import get_causal_trace, scan_function, verify_patch as mcp_verify_patch
from backend.app.services.replay_card import encrypt_replay_bundle


def test_encrypted_checkpoints_propose_gate_and_replay_card():
    vuln = (
        "#include <string.h>\n"
        "void copy_user(const char *user_in) {\n"
        "    char buf[16];\n"
        "    strcpy(buf, user_in);\n"
        "}\n"
    )
    with TestClient(app) as client:
        # 1. Create & decrypt AES-GCM checkpoint
        cp_resp = client.post(
            "/api/checkpoints",
            json={"source": vuln, "language": "c", "label": "Before fix", "model_name": "causalgate"},
        )
        assert cp_resp.status_code == 200
        cp = cp_resp.json()
        assert cp["encrypted"] is True
        assert cp["cipher"] == "AES-256-GCM"
        assert cp["risk_tag"] in ("Clean", "Risk Introduced")

        restored = client.post(f"/api/checkpoints/{cp['checkpoint_id']}/restore")
        assert restored.status_code == 200
        assert restored.json()["source"] == vuln

        # 2. Propose 2-agent Defender vs Attacker patch review
        prop_resp = client.post(
            "/api/review/propose",
            json={"source": vuln, "language": "c", "model_name": "causalgate", "strategy": "defensive"},
        )
        assert prop_resp.status_code == 200
        prop = prop_resp.json()
        assert "snprintf(" in prop["patched_source"]
        assert len(prop["redline_diff"]) > 0
        assert prop["defender"]["agent"] == "Defender Patch Proposer"
        assert prop["attacker"]["agent"] == "Attacker / Edge-Case Tester"

        # 3. Mobile approval session GET omits token_sha256
        get_app = client.get(f"/api/approvals/{prop['approval_id']}")
        assert get_app.status_code == 200
        assert "token_sha256" not in get_app.json()

        # 4. Invalid token is rejected
        bad_commit = client.post(
            f"/api/approvals/{prop['approval_id']}/commit",
            json={"decision": "approve", "approval_token": "wrong-token", "manual_override": True},
        )
        assert bad_commit.status_code == 403

        # 5. Valid token + override approves cleanly and saves pre-commit backup checkpoint
        ok_commit = client.post(
            f"/api/approvals/{prop['approval_id']}/commit",
            json={"decision": "approve", "approval_token": prop["approval_token"], "manual_override": True},
        )
        assert ok_commit.status_code == 200
        assert ok_commit.json()["status"] == "APPROVED"

        # 6. Export PR Security Replay Card + encrypted bundle
        rc_resp = client.get(f"/api/approvals/{prop['approval_id']}/replay-card?encrypt=true")
        assert rc_resp.status_code == 200
        rc = rc_resp.json()
        assert "CausalGate PR Security Replay Card" in rc["markdown"]
        assert "<html" in rc["html"].lower()
        assert rc["encrypted_bundle"]["cipher"] == "AES-256-GCM"


def test_cve_normalizer_and_mcp_tools(tmp_path):
    with TestClient(app) as client:
        norm = client.post(
            "/api/advisories/normalize",
            json={
                "payload": {
                    "id": "CVE-2099-0001",
                    "summary": "Stack buffer overflow via strcpy",
                    "cwe_ids": ["CWE-120"],
                    "details": "Copies untrusted token AKIA1234567890ABCDEF without bounds.",
                    "remediation": "Use snprintf with explicit sizeof(buf).",
                }
            },
        )
        assert norm.status_code == 200
        njson = norm.json()
        assert "AKIA1234567890ABCDEF" not in njson["markdown"]
        assert "<SECRET_" in njson["markdown"]

    src = "void f(char *s) { char b[12]; strcpy(b, s); }"
    fixed = 'void f(const char *s) { char b[12]; if (s) snprintf(b, sizeof(b), "%s", s); }'
    s_out = scan_function(src)
    assert s_out["trust_boundary"] == "on_device"
    c_out = get_causal_trace(src)
    assert "counterfactual" in c_out
    v_out = mcp_verify_patch(src, fixed)
    assert "verified_safe" in v_out
    bundle = encrypt_replay_bundle("test")
    assert bundle["cipher"] == "AES-256-GCM"
