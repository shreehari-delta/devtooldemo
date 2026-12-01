"""Integration tests for FastAPI endpoints, model integrity, history privacy, and CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.database import DatabaseManager
from backend.app.main import app
from backend.app.models.registry import ModelState, registry
from backend.app.models.training import TrainingConfig, train_model
from backend.app.pipeline.feature_encoder import CodeTokenizer, GraphFeatureEncoder
from backend.app.pipeline.graph_builder import GraphBuilder
from backend.app.services.presets import load_presets


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Set up isolated weights, results, DB, and a real trained CausalGate test checkpoint."""
    weights_dir = tmp_path / "weights"
    results_dir = tmp_path / "results"
    weights_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "weights_dir", weights_dir)
    monkeypatch.setattr(settings, "results_dir", results_dir)

    test_db = DatabaseManager(tmp_path / "test.db")
    import backend.app.database as db_mod
    import backend.app.api.history as hist_mod
    import backend.app.api.health as health_mod
    import backend.app.api.experiments as exp_mod
    import backend.app.services.audit_service as audit_mod
    import backend.app.main as main_mod

    monkeypatch.setattr(db_mod, "db", test_db)
    monkeypatch.setattr(hist_mod, "db", test_db)
    monkeypatch.setattr(health_mod, "db", test_db)
    monkeypatch.setattr(exp_mod, "db", test_db)
    monkeypatch.setattr(audit_mod, "db", test_db)
    monkeypatch.setattr(main_mod, "db", test_db)

    tok = CodeTokenizer.load_or_create(
        tokenizer_dir=weights_dir / "tokenizer",
        train_corpus=[p["source"] for p in load_presets()],
        vocab_size=512,
    )
    tok.save(weights_dir / "tokenizer")

    gb = GraphBuilder()
    enc = GraphFeatureEncoder(tok)
    presets = load_presets()
    data_list = [
        enc.encode(
            gb.build_from_source(p["source"], p["language"]),
            label=1 if p["expected_label"] == "VULNERABLE" else 0,
        )
        for p in presets
    ]

    train_model(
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
            training_status="DEMO (5-minute CPU run)",
        ),
        checkpoint_path=weights_dir / "causalgate.pt",
        history_path=results_dir / "training" / "causalgate_history.json",
        register_manifest=True,
    )
    registry.startup()
    return tmp_path, test_db


def test_full_api_lifecycle_and_privacy(isolated_env) -> None:
    presets = load_presets()
    vuln_preset = presets[0]

    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["models_ready"] is True

        r_sys = client.get("/api/system/status")
        assert r_sys.status_code == 200
        assert r_sys.json()["checkpoint_integrity"]["all_verified"] is True

        r_presets = client.get("/api/presets")
        assert r_presets.status_code == 200
        assert len(r_presets.json()["presets"]) == 6

        # Audit without source retention
        r_audit = client.post(
            "/api/audit",
            json={
                "source": vuln_preset["source"],
                "language": "c",
                "model_name": "causalgate",
                "alpha": 0.05,
            },
        )
        assert r_audit.status_code == 200
        body = r_audit.json()
        assert 0.0 <= body["probability"] <= 1.0
        assert body["verdict"] in {"SAFE", "POTENTIALLY_VULNERABLE", "ANALYSIS_INCONCLUSIVE"}
        assert body["graph"]["num_nodes"] > 0
        assert body["explanation"]["available"] is True
        assert len(body["static_rule_findings"]) >= 1
        audit_id = body["audit_id"]

        # History must NOT store full source by default
        r_hist = client.get("/api/history")
        assert r_hist.status_code == 200
        rec = r_hist.json()["records"][0]
        assert rec["retained_source"] is None
        assert rec["has_retained_source"] == 0

        # Delete history record
        r_del = client.delete(f"/api/history/{audit_id}")
        assert r_del.status_code == 200

        # Stress test
        r_stress = client.post(
            "/api/stress-test",
            json={
                "source": vuln_preset["source"],
                "transform_name": "rename_local_vars",
                "language": "c",
                "model_name": "causalgate",
            },
        )
        assert r_stress.status_code == 200
        assert r_stress.json()["validation_status"] in {"VALIDATED_AST", "VALIDATED_COMPILER"}

        # Patch flip
        r_patch = client.post(
            "/api/patchflip",
            json={
                "vulnerable_source": vuln_preset["source"],
                "fixed_source": vuln_preset["fixed_source"],
                "language": "c",
                "model_name": "causalgate",
            },
        )
        assert r_patch.status_code == 200
        assert len(r_patch.json()["changed_lines"]["vulnerable_changed_lines"]) >= 1

        # Red team bounded search
        r_rt = client.post(
            "/api/redteam",
            json={
                "source": vuln_preset["source"],
                "language": "c",
                "model_name": "causalgate",
                "max_depth": 2,
                "max_attempts": 10,
            },
        )
        assert r_rt.status_code == 200
        assert r_rt.json()["metric_name"] == "Benign-Transformation Verdict-Flip Rate"

        # Threshold fallback when uncalibrated
        r_thresh = client.get("/api/threshold", params={"model_name": "causalgate", "alpha": 0.05})
        assert r_thresh.status_code == 200

        # CPU benchmark experiment endpoint
        r_exp = client.post(
            "/api/experiments/run",
            json={"experiment_type": "cpu_benchmark", "model_name": "causalgate", "target_functions": 10, "warmup_runs": 2},
        )
        assert r_exp.status_code == 200
        assert r_exp.json()["status"] == "COMPLETED"

        # Invalid/oversized/unavailable errors
        r_empty = client.post("/api/audit", json={"source": "", "language": "c"})
        assert r_empty.status_code == 422

        r_big = client.post("/api/audit", json={"source": "int a=1;\n" * 10000, "language": "c"})
        assert r_big.status_code == 413

        r_missing_model = client.post("/api/audit", json={"source": "int f() { return 0; }", "language": "c", "model_name": "bow_mlp"})
        assert r_missing_model.status_code == 503


def test_tampered_checkpoint_rejected_by_integrity(isolated_env) -> None:
    tmp_path, _ = isolated_env
    ckpt = tmp_path / "weights" / "causalgate.pt"
    with ckpt.open("ab") as f:
        f.write(b"TAMPERED_BYTES")
    registry.startup()
    assert registry.models["causalgate"].state == ModelState.FAILED
    assert "Integrity check failed" in (registry.models["causalgate"].error_message or "")


def test_cli_file_audit(isolated_env, tmp_path: Path) -> None:
    from backend.app.cli import main as cli_main

    c_file = tmp_path / "sample.c"
    c_file.write_text("void f(char *s) { char b[8]; strcpy(b, s); }", encoding="utf-8")
    rc = cli_main(["audit", "--file", str(c_file), "--model", "causalgate"])
    assert rc == 0
