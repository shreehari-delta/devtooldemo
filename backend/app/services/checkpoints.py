"""AES-256-GCM encrypted turn-by-turn source checkpoints tagged Clean or Risk Introduced."""

from __future__ import annotations

import base64
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.security import sha256_text
from backend.app.database import db
from backend.app.services.inference import run_model_on_source


def _load_or_create_key() -> tuple[str, bytes]:
    settings.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    key_file = settings.checkpoints_dir / ".checkpoint.key"
    if key_file.exists():
        raw = base64.b64decode(key_file.read_text(encoding="utf-8").strip())
        if len(raw) == 32:
            return "local-aes256-gcm-v1", raw
    key = os.urandom(32)
    key_file.write_text(base64.b64encode(key).decode("ascii"), encoding="utf-8")
    return "local-aes256-gcm-v1", key


def create_encrypted_checkpoint(
    *,
    source: str,
    language: str = "c",
    label: str = "",
    model_name: str = "causalgate",
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Scan unsaved buffer via ONNX/GNN + pointer analyzer, tag risk, and store AES-GCM encrypted."""
    inf = run_model_on_source(source, language=language, model_name=model_name, alpha=alpha)
    is_clean = inf["verdict"] == "SAFE" and len(inf["static_rule_findings"]) == 0
    risk_tag = "Clean" if is_clean else "Risk Introduced"

    key_id, key_bytes = _load_or_create_key()
    aes = AESGCM(key_bytes)
    nonce = os.urandom(12)
    payload = json.dumps(
        {
            "source": source,
            "language": inf["language"],
            "label": label,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
    ).encode("utf-8")
    ct = aes.encrypt(nonce, payload, associated_data=b"causalgate-checkpoint-v1")

    cp_id = db.insert_checkpoint(
        source_hash=inf["source_hash"],
        language=inf["language"],
        risk_tag=risk_tag,
        label=label or f"Snapshot ({len(source.splitlines())} lines)",
        probability=inf["probability"],
        verdict=inf["verdict"],
        iv_b64=base64.b64encode(nonce).decode("ascii"),
        ciphertext_b64=base64.b64encode(ct).decode("ascii"),
        key_id=key_id,
        metadata={
            "static_findings_count": len(inf["static_rule_findings"]),
            "inference_engine": inf.get("telemetry", {}).get("inference_engine", "pytorch"),
            "line_count": len(source.splitlines()),
        },
    )
    return {
        "checkpoint_id": cp_id,
        "source_hash": sha256_text(source),
        "language": inf["language"],
        "risk_tag": risk_tag,
        "label": label or f"Snapshot ({len(source.splitlines())} lines)",
        "probability": inf["probability"],
        "verdict": inf["verdict"],
        "encrypted": True,
        "cipher": "AES-256-GCM",
        "key_id": key_id,
    }


def list_encrypted_checkpoints(limit: int = 50) -> List[Dict[str, Any]]:
    return db.list_checkpoints(limit=limit)


def restore_encrypted_checkpoint(checkpoint_id: str) -> Dict[str, Any]:
    cp = db.get_checkpoint(checkpoint_id)
    if not cp:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Checkpoint '{checkpoint_id}' not found.",
            stage="checkpoints",
            status_code=404,
        )
    _, key_bytes = _load_or_create_key()
    aes = AESGCM(key_bytes)
    try:
        nonce = base64.b64decode(cp["iv_b64"])
        ct = base64.b64decode(cp["ciphertext_b64"])
        plain = aes.decrypt(nonce, ct, associated_data=b"causalgate-checkpoint-v1")
        obj = json.loads(plain.decode("utf-8"))
    except Exception as exc:
        raise CausalGateError(
            ErrorCode.INTERNAL_ERROR,
            f"Failed to decrypt checkpoint '{checkpoint_id}': {exc}",
            stage="checkpoints",
            status_code=500,
        ) from exc
    return {
        "checkpoint_id": cp["id"],
        "timestamp": cp["timestamp"],
        "risk_tag": cp["risk_tag"],
        "label": cp["label"],
        "probability": cp["probability"],
        "verdict": cp["verdict"],
        "source": obj["source"],
        "language": obj["language"],
    }
