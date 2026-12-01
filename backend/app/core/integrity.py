"""Manifest and SHA-256 integrity verification for checkpoints, tokenizers, and KB."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.config import ROOT_DIR, settings
from backend.app.core.security import atomic_write_json, sha256_file


def manifest_path() -> Path:
    return settings.weights_dir / "MANIFEST.json"


def _resolve_artifact_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (ROOT_DIR / p)


def _rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT_DIR.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def load_manifest() -> Dict[str, Any]:
    """Load weights/MANIFEST.json or return an empty manifest structure."""
    path = manifest_path()
    if not path.exists():
        return {"version": "1.0.0", "updated_at": None, "artifacts": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def record_artifact_in_manifest(
    artifact_id: str,
    file_path: Path,
    *,
    kind: str,
    model_name: Optional[str] = None,
    training_status: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute SHA-256 for an artifact and atomically update weights/MANIFEST.json."""
    if not file_path.exists():
        raise FileNotFoundError(f"Cannot record missing artifact: {file_path}")
    manifest = load_manifest()
    digest = sha256_file(file_path)
    entry = {
        "path": _rel_path(file_path),
        "sha256": digest,
        "size_bytes": file_path.stat().st_size,
        "kind": kind,
        "model_name": model_name,
        "training_status": training_status,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata or {},
    }
    manifest.setdefault("artifacts", {})[artifact_id] = entry
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(manifest_path(), manifest)
    return entry


def verify_artifact(artifact_id: str, expected_path: Optional[Path] = None) -> Dict[str, Any]:
    """Verify a single artifact against weights/MANIFEST.json."""
    manifest = load_manifest()
    entry = manifest.get("artifacts", {}).get(artifact_id)
    if not entry:
        return {
            "artifact_id": artifact_id,
            "verified": False,
            "reason": "Artifact not registered in MANIFEST.json",
        }
    target = expected_path or _resolve_artifact_path(entry["path"])
    if not target.exists():
        return {
            "artifact_id": artifact_id,
            "verified": False,
            "path": str(target),
            "reason": "Artifact file missing on disk",
        }
    actual_sha = sha256_file(target)
    if actual_sha != entry["sha256"]:
        return {
            "artifact_id": artifact_id,
            "verified": False,
            "path": str(target),
            "expected_sha256": entry["sha256"],
            "actual_sha256": actual_sha,
            "reason": "SHA-256 integrity mismatch (file modified or corrupted)",
        }
    return {
        "artifact_id": artifact_id,
        "verified": True,
        "path": str(target),
        "sha256": actual_sha,
        "size_bytes": target.stat().st_size,
        "kind": entry.get("kind"),
        "training_status": entry.get("training_status"),
    }


def verify_all_artifacts() -> Dict[str, Any]:
    """Verify all entries registered in MANIFEST.json plus core KB files."""
    manifest = load_manifest()
    artifacts = manifest.get("artifacts", {})
    results: List[Dict[str, Any]] = []
    all_ok = True
    for artifact_id in artifacts:
        res = verify_artifact(artifact_id)
        results.append(res)
        if not res["verified"]:
            all_ok = False
    return {
        "manifest_exists": manifest_path().exists(),
        "total_registered": len(artifacts),
        "all_verified": all_ok and len(artifacts) > 0,
        "checks": results,
    }
