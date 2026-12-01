"""Health, system status, models, and dataset status endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter

from backend.app.config import settings
from backend.app.core.integrity import verify_all_artifacts
from backend.app.core.monitoring import get_system_resources
from backend.app.database import db
from backend.app.models.registry import registry
from backend.app.pipeline.graph_builder import parse_source_tree

router = APIRouter(prefix="/api", tags=["system"])


def _read_json_if_exists(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/health")
def get_health() -> Dict[str, Any]:
    if not registry.initialized:
        registry.startup()
    active = registry.preferred_active_model()
    db_health = db.check_health()
    return {
        "status": "ok" if db_health.get("ok") else "degraded",
        "version": settings.app_version,
        "active_model": active,
        "models_ready": active is not None,
        "database_ok": db_health.get("ok", False),
        "mandatory_warning": settings.mandatory_warning,
    }


@router.get("/system/status")
def get_system_status() -> Dict[str, Any]:
    if not registry.initialized:
        registry.startup()
    parser_ok = True
    parser_msg = "Tree-sitter C/C++ operational"
    try:
        t, _, _ = parse_source_tree("int main(void) { return 0; }", "c")
        if t.root_node.has_error:
            parser_ok = False
            parser_msg = "Tree-sitter probe reported unexpected error"
    except Exception as exc:
        parser_ok = False
        parser_msg = str(exc)

    integrity = verify_all_artifacts()
    db_health = db.check_health()
    audit_stats = db.get_audit_stats()
    dataset_status = get_dataset_status()

    from backend.app.api.experiments import _EXP_LOCK

    return {
        "backend_status": "READY",
        "app_version": settings.app_version,
        "mandatory_warning": settings.mandatory_warning,
        "parser": {"ok": parser_ok, "message": parser_msg},
        "model_registry": {
            "initialized": registry.initialized,
            "active_model": registry.preferred_active_model(),
            "models": registry.summary_list(),
        },
        "checkpoint_integrity": integrity,
        "database": db_health,
        "audit_stats": audit_stats,
        "background_job_running": _EXP_LOCK.locked(),
        "dataset": dataset_status,
        "resources": get_system_resources(),
    }


@router.get("/models")
def list_models() -> Dict[str, Any]:
    models = registry.summary_list()
    training_histories: Dict[str, Any] = {}
    for m in models:
        hist_path = settings.results_dir / "training" / f"{m['name']}_history.json"
        hist = _read_json_if_exists(hist_path)
        if hist is not None:
            training_histories[m["name"]] = hist
    return {
        "active_model": registry.preferred_active_model(),
        "tokenizer": {
            "source_name": registry.tokenizer.source_name if registry.tokenizer else None,
            "vocab_size": registry.tokenizer.vocab_size if registry.tokenizer else 0,
        },
        "models": models,
        "training_histories": training_histories,
    }


@router.get("/dataset/status")
def get_dataset_status() -> Dict[str, Any]:
    quality = _read_json_if_exists(settings.data_dir / "processed" / "data_quality_report.json")
    split_manifest = _read_json_if_exists(settings.data_dir / "splits" / "split_manifest.json")
    if split_manifest and "records" in split_manifest:
        # Omit large per-record array from status summary endpoint
        split_summary = {k: v for k, v in split_manifest.items() if k != "records"}
    else:
        split_summary = split_manifest
    return {
        "processed_available": quality is not None,
        "splits_available": split_summary is not None,
        "quality_report": quality,
        "split_summary": split_summary,
    }
