"""Metrics and bounded experiment execution endpoints."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Depends

from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.database import db
from backend.app.dependencies import get_request_id
from backend.app.pipeline.splitting import load_split
from backend.app.schemas import ExperimentRunRequest
from backend.app.services.benchmarking import benchmark_model_cpu
from backend.app.services.calibration import calibrate_model_scores
from backend.app.services.inference import run_model_on_source
from backend.app.services.presets import load_presets

router = APIRouter(prefix="/api", tags=["experiments"])

_EXP_LOCK = threading.Lock()


def _load_dir_jsons(directory: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not directory.exists():
        return out
    for p in sorted(directory.glob("*.json")):
        try:
            out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
    return out


@router.get("/metrics")
def get_metrics() -> Dict[str, Any]:
    """Return actual saved evaluation, ablation, robustness, calibration, and benchmark JSONs."""
    return {
        "evaluation": _load_dir_jsons(settings.results_dir / "evaluation"),
        "training": _load_dir_jsons(settings.results_dir / "training"),
        "robustness": _load_dir_jsons(settings.results_dir / "robustness"),
        "explanations": _load_dir_jsons(settings.results_dir / "explanations"),
        "calibration": _load_dir_jsons(settings.results_dir / "calibration"),
        "benchmarks": _load_dir_jsons(settings.results_dir / "benchmarks"),
        "recent_experiments": db.list_experiments(limit=25),
    }


@router.post("/experiments/run")
def run_experiment(
    req: ExperimentRunRequest,
    request_id: str = Depends(get_request_id),
) -> Dict[str, Any]:
    """Run a permitted, resource-bounded experiment without concurrent job collisions."""
    if not _EXP_LOCK.acquire(blocking=False):
        raise CausalGateError(
            ErrorCode.RESOURCE_LIMIT_ERROR,
            "Another experiment job is currently running; please wait for completion.",
            stage="experiment_runner",
            status_code=429,
        )
    try:
        if req.experiment_type == "cpu_benchmark":
            sources = [p["source"] for p in load_presets() if p.get("source")]
            res = benchmark_model_cpu(
                sources,
                model_name=req.model_name,
                threads_list=(1, 4),
                warmup_runs=req.warmup_runs,
                target_functions=req.target_functions,
                include_int8=True,
            )
            ref = f"results/benchmarks/cpu_benchmark_{req.model_name}.json"
            exp_id = db.insert_experiment(
                experiment_type=req.experiment_type,
                model=req.model_name,
                configuration=req.model_dump(),
                status="COMPLETED",
                result_file_ref=ref,
            )
            return {
                "request_id": request_id,
                "experiment_id": exp_id,
                "status": "COMPLETED",
                "result_file_ref": ref,
                "result": res,
            }

        if req.experiment_type == "calibrate":
            cal_recs = [r for r in load_split("calibration") if r.label == 0][:200]
            if not cal_recs:
                raise CausalGateError(
                    ErrorCode.CALIBRATION_ERROR,
                    "No safe records found in data/splits/calibration.jsonl; prepare dataset splits first.",
                    stage="experiment_runner",
                    status_code=400,
                )
            seen_safe = [r for r in load_split("test_seen") if r.label == 0][:200]
            unseen_safe = [r for r in load_split("test_unseen") if r.label == 0][:200]

            cal_scores = [
                run_model_on_source(r.cleaned_code, language=r.language, model_name=req.model_name)["probability"]
                for r in cal_recs
            ]
            seen_scores = [
                run_model_on_source(r.cleaned_code, language=r.language, model_name=req.model_name)["probability"]
                for r in seen_safe
            ]
            unseen_scores = [
                run_model_on_source(r.cleaned_code, language=r.language, model_name=req.model_name)["probability"]
                for r in unseen_safe
            ]
            res = calibrate_model_scores(
                req.model_name,
                cal_scores,
                seen_test_safe_scores=seen_scores,
                unseen_test_safe_scores=unseen_scores,
            )
            ref = f"results/calibration/conformal_{req.model_name}.json"
            exp_id = db.insert_experiment(
                experiment_type=req.experiment_type,
                model=req.model_name,
                configuration=req.model_dump(),
                status="COMPLETED",
                result_file_ref=ref,
            )
            return {
                "request_id": request_id,
                "experiment_id": exp_id,
                "status": "COMPLETED",
                "result_file_ref": ref,
                "result": res,
            }

        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Unsupported experiment_type '{req.experiment_type}'.",
            stage="experiment_runner",
            status_code=422,
        )
    finally:
        _EXP_LOCK.release()
