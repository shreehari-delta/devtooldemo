"""Central Model Registry with SHA-256 manifest integrity verification and self-tests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.integrity import load_manifest, verify_artifact
from backend.app.core.logging import get_logger
from backend.app.models.bow_model import BoWMLP
from backend.app.models.causalgate import CausalGateModel
from backend.app.models.common import count_parameters
from backend.app.models.gcn_model import GCNBaseline
from backend.app.models.onnx_runner import ONNXGraphRunner
from backend.app.models.vulgnn_edge import VulGNNEdge
from backend.app.pipeline.feature_encoder import CodeTokenizer, GraphFeatureEncoder
from backend.app.pipeline.graph_builder import GraphBuilder

logger = get_logger("causalgate.registry")

# Lazy-load torch to avoid blocking server startup on slow Python 3.14 imports
_torch = None
_nn = None

def _get_torch():
    global _torch, _nn
    if _torch is None:
        import torch
        import torch.nn as nn
        _torch = torch
        _nn = nn
    return _torch, _nn

SUPPORTED_MODELS = ("causalgate", "vulgnn_edge", "gcn", "bow_mlp")


class ModelState(str, Enum):
    NOT_AVAILABLE = "NOT_AVAILABLE"
    LOADING = "LOADING"
    READY = "READY"
    DEMO = "DEMO"
    FAILED = "FAILED"


@dataclass
class RegisteredModel:
    name: str
    state: ModelState = ModelState.NOT_AVAILABLE
    training_status: str = "Not available"
    model: Optional[Any] = None
    checkpoint_path: Optional[Path] = None
    checkpoint_sha256: Optional[str] = None
    checkpoint_size_bytes: int = 0
    parameter_count: int = 0
    dataset_version: str = "unknown"
    config: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None
    self_test_passed: bool = False
    onnx_runner: Optional[ONNXGraphRunner] = None
    onnx_path: Optional[Path] = None
    onnx_size_mb: Optional[float] = None


def build_model_instance(model_name: str, config: Dict[str, Any]) -> Any:
    vocab_size = int(config["vocab_size"])
    embed_dim = int(config.get("embed_dim", settings.embed_dim))
    hidden_dim = int(config.get("hidden_dim", settings.hidden_dim))
    num_layers = int(config.get("num_layers", settings.num_gnn_layers))
    dropout = float(config.get("dropout", settings.dropout))
    pad_id = int(config.get("pad_id", 0))

    if model_name == "bow_mlp":
        return BoWMLP(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            pad_id=pad_id,
        )
    if model_name == "gcn":
        return GCNBaseline(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=min(num_layers, 3),
            dropout=dropout,
            pad_id=pad_id,
        )
    if model_name == "vulgnn_edge":
        return VulGNNEdge(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            edge_dim=int(config.get("edge_dim", 32)),
            num_layers=num_layers,
            dropout=dropout,
            pad_id=pad_id,
            attention_type=str(config.get("attention_type", "additive")),
        )
    if model_name == "causalgate":
        return CausalGateModel(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            edge_dim=int(config.get("edge_dim", 32)),
            num_layers=num_layers,
            dropout=dropout,
            pad_id=pad_id,
            disable_causal_attention=bool(config.get("disable_causal_attention", False)),
            use_kb_features=bool(config.get("use_kb_features", True)),
            attention_type=str(config.get("attention_type", "additive")),
        )
    raise CausalGateError(
        ErrorCode.MODEL_LOAD_ERROR,
        f"Unknown model architecture '{model_name}'.",
        stage="model_registry",
        recoverable=False,
    )


class ModelRegistry:
    """Centralized startup loader, integrity verifier, and model provider."""

    def __init__(self) -> None:
        self.device: Any = None  # set lazily when torch loads
        self.tokenizer: Optional[CodeTokenizer] = None
        self.encoder: Optional[GraphFeatureEncoder] = None
        self.graph_builder = GraphBuilder()
        self.models: Dict[str, RegisteredModel] = {
            name: RegisteredModel(name=name) for name in SUPPORTED_MODELS
        }
        self.integrity_report: Dict[str, Any] = {}
        self.initialized = False

    def startup(self) -> None:
        """Load tokenizer, verify MANIFEST.json, load checkpoints, and run self-tests."""
        torch, nn = _get_torch()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {name: RegisteredModel(name=name) for name in SUPPORTED_MODELS}
        manifest = load_manifest()
        artifacts = manifest.get("artifacts", {})

        # 1. Verify and load tokenizer
        try:
            if "tokenizer" in artifacts:
                tok_check = verify_artifact("tokenizer")
                if not tok_check["verified"]:
                    raise CausalGateError(
                        ErrorCode.MODEL_LOAD_ERROR,
                        f"Tokenizer integrity check failed: {tok_check.get('reason')}",
                        stage="startup_integrity",
                        recoverable=False,
                    )
            self.tokenizer = CodeTokenizer.load_or_create(allow_hf_download=False)
            self.encoder = GraphFeatureEncoder(self.tokenizer)
        except Exception as exc:
            logger.error("Tokenizer load failed", extra={"extra_fields": {"error": str(exc)}})
            for reg in self.models.values():
                reg.state = ModelState.FAILED
                reg.error_message = f"Tokenizer failure: {exc}"
            self.initialized = True
            return

        # 2. Load each registered model checkpoint
        for model_name in SUPPORTED_MODELS:
            self._load_single_model(model_name, artifacts)

        self.initialized = True

    def _load_single_model(self, model_name: str, artifacts: Dict[str, Any]) -> None:
        reg = self.models[model_name]
        artifact_key = f"model_{model_name}"
        ckpt_path = settings.weights_dir / f"{model_name}.pt"

        if artifact_key not in artifacts and not ckpt_path.exists():
            reg.state = ModelState.NOT_AVAILABLE
            reg.training_status = "Not available"
            reg.error_message = f"No trained checkpoint found at {ckpt_path.name}"
            return

        reg.state = ModelState.LOADING

        if artifact_key in artifacts:
            check = verify_artifact(artifact_key)
            if not check["verified"]:
                reg.state = ModelState.FAILED
                reg.training_status = "Failed"
                reg.error_message = f"Integrity check failed: {check.get('reason')}"
                return
            ckpt_path = Path(check["path"])
            reg.checkpoint_sha256 = check.get("sha256")
            reg.checkpoint_size_bytes = int(check.get("size_bytes", 0))
        else:
            reg.state = ModelState.FAILED
            reg.training_status = "Failed"
            reg.error_message = (
                f"Checkpoint {ckpt_path.name} exists on disk but is missing from weights/MANIFEST.json; "
                "refusing unverified checkpoint."
            )
            return

        try:
            torch, nn = _get_torch()
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            cfg = payload["model_config"]
            state_dict = payload["state_dict"]
            t_status = str(payload.get("training_status", "Fully trained"))
            ds_version = str(payload.get("dataset_version", "unknown"))

            model = build_model_instance(model_name, cfg)
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            model.eval()

            self._run_self_test(model)

            params = count_parameters(model)
            reg.model = model
            reg.checkpoint_path = ckpt_path
            reg.config = cfg
            reg.parameter_count = params["total_parameters"]
            reg.training_status = t_status
            reg.dataset_version = ds_version
            reg.self_test_passed = True
            if "DEMO" in t_status.upper():
                reg.state = ModelState.DEMO
            else:
                reg.state = ModelState.READY
            reg.error_message = None

            # Optional verified ONNX Runtime accelerator for CPU edge inference
            reg.onnx_runner = None
            reg.onnx_path = None
            reg.onnx_size_mb = None
            onnx_key = f"onnx_{model_name}"
            if settings.onnx_enabled and onnx_key in artifacts:
                try:
                    ocheck = verify_artifact(onnx_key)
                    if ocheck["verified"]:
                        opath = Path(ocheck["path"])
                        reg.onnx_runner = ONNXGraphRunner(opath)
                        reg.onnx_path = opath
                        reg.onnx_size_mb = round(float(opath.stat().st_size) / (1024.0 * 1024.0), 3)
                except Exception as exc:
                    logger.warning(
                        "ONNX artifact skipped; using PyTorch runtime",
                        extra={"extra_fields": {"model": model_name, "error": str(exc)}},
                    )
        except Exception as exc:
            reg.model = None
            reg.state = ModelState.FAILED
            reg.training_status = "Failed"
            reg.self_test_passed = False
            reg.error_message = f"Checkpoint load/self-test failed: {exc}"
            logger.error(
                "Model load failed",
                extra={"extra_fields": {"model": model_name, "error": str(exc)}},
            )

    def _run_self_test(self, model: Any) -> None:
        torch, _ = _get_torch()
        if self.encoder is None:
            raise RuntimeError("Feature encoder not initialized")
        probe_src = "int probe(char *s) { char b[8]; strcpy(b, s); return 0; }"
        graph = self.graph_builder.build_from_source(probe_src, language="c")
        data = self.encoder.encode(graph).to(self.device)
        with torch.inference_mode():
            out = model(data)
        prob = float(out["probs"].item())
        if not (0.0 <= prob <= 1.0) or torch.isnan(out["logits"]).any():
            raise RuntimeError(f"Self-test produced invalid probability/logit: {prob}")

    def get_ready_model(self, model_name: str) -> RegisteredModel:
        if not self.initialized:
            self.startup()
        if model_name not in self.models:
            raise CausalGateError(
                ErrorCode.VALIDATION_ERROR,
                f"Unsupported model '{model_name}'. Choose from: {', '.join(SUPPORTED_MODELS)}.",
                stage="model_lookup",
                status_code=422,
            )
        reg = self.models[model_name]
        if reg.state not in (ModelState.READY, ModelState.DEMO) or reg.model is None:
            raise CausalGateError(
                ErrorCode.MODEL_LOAD_ERROR,
                f"Model '{model_name}' is not available (state={reg.state.value}): {reg.error_message}",
                stage="model_lookup",
                status_code=503,
                details={"model": model_name, "state": reg.state.value},
            )
        return reg

    def preferred_active_model(self) -> Optional[str]:
        if not self.initialized:
            self.startup()
        for name in SUPPORTED_MODELS:
            if self.models[name].state in (ModelState.READY, ModelState.DEMO):
                return name
        return None

    def summary_list(self) -> List[Dict[str, Any]]:
        if not self.initialized:
            self.startup()
        out: List[Dict[str, Any]] = []
        for name in SUPPORTED_MODELS:
            r = self.models[name]
            out.append(
                {
                    "name": r.name,
                    "state": r.state.value,
                    "training_status": r.training_status,
                    "parameter_count": r.parameter_count,
                    "checkpoint_size_bytes": r.checkpoint_size_bytes,
                    "checkpoint_sha256": r.checkpoint_sha256,
                    "dataset_version": r.dataset_version,
                    "self_test_passed": r.self_test_passed,
                    "onnx_available": r.onnx_runner is not None,
                    "onnx_size_mb": r.onnx_size_mb,
                    "error_message": r.error_message,
                    "config": r.config,
                }
            )
        return out


registry = ModelRegistry()
