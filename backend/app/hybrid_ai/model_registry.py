"""Central LLM Model Registry, host memory advisor, and live inference verification."""

from __future__ import annotations

import psutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from backend.app.database import db


class LLMCapability(str, Enum):
    CODE_GENERATION = "code_generation"
    CODE_EXPLANATION = "code_explanation"
    DEBUGGING = "debugging"
    VULNERABILITY_DETECTION = "vulnerability_detection"
    CODE_OPTIMIZATION = "code_optimization"
    ARCHITECTURE_PLANNING = "architecture_planning"
    MULTI_FILE_GENERATION = "multi_file_generation"
    TEST_GENERATION = "test_generation"
    INDEPENDENT_REVIEW = "independent_review"


class VerificationState(str, Enum):
    NOT_CONFIGURED = "Not configured"
    PROVIDER_UNAVAILABLE = "Provider unavailable"
    MODEL_UNAVAILABLE = "Model unavailable"
    CONNECTED = "Connected"
    INFERENCE_SUCCESS = "Inference successful"
    INFERENCE_FAILED = "Inference failed"


ALL_CODE_CAPABILITIES = [
    LLMCapability.CODE_GENERATION.value,
    LLMCapability.CODE_EXPLANATION.value,
    LLMCapability.DEBUGGING.value,
    LLMCapability.VULNERABILITY_DETECTION.value,
    LLMCapability.CODE_OPTIMIZATION.value,
    LLMCapability.TEST_GENERATION.value,
]

FULL_PLATFORM_CAPABILITIES = ALL_CODE_CAPABILITIES + [
    LLMCapability.ARCHITECTURE_PLANNING.value,
    LLMCapability.MULTI_FILE_GENERATION.value,
    LLMCapability.INDEPENDENT_REVIEW.value,
]


@dataclass
class RegisteredLLM:
    provider: str
    model_id: str
    family: str
    capabilities: List[str]
    context_window: int
    max_output_tokens: int
    is_local: bool
    cost_per_1k_input_usd: float = 0.0
    cost_per_1k_output_usd: float = 0.0
    min_ram_gb: float = 0.0
    available: bool = False
    verification_state: str = VerificationState.NOT_CONFIGURED.value
    privacy_restriction: str = "local_private"
    last_latency_ms: Optional[float] = None
    last_usage: Dict[str, Any] = field(default_factory=dict)
    last_verified_at: Optional[str] = None
    last_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _seed_catalog() -> List[RegisteredLLM]:
    return [
        RegisteredLLM(
            provider="ollama",
            model_id="qwen2.5-coder:7b",
            family="Qwen2.5-Coder",
            capabilities=list(FULL_PLATFORM_CAPABILITIES),
            context_window=32768,
            max_output_tokens=4096,
            is_local=True,
            min_ram_gb=5.5,
            privacy_restriction="on_device_zero_egress",
        ),
        RegisteredLLM(
            provider="ollama",
            model_id="qwen2.5-coder:3b",
            family="Qwen2.5-Coder",
            capabilities=list(ALL_CODE_CAPABILITIES) + [LLMCapability.INDEPENDENT_REVIEW.value],
            context_window=32768,
            max_output_tokens=4096,
            is_local=True,
            min_ram_gb=2.8,
            privacy_restriction="on_device_zero_egress",
        ),
        RegisteredLLM(
            provider="ollama",
            model_id="qwen2.5-coder:1.5b",
            family="Qwen2.5-Coder",
            capabilities=list(ALL_CODE_CAPABILITIES),
            context_window=32768,
            max_output_tokens=2048,
            is_local=True,
            min_ram_gb=1.6,
            privacy_restriction="on_device_zero_egress",
        ),
        RegisteredLLM(
            provider="openai",
            model_id="gpt-4o-mini",
            family="GPT-4o",
            capabilities=list(FULL_PLATFORM_CAPABILITIES),
            context_window=128000,
            max_output_tokens=16384,
            is_local=False,
            cost_per_1k_input_usd=0.00015,
            cost_per_1k_output_usd=0.0006,
            privacy_restriction="requires_redacted_cloud_or_allow_cloud",
        ),
        RegisteredLLM(
            provider="openai",
            model_id="gpt-4o",
            family="GPT-4o",
            capabilities=list(FULL_PLATFORM_CAPABILITIES),
            context_window=128000,
            max_output_tokens=16384,
            is_local=False,
            cost_per_1k_input_usd=0.0025,
            cost_per_1k_output_usd=0.01,
            privacy_restriction="requires_redacted_cloud_or_allow_cloud",
        ),
        RegisteredLLM(
            provider="gemini",
            model_id="gemini-2.5-flash",
            family="Gemini 2.5",
            capabilities=list(FULL_PLATFORM_CAPABILITIES),
            context_window=1048576,
            max_output_tokens=8192,
            is_local=False,
            cost_per_1k_input_usd=0.00015,
            cost_per_1k_output_usd=0.0006,
            privacy_restriction="requires_redacted_cloud_or_allow_cloud",
        ),
        RegisteredLLM(
            provider="gemini",
            model_id="gemini-2.5-pro",
            family="Gemini 2.5",
            capabilities=list(FULL_PLATFORM_CAPABILITIES),
            context_window=1048576,
            max_output_tokens=8192,
            is_local=False,
            cost_per_1k_input_usd=0.00125,
            cost_per_1k_output_usd=0.005,
            privacy_restriction="requires_redacted_cloud_or_allow_cloud",
        ),
        RegisteredLLM(
            provider="anthropic",
            model_id="claude-3-5-sonnet-latest",
            family="Claude 3.5",
            capabilities=list(FULL_PLATFORM_CAPABILITIES),
            context_window=200000,
            max_output_tokens=8192,
            is_local=False,
            cost_per_1k_input_usd=0.003,
            cost_per_1k_output_usd=0.015,
            privacy_restriction="requires_redacted_cloud_or_allow_cloud",
        ),
        RegisteredLLM(
            provider="anthropic",
            model_id="claude-3-5-haiku-latest",
            family="Claude 3.5",
            capabilities=list(ALL_CODE_CAPABILITIES) + [LLMCapability.INDEPENDENT_REVIEW.value],
            context_window=200000,
            max_output_tokens=8192,
            is_local=False,
            cost_per_1k_input_usd=0.0008,
            cost_per_1k_output_usd=0.004,
            privacy_restriction="requires_redacted_cloud_or_allow_cloud",
        ),
    ]


def recommend_ollama_model() -> Dict[str, Any]:
    """Inspect host physical & available RAM and recommend a safe local Qwen coder size."""
    mem = psutil.virtual_memory()
    total_gb = round(mem.total / (1024 ** 3), 2)
    avail_gb = round(mem.available / (1024 ** 3), 2)
    if avail_gb >= 6.0:
        rec = "qwen2.5-coder:7b"
        fits_7b = True
        note = f"Available RAM ({avail_gb} GB of {total_gb} GB) can host qwen2.5-coder:7b (~4.7 GB Q4)."
    elif avail_gb >= 3.2:
        rec = "qwen2.5-coder:3b"
        fits_7b = False
        note = (
            f"Available RAM is {avail_gb} GB (total {total_gb} GB); qwen2.5-coder:7b risks swapping/OOM. "
            "Recommended smaller model: qwen2.5-coder:3b (or qwen2.5-coder:1.5b for tighter headroom)."
        )
    else:
        rec = "qwen2.5-coder:1.5b"
        fits_7b = False
        note = (
            f"Available RAM is constrained ({avail_gb} GB free of {total_gb} GB); "
            "recommended lightweight model: qwen2.5-coder:1.5b."
        )
    return {
        "total_ram_gb": total_gb,
        "available_ram_gb": avail_gb,
        "fits_7b": fits_7b,
        "recommended_model": rec,
        "note": note,
    }


class CentralLLMRegistry:
    """Central catalog, live availability tracker, and inference verification store."""

    def __init__(self) -> None:
        self._records: Dict[tuple[str, str], RegisteredLLM] = {
            (m.provider, m.model_id): m for m in _seed_catalog()
        }
        self._loaded_verifications = False

    def _load_saved_verifications(self) -> Dict[str, Dict[str, Any]]:
        try:
            saved = db.get_ai_config("inference_verifications")
            return saved if isinstance(saved, dict) else {}
        except Exception:
            return {}

    def record_verification(
        self,
        *,
        provider: str,
        model_id: str,
        state: VerificationState,
        latency_ms: Optional[float] = None,
        usage: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        ts = datetime.now(timezone.utc).isoformat()
        key = (provider, model_id)
        if key not in self._records:
            self._records[key] = RegisteredLLM(
                provider=provider,
                model_id=model_id,
                family=model_id.split(":")[0],
                capabilities=list(ALL_CODE_CAPABILITIES),
                context_window=32768 if provider == "ollama" else 128000,
                max_output_tokens=4096,
                is_local=(provider == "ollama"),
                privacy_restriction="on_device_zero_egress" if provider == "ollama" else "requires_redacted_cloud_or_allow_cloud",
            )
        rec = self._records[key]
        rec.verification_state = state.value
        rec.available = state in (VerificationState.CONNECTED, VerificationState.INFERENCE_SUCCESS)
        rec.last_latency_ms = latency_ms
        rec.last_usage = usage or {}
        rec.last_verified_at = ts
        rec.last_error = error

        saved = self._load_saved_verifications()
        saved[f"{provider}:{model_id}"] = {
            "provider": provider,
            "model_id": model_id,
            "state": state.value,
            "latency_ms": latency_ms,
            "usage": usage or {},
            "verified_at": ts,
            "error": error,
        }
        try:
            db.upsert_ai_config("inference_verifications", saved)
        except Exception:
            pass
        return saved[f"{provider}:{model_id}"]

    def snapshot(self, live_probes: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        saved = self._load_saved_verifications()
        entries: List[Dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()

        # Merge newly discovered live models from providers
        if live_probes:
            for pname, probe in live_probes.items():
                for mid in probe.get("models") or []:
                    key = (pname, str(mid))
                    if key not in self._records:
                        self._records[key] = RegisteredLLM(
                            provider=pname,
                            model_id=str(mid),
                            family=str(mid).split(":")[0],
                            capabilities=list(ALL_CODE_CAPABILITIES),
                            context_window=32768 if pname == "ollama" else 128000,
                            max_output_tokens=4096,
                            is_local=(pname == "ollama"),
                            privacy_restriction="on_device_zero_egress" if pname == "ollama" else "requires_redacted_cloud_or_allow_cloud",
                        )

        for (pname, mid), rec in self._records.items():
            d = rec.to_dict()
            saved_key = f"{pname}:{mid}"
            if saved_key in saved:
                sv = saved[saved_key]
                d["verification_state"] = sv.get("state", d["verification_state"])
                d["last_latency_ms"] = sv.get("latency_ms", d["last_latency_ms"])
                d["last_usage"] = sv.get("usage", d["last_usage"])
                d["last_verified_at"] = sv.get("verified_at", d["last_verified_at"])
                d["last_error"] = sv.get("error", d["last_error"])

            if live_probes and pname in live_probes:
                pr = live_probes[pname]
                discovered = set(pr.get("models") or [])
                if not pr.get("configured", True):
                    d["available"] = False
                    d["verification_state"] = VerificationState.NOT_CONFIGURED.value
                    d["last_error"] = pr.get("detail")
                elif not pr.get("available"):
                    d["available"] = False
                    err_code = pr.get("error_code")
                    if err_code == "MODEL_UNAVAILABLE":
                        d["verification_state"] = VerificationState.MODEL_UNAVAILABLE.value
                    else:
                        d["verification_state"] = VerificationState.PROVIDER_UNAVAILABLE.value
                    d["last_error"] = pr.get("detail")
                elif mid in discovered or any(m.startswith(mid) for m in discovered):
                    d["available"] = True
                    if d["verification_state"] not in (
                        VerificationState.INFERENCE_SUCCESS.value,
                        VerificationState.INFERENCE_FAILED.value,
                    ):
                        d["verification_state"] = VerificationState.CONNECTED.value
                else:
                    d["available"] = False
                    d["verification_state"] = VerificationState.MODEL_UNAVAILABLE.value
                    d["last_error"] = f"Model '{mid}' not listed by {pname}."
            seen_keys.add((pname, mid))
            entries.append(d)

        return {
            "host_memory": recommend_ollama_model(),
            "non_llm_security_models": [
                {
                    "name": "causalgate",
                    "role": "CPG Edge GNN Vulnerability Classifier (NON-LLM)",
                    "note": "Deterministic/GNN triage classifier for C/C++ graphs; never counted as a generative LLM.",
                }
            ],
            "models": entries,
            "last_verifications": saved,
        }


central_registry = CentralLLMRegistry()
