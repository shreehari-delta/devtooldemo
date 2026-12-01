"""Intelligent Hybrid AI Model Router & Real Execution Coordinator.

Routes tasks by complexity, language, required capability, context size, cost,
privacy settings, and live availability via CentralLLMRegistry; reuses pooled
HTTP clients; retries only recoverable errors; tracks versioned analysis cache
and per-call telemetry; and provides true live inference verification.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterator, List, Optional, Tuple

from backend.app.core.security import sha256_text
from backend.app.hybrid_ai.model_registry import (
    LLMCapability,
    VerificationState,
    central_registry,
)
from backend.app.hybrid_ai.providers import (
    AnthropicProvider,
    BaseModelProvider,
    ChatMessage,
    GeminiProvider,
    InferenceResponse,
    OllamaProvider,
    OpenAIProvider,
    ProviderAvailability,
    StreamChunk,
)
from backend.app.hybrid_ai.settings_store import settings_store
from backend.app.services.secret_firewall import sanitize_context


class ModelProvider(str, Enum):
    LOCAL_OLLAMA = "ollama"
    OPENAI = "openai"
    GEMINI = "gemini"
    ANTHROPIC = "anthropic"
    HEURISTIC_LOCAL = "heuristic_local"


class TaskComplexity(str, Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    REASONING_HEAVY = "reasoning_heavy"


class TaskKind(str, Enum):
    CLASSIFICATION = "classification"
    ANALYSIS = "analysis"
    REQUIREMENTS = "requirements"
    ARCHITECTURE = "architecture"
    PLANNING = "planning"
    CODEGEN = "codegen"
    REPAIR = "repair"
    REVIEW = "review"
    CLARIFICATION = "clarification"


_RECOVERABLE_ERRORS = {"RATE_LIMIT", "PROVIDER_ERROR", "PROVIDER_UNAVAILABLE"}


@dataclass
class ModelRouteDecision:
    provider: ModelProvider
    model_name: str
    reason: str
    is_local: bool
    estimated_cost_tier: str
    privacy_safe: bool


@dataclass
class RoutedExecutionResult:
    ok: bool
    response: Optional[InferenceResponse]
    decision: ModelRouteDecision
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    redactions_applied: int = 0
    error: Optional[str] = None
    configuration_issue: Optional[str] = None
    cached: bool = False


def classify_task(task_name: str, prompt_chars: int) -> Tuple[TaskKind, TaskComplexity]:
    """Classify task kind and complexity from operation name and prompt size."""
    lower = task_name.lower()
    if "clarif" in lower:
        kind = TaskKind.CLARIFICATION
    elif "analy" in lower:
        kind = TaskKind.ANALYSIS
    elif "require" in lower:
        kind = TaskKind.REQUIREMENTS
    elif "arch" in lower:
        kind = TaskKind.ARCHITECTURE
    elif "plan" in lower:
        kind = TaskKind.PLANNING
    elif "review" in lower or "audit" in lower:
        kind = TaskKind.REVIEW
    elif "repair" in lower or "fix" in lower:
        kind = TaskKind.REPAIR
    elif "code" in lower or "build" in lower or "synth" in lower:
        kind = TaskKind.CODEGEN
    else:
        kind = TaskKind.CLASSIFICATION

    if kind in (TaskKind.ARCHITECTURE, TaskKind.CODEGEN, TaskKind.REPAIR) or prompt_chars > 6000:
        complexity = TaskComplexity.COMPLEX
    elif kind in (TaskKind.REVIEW, TaskKind.PLANNING, TaskKind.ANALYSIS) or prompt_chars > 2500:
        complexity = TaskComplexity.MODERATE
    else:
        complexity = TaskComplexity.SIMPLE
    return kind, complexity


class HybridModelRouter:
    """Centralized, policy-enforcing LLM router with pooled provider clients and inference verification."""

    CACHE_VERSION = "v1"

    def __init__(self, provider_overrides: Optional[Dict[str, BaseModelProvider]] = None) -> None:
        self._provider_overrides: Dict[str, BaseModelProvider] = provider_overrides or {}
        self._client_pool: Dict[Tuple[str, str], BaseModelProvider] = {}
        self._task_cost_usd: Dict[str, float] = {}
        self._analysis_cache: Dict[str, InferenceResponse] = {}
        self._telemetry_history: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def register_provider(self, name: str, provider: BaseModelProvider) -> None:
        with self._lock:
            self._provider_overrides[name] = provider

    def clear_provider_overrides(self) -> None:
        with self._lock:
            self._provider_overrides.clear()

    def _build_provider(self, name: str) -> Optional[BaseModelProvider]:
        if name in self._provider_overrides:
            return self._provider_overrides[name]
        cfg = settings_store.load_raw()
        timeout = float(cfg.get("timeout_sec", 45.0))
        if name == "ollama":
            url = str(cfg["ollama_url"])
            cache_k = (name, f"{url}:{timeout}")
            with self._lock:
                if cache_k not in self._client_pool:
                    self._client_pool[cache_k] = OllamaProvider(base_url=url, timeout_sec=timeout)
                return self._client_pool[cache_k]
        if name in ("openai", "gemini", "anthropic"):
            api_key = settings_store.get_api_key(name)
            cache_k = (name, sha256_text(f"{api_key}:{timeout}")[:16])
            with self._lock:
                if cache_k not in self._client_pool:
                    if name == "openai":
                        self._client_pool[cache_k] = OpenAIProvider(api_key=api_key, timeout_sec=timeout)
                    elif name == "gemini":
                        self._client_pool[cache_k] = GeminiProvider(api_key=api_key, timeout_sec=timeout)
                    else:
                        self._client_pool[cache_k] = AnthropicProvider(api_key=api_key, timeout_sec=timeout)
                return self._client_pool[cache_k]
        return None

    def check_ollama_available(self) -> Dict[str, Any]:
        prov = self._build_provider("ollama")
        if prov is None:
            return {"available": False, "models": [], "error": "Ollama provider unavailable", "error_code": "PROVIDER_UNAVAILABLE"}
        avail = prov.check_availability()
        return {
            "available": avail.available,
            "models": avail.models,
            "url": getattr(prov, "base_url", settings_store.load_raw()["ollama_url"]),
            "error": None if avail.available else avail.detail,
            "error_code": avail.error_code,
        }

    def discover_ollama_models(self) -> Dict[str, Any]:
        return self.check_ollama_available()

    def test_provider(self, provider_name: str) -> ProviderAvailability:
        prov = self._build_provider(provider_name)
        if prov is None:
            return ProviderAvailability(
                provider=provider_name,
                available=False,
                configured=False,
                detail=f"Unknown provider '{provider_name}'.",
                error_code="NOT_CONFIGURED",
            )
        return prov.check_availability()

    def check_all_providers(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for name in ("ollama", "openai", "gemini", "anthropic"):
            av = self.test_provider(name)
            out[name] = {
                "provider": av.provider,
                "available": av.available,
                "configured": av.configured,
                "models": av.models,
                "detail": av.detail,
                "latency_ms": av.latency_ms,
                "error_code": av.error_code,
            }
        return out

    def verify_inference(self, provider_name: str, model_id: Optional[str] = None) -> Dict[str, Any]:
        """Run a genuine prompt through the selected provider/model and record verified state."""
        cfg = settings_store.load_raw()
        target_model = (model_id or "").strip()
        if not target_model:
            target_model = str(cfg.get(f"{provider_name}_model") or "")

        prov = self._build_provider(provider_name)
        if prov is None:
            return {
                "provider": provider_name,
                "model_id": target_model,
                "state": VerificationState.NOT_CONFIGURED.value,
                "ok": False,
                "error": f"Unknown provider '{provider_name}'.",
            }

        avail = prov.check_availability()
        if not avail.configured:
            rec = central_registry.record_verification(
                provider=provider_name,
                model_id=target_model or "default",
                state=VerificationState.NOT_CONFIGURED,
                error=avail.detail,
            )
            return {**rec, "ok": False}

        if not avail.available:
            st = (
                VerificationState.MODEL_UNAVAILABLE
                if avail.error_code == "MODEL_UNAVAILABLE"
                else (
                    VerificationState.INFERENCE_FAILED
                    if avail.error_code in {"AUTH_ERROR", "RATE_LIMIT"}
                    else VerificationState.PROVIDER_UNAVAILABLE
                )
            )
            rec = central_registry.record_verification(
                provider=provider_name,
                model_id=target_model or "default",
                state=st,
                latency_ms=avail.latency_ms,
                error=avail.detail,
            )
            return {**rec, "ok": False, "error_code": avail.error_code}

        # Check specific model existence when provider returned a concrete list
        if avail.models and target_model and target_model not in avail.models and not any(m.startswith(target_model) for m in avail.models):
            err = f"Model '{target_model}' is not available on {provider_name}. Installed/discovered: {', '.join(avail.models[:6])}"
            rec = central_registry.record_verification(
                provider=provider_name,
                model_id=target_model,
                state=VerificationState.MODEL_UNAVAILABLE,
                latency_ms=avail.latency_ms,
                error=err,
            )
            return {**rec, "ok": False, "error_code": "MODEL_UNAVAILABLE"}

        if not target_model and avail.models:
            target_model = avail.models[0]

        resp = prov.generate(
            [ChatMessage(role="user", content="Reply with the single word READY.")],
            model=target_model,
            temperature=0.0,
            max_tokens=16,
            timeout_sec=min(float(cfg.get("timeout_sec", 45.0)), 25.0),
        )
        if not resp.ok or not resp.text.strip():
            st = (
                VerificationState.MODEL_UNAVAILABLE
                if resp.error_code == "MODEL_UNAVAILABLE"
                else VerificationState.INFERENCE_FAILED
            )
            rec = central_registry.record_verification(
                provider=provider_name,
                model_id=target_model,
                state=st,
                latency_ms=resp.latency_ms,
                error=resp.error or "Empty response",
            )
            return {**rec, "ok": False, "error_code": resp.error_code}

        usage_dict = {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
            "estimated_cost_usd": resp.usage.estimated_cost_usd,
        }
        rec = central_registry.record_verification(
            provider=provider_name,
            model_id=target_model,
            state=VerificationState.INFERENCE_SUCCESS,
            latency_ms=resp.latency_ms,
            usage=usage_dict,
        )
        return {**rec, "ok": True, "sample_output": resp.text.strip()[:120]}

    def _select_model_for_provider(
        self,
        provider_name: str,
        complexity: TaskComplexity,
        avail_models: Optional[List[str]] = None,
        prefer_distinct_from: Optional[str] = None,
    ) -> Optional[str]:
        cfg = settings_store.load_raw()
        if cfg.get("routing_mode") == "manual" and cfg.get("manual_provider") == provider_name and cfg.get("manual_model"):
            chosen = str(cfg["manual_model"])
            if avail_models and chosen not in avail_models:
                return None
            return chosen

        if provider_name == "ollama":
            if not avail_models:
                return None
            configured = str(cfg.get("ollama_model") or "")
            if prefer_distinct_from:
                alt = [m for m in avail_models if m != prefer_distinct_from]
                if alt:
                    return alt[0]
            if configured in avail_models:
                return configured
            for m in avail_models:
                if any(tag in m.lower() for tag in ("coder", "code", "qwen", "deepseek", "llama")):
                    return m
            return avail_models[0]

        if provider_name == "openai":
            desired = "gpt-4o" if complexity in (TaskComplexity.COMPLEX, TaskComplexity.REASONING_HEAVY) else str(cfg.get("openai_model") or "gpt-4o-mini")
            if prefer_distinct_from == desired:
                desired = "gpt-4o-mini" if desired == "gpt-4o" else "gpt-4o"
            if avail_models and desired not in avail_models:
                return avail_models[0]
            return desired

        if provider_name == "gemini":
            desired = "gemini-2.5-pro" if complexity in (TaskComplexity.COMPLEX, TaskComplexity.REASONING_HEAVY) else str(cfg.get("gemini_model") or "gemini-2.5-flash")
            if avail_models and desired not in avail_models:
                return avail_models[0]
            return desired

        if provider_name == "anthropic":
            desired = "claude-3-5-haiku-latest" if complexity == TaskComplexity.SIMPLE else str(cfg.get("anthropic_model") or "claude-3-5-sonnet-latest")
            if avail_models and desired not in avail_models:
                return avail_models[0]
            return desired

        return None

    def _candidate_order(
        self,
        *,
        require_zero_secret: bool,
        preferred_provider: Optional[str],
    ) -> Tuple[List[str], bool]:
        cfg = settings_store.load_raw()
        privacy_mode = str(cfg.get("privacy_mode", "redacted_cloud"))
        preference = str(cfg.get("preference", "local_first"))
        routing_mode = str(cfg.get("routing_mode", "auto"))

        cloud_allowed = not require_zero_secret and privacy_mode != "strict_local" and preference != "local_only"

        if preferred_provider:
            if preferred_provider != "ollama" and not cloud_allowed:
                return [], False
            order = [preferred_provider]
            if routing_mode == "auto":
                for p in ("ollama", "openai", "gemini", "anthropic"):
                    if p not in order and (p == "ollama" or cloud_allowed):
                        order.append(p)
            return order, cloud_allowed

        if routing_mode == "manual" and cfg.get("manual_provider"):
            mp = str(cfg["manual_provider"])
            if mp != "ollama" and not cloud_allowed:
                return [], False
            return [mp], cloud_allowed

        if not cloud_allowed:
            return ["ollama"], False

        if preference == "cloud_first":
            return ["openai", "gemini", "anthropic", "ollama"], True
        return ["ollama", "openai", "gemini", "anthropic"], True

    def route_task(
        self,
        *,
        task_name: str,
        complexity: TaskComplexity,
        code_length_chars: int,
        require_zero_secret: bool = False,
        preferred_provider: Optional[str] = None,
    ) -> ModelRouteDecision:
        order, cloud_allowed = self._candidate_order(
            require_zero_secret=require_zero_secret,
            preferred_provider=preferred_provider,
        )

        for pname in order:
            prov = self._build_provider(pname)
            if prov is None:
                continue
            av = prov.check_availability()
            if av.available:
                model = self._select_model_for_provider(pname, complexity, av.models)
                if model:
                    return ModelRouteDecision(
                        provider=ModelProvider(pname),
                        model_name=model,
                        reason=f"Selected live {pname}:{model}",
                        is_local=(pname == "ollama"),
                        estimated_cost_tier="zero" if pname == "ollama" else "cloud_metered",
                        privacy_safe=(pname == "ollama"),
                    )

        reason = (
            "Strict local privacy enforced and no local Ollama model is installed/running."
            if not cloud_allowed
            else "No live Ollama model or configured cloud API provider is available."
        )
        return ModelRouteDecision(
            provider=ModelProvider.HEURISTIC_LOCAL,
            model_name="none_configured",
            reason=reason,
            is_local=True,
            estimated_cost_tier="zero",
            privacy_safe=True,
        )

    def _prepare_messages(
        self,
        messages: List[ChatMessage],
        *,
        is_cloud: bool,
        max_context_chars: int,
    ) -> Tuple[List[ChatMessage], int]:
        redactions = 0
        out: List[ChatMessage] = []
        total_chars = 0
        for m in messages:
            text = m.content
            if is_cloud:
                san = sanitize_context(text)
                text = san["sanitized_text"]
                redactions += int(san["masked_count"])
            remaining = max(0, max_context_chars - total_chars)
            if remaining <= 0:
                break
            if len(text) > remaining:
                text = text[:remaining] + "\n...[truncated to context budget]"
            total_chars += len(text)
            out.append(ChatMessage(role=m.role, content=text))
        return out, redactions

    def generate(
        self,
        messages: List[ChatMessage],
        *,
        task_name: str = "general",
        task_id: Optional[str] = None,
        complexity: Optional[TaskComplexity] = None,
        require_zero_secret: bool = False,
        preferred_provider: Optional[str] = None,
        prefer_distinct_model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        cancel_event: Optional[threading.Event] = None,
        allow_cache: bool = False,
    ) -> RoutedExecutionResult:
        cfg = settings_store.load_raw()
        prompt_chars = sum(len(m.content) for m in messages)
        kind, inferred_complexity = classify_task(task_name, prompt_chars)
        eff_complexity = complexity or inferred_complexity

        order, cloud_allowed = self._candidate_order(
            require_zero_secret=require_zero_secret,
            preferred_provider=preferred_provider,
        )

        if not order:
            msg = "Privacy policy blocks cloud providers and local inference is required."
            return RoutedExecutionResult(
                ok=False,
                response=None,
                decision=ModelRouteDecision(
                    provider=ModelProvider.HEURISTIC_LOCAL,
                    model_name="blocked_by_privacy",
                    reason=msg,
                    is_local=True,
                    estimated_cost_tier="zero",
                    privacy_safe=True,
                ),
                error=msg,
                configuration_issue=msg,
            )

        max_retries = int(cfg.get("max_retries", 2))
        eff_max_tokens = int(max_tokens or cfg.get("max_tokens", 4096))
        max_ctx = int(cfg.get("max_context_chars", 32000))
        cost_limit = float(cfg.get("max_cost_per_task_usd", 0.50))
        spent = self._task_cost_usd.get(task_id or "global", 0.0)

        attempts: List[Dict[str, Any]] = []
        last_error = ""

        for pname in order:
            if cancel_event and cancel_event.is_set():
                return RoutedExecutionResult(
                    ok=False,
                    response=None,
                    decision=ModelRouteDecision(ModelProvider.HEURISTIC_LOCAL, "cancelled", "Cancelled", True, "zero", True),
                    error="Cancelled by user.",
                )

            prov = self._build_provider(pname)
            if prov is None:
                continue

            is_cloud = not prov.is_local
            if is_cloud and cost_limit > 0 and spent >= cost_limit:
                attempts.append({"provider": pname, "skipped": True, "reason": f"Task cost limit ${cost_limit:.2f} reached (${spent:.4f})."})
                continue

            avail = prov.check_availability()
            if not avail.available:
                attempts.append({"provider": pname, "available": False, "error_code": avail.error_code, "detail": avail.detail})
                last_error = avail.detail
                continue

            model = self._select_model_for_provider(
                pname, eff_complexity, avail.models, prefer_distinct_from=prefer_distinct_model
            )
            if not model:
                last_error = f"Requested model for '{pname}' is not available among installed/discovered models."
                attempts.append({"provider": pname, "available": False, "error_code": "MODEL_UNAVAILABLE", "detail": last_error})
                continue

            prepped, redactions = self._prepare_messages(messages, is_cloud=is_cloud, max_context_chars=max_ctx)

            # Safe versioned cache lookup for pure read-only analysis when explicitly enabled
            cache_key = None
            if allow_cache and kind == TaskKind.ANALYSIS:
                cache_key = sha256_text(
                    f"{self.CACHE_VERSION}|{pname}|{model}|{json_mode}|" + "\n".join(f"{m.role}:{m.content}" for m in prepped)
                )
                with self._lock:
                    hit = self._analysis_cache.get(cache_key)
                if hit is not None:
                    return RoutedExecutionResult(
                        ok=True,
                        response=hit,
                        decision=ModelRouteDecision(
                            provider=ModelProvider(pname),
                            model_name=model,
                            reason=f"Cached analysis from {pname}:{model}",
                            is_local=prov.is_local,
                            estimated_cost_tier="zero" if prov.is_local else "cloud_metered",
                            privacy_safe=True,
                        ),
                        redactions_applied=redactions,
                        cached=True,
                    )

            for retry_idx in range(max_retries + 1):
                resp = prov.generate(
                    prepped,
                    model=model,
                    temperature=temperature,
                    max_tokens=eff_max_tokens,
                    json_mode=json_mode,
                    cancel_event=cancel_event,
                )
                resp.redactions_applied = redactions
                attempts.append({
                    "provider": pname,
                    "model": model,
                    "attempt": retry_idx + 1,
                    "ok": resp.ok,
                    "error": resp.error,
                    "error_code": resp.error_code,
                    "latency_ms": resp.latency_ms,
                    "tokens": resp.usage.total_tokens,
                    "cost_usd": resp.usage.estimated_cost_usd,
                    "redactions": redactions,
                })
                if resp.ok and resp.text.strip():
                    if task_id:
                        self._task_cost_usd[task_id] = spent + resp.usage.estimated_cost_usd
                    central_registry.record_verification(
                        provider=pname,
                        model_id=model,
                        state=VerificationState.INFERENCE_SUCCESS,
                        latency_ms=resp.latency_ms,
                        usage={
                            "prompt_tokens": resp.usage.prompt_tokens,
                            "completion_tokens": resp.usage.completion_tokens,
                            "total_tokens": resp.usage.total_tokens,
                            "estimated_cost_usd": resp.usage.estimated_cost_usd,
                        },
                    )
                    with self._lock:
                        self._telemetry_history.append({
                            "task_name": task_name,
                            "provider": pname,
                            "model": model,
                            "latency_ms": resp.latency_ms,
                            "tokens": resp.usage.total_tokens,
                            "cost_usd": resp.usage.estimated_cost_usd,
                            "timestamp": time.time(),
                        })
                        self._telemetry_history = self._telemetry_history[-100:]
                        if cache_key is not None:
                            self._analysis_cache[cache_key] = resp
                    return RoutedExecutionResult(
                        ok=True,
                        response=resp,
                        decision=ModelRouteDecision(
                            provider=ModelProvider(pname),
                            model_name=model,
                            reason=f"Executed via {pname}:{model} (redactions={redactions})",
                            is_local=prov.is_local,
                            estimated_cost_tier="zero" if prov.is_local else "cloud_metered",
                            privacy_safe=True,
                        ),
                        attempts=attempts,
                        redactions_applied=redactions,
                    )
                last_error = resp.error or "Empty model response"
                # Retry ONLY recoverable errors! Never retry bad credentials, unsupported model, or malformed input
                if resp.error_code not in _RECOVERABLE_ERRORS:
                    break
                if retry_idx < max_retries:
                    time.sleep(min(0.25 * (retry_idx + 1), 1.0))

        config_issue = (
            last_error
            or "No live pretrained LLM available. Install/start Ollama (e.g. `ollama pull qwen2.5-coder:3b`) or configure OpenAI/Gemini/Anthropic credentials."
        )
        return RoutedExecutionResult(
            ok=False,
            response=None,
            decision=ModelRouteDecision(
                provider=ModelProvider.HEURISTIC_LOCAL,
                model_name="unavailable",
                reason=config_issue,
                is_local=True,
                estimated_cost_tier="zero",
                privacy_safe=True,
            ),
            attempts=attempts,
            error=config_issue,
            configuration_issue=config_issue,
        )

    def generate_stream(
        self,
        messages: List[ChatMessage],
        *,
        task_name: str = "general",
        require_zero_secret: bool = False,
        preferred_provider: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[StreamChunk]:
        cfg = settings_store.load_raw()
        prompt_chars = sum(len(m.content) for m in messages)
        _, eff_complexity = classify_task(task_name, prompt_chars)
        order, _ = self._candidate_order(
            require_zero_secret=require_zero_secret,
            preferred_provider=preferred_provider,
        )
        max_ctx = int(cfg.get("max_context_chars", 32000))
        eff_max_tokens = int(max_tokens or cfg.get("max_tokens", 4096))

        for pname in order:
            prov = self._build_provider(pname)
            if prov is None:
                continue
            av = prov.check_availability()
            if not av.available:
                continue
            model = self._select_model_for_provider(pname, eff_complexity, av.models)
            if not model:
                continue
            prepped, _ = self._prepare_messages(messages, is_cloud=not prov.is_local, max_context_chars=max_ctx)
            yield from prov.generate_stream(
                prepped,
                model=model,
                temperature=temperature,
                max_tokens=eff_max_tokens,
                cancel_event=cancel_event,
            )
            return

        yield StreamChunk(
            provider="none",
            model="none",
            done=True,
            error="No live inference provider available (start Ollama or configure cloud API keys).",
        )


router = HybridModelRouter()
