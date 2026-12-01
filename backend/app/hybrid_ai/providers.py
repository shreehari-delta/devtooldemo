"""Unified multi-provider LLM inference adapters (Ollama, OpenAI, Google Gemini, Anthropic).

Provides connection-pooled synchronous and streaming generation, explicit error
classification (NOT_CONFIGURED, PROVIDER_UNAVAILABLE, MODEL_UNAVAILABLE,
AUTH_ERROR, RATE_LIMIT, BAD_REQUEST, CANCELLED), token usage normalization,
cancellation checks, and injectable transports for unit tests.
"""

from __future__ import annotations

import json
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterator, List, Optional

import httpx


@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


@dataclass
class InferenceResponse:
    ok: bool
    provider: str
    model: str
    text: str = ""
    finish_reason: Optional[str] = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    error: Optional[str] = None
    error_code: Optional[str] = None
    redactions_applied: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StreamChunk:
    provider: str
    model: str
    delta: str = ""
    done: bool = False
    usage: Optional[TokenUsage] = None
    error: Optional[str] = None


@dataclass
class ProviderAvailability:
    provider: str
    available: bool
    configured: bool
    models: List[str] = field(default_factory=list)
    detail: str = ""
    latency_ms: float = 0.0
    error_code: Optional[str] = None


_PRICE_PER_1K_USD: Dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.0004, 0.0016),
    "gpt-4.1": (0.002, 0.008),
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "o3-mini": (0.0011, 0.0044),
    "o4-mini": (0.0011, 0.0044),
    "gemini-2.5-pro": (0.00125, 0.005),
    "gemini-2.5-flash": (0.00015, 0.0006),
    "claude-3-5-sonnet": (0.003, 0.015),
    "claude-3-7-sonnet": (0.003, 0.015),
    "claude-sonnet-4": (0.003, 0.015),
    "claude-3-5-haiku": (0.0008, 0.004),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost from token counts; local Ollama models always return 0.0."""
    ml = model.lower()
    for prefix, (pin, pout) in _PRICE_PER_1K_USD.items():
        if ml.startswith(prefix):
            return round((prompt_tokens / 1000.0) * pin + (completion_tokens / 1000.0) * pout, 6)
    return 0.0


def _http_error_response(provider: str, model: str, resp: httpx.Response, started: float) -> InferenceResponse:
    latency = round((time.perf_counter() - started) * 1000.0, 2)
    try:
        err_json = resp.json()
        msg = err_json.get("error", {})
        if isinstance(msg, dict):
            detail = str(msg.get("message") or json.dumps(err_json))
        else:
            detail = str(msg or err_json)
    except Exception:
        detail = resp.text[:400] or f"HTTP {resp.status_code}"

    dl = detail.lower()
    if resp.status_code in (401, 403):
        code = "AUTH_ERROR"
    elif resp.status_code == 429 or "rate limit" in dl or "quota" in dl:
        code = "RATE_LIMIT"
    elif resp.status_code == 404 or "model" in dl and ("not found" in dl or "does not exist" in dl):
        code = "MODEL_UNAVAILABLE"
    elif resp.status_code in (400, 422):
        code = "BAD_REQUEST"
    elif resp.status_code >= 500:
        code = "PROVIDER_ERROR"
    else:
        code = f"HTTP_{resp.status_code}"

    return InferenceResponse(
        ok=False,
        provider=provider,
        model=model,
        latency_ms=latency,
        error=f"{provider} HTTP {resp.status_code}: {detail}",
        error_code=code,
    )


def _classify_probe_exception(exc: Exception) -> str:
    """Classify HTTP probe exceptions into standard CausalGate error codes."""
    if isinstance(exc, httpx.HTTPStatusError):
        sc = exc.response.status_code
        if sc in (401, 403):
            return "AUTH_ERROR"
        if sc == 429:
            return "RATE_LIMIT"
        if sc == 404:
            return "MODEL_UNAVAILABLE"
    return "PROVIDER_UNAVAILABLE"


class BaseModelProvider(ABC):
    """Abstract provider contract shared by local Ollama and cloud APIs."""

    provider_name: str = "base"
    is_local: bool = False

    def __init__(
        self,
        *,
        timeout_sec: float = 45.0,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.timeout_sec = float(timeout_sec)
        self.transport = transport
        self._lock = threading.Lock()
        self._shared_client: Optional[httpx.Client] = None

    def _get_client(self) -> httpx.Client:
        with self._lock:
            if self._shared_client is None or self._shared_client.is_closed:
                self._shared_client = httpx.Client(
                    timeout=self.timeout_sec,
                    transport=self.transport,
                )
            return self._shared_client

    def close(self) -> None:
        with self._lock:
            if self._shared_client is not None and not self._shared_client.is_closed:
                self._shared_client.close()
                self._shared_client = None

    def _request(self, method: str, url: str, *, timeout: Optional[float] = None, **kwargs: Any) -> httpx.Response:
        client = self._get_client()
        return client.request(
            method,
            url,
            timeout=timeout if timeout is not None else self.timeout_sec,
            **kwargs,
        )

    @abstractmethod
    def check_availability(self) -> ProviderAvailability:
        """Verify live connectivity and credentials."""

    @abstractmethod
    def list_models(self) -> List[str]:
        """Discover available models from the provider."""

    @abstractmethod
    def generate(
        self,
        messages: List[ChatMessage],
        *,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
        timeout_sec: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> InferenceResponse:
        """Execute synchronous completion and return normalized InferenceResponse."""

    def generate_stream(
        self,
        messages: List[ChatMessage],
        *,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        timeout_sec: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[StreamChunk]:
        """Default stream fallback wrapping generate(); providers override for native SSE/NDJSON."""
        res = self.generate(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_sec=timeout_sec,
            cancel_event=cancel_event,
        )
        if not res.ok:
            yield StreamChunk(provider=self.provider_name, model=model, done=True, error=res.error)
            return
        yield StreamChunk(
            provider=self.provider_name,
            model=model,
            delta=res.text,
            done=True,
            usage=res.usage,
        )


class OllamaProvider(BaseModelProvider):
    """Local Ollama HTTP API adapter supporting /api/tags and /api/chat."""

    provider_name = "ollama"
    is_local = True

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        timeout_sec: float = 60.0,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        super().__init__(timeout_sec=timeout_sec, transport=transport)
        self.base_url = base_url.rstrip("/")

    def list_models(self) -> List[str]:
        resp = self._request("GET", f"{self.base_url}/api/tags", timeout=min(self.timeout_sec, 4.0))
        resp.raise_for_status()
        data = resp.json()
        return [str(m["name"]) for m in data.get("models", []) if m.get("name")]

    def check_availability(self) -> ProviderAvailability:
        started = time.perf_counter()
        try:
            models = self.list_models()
            latency = round((time.perf_counter() - started) * 1000.0, 2)
            # Never claim model availability merely because Ollama server responds when 0 models exist!
            if not models:
                return ProviderAvailability(
                    provider=self.provider_name,
                    available=False,
                    configured=True,
                    models=[],
                    detail=f"Ollama daemon responds at {self.base_url}, but 0 models are installed (`ollama pull ...`).",
                    latency_ms=latency,
                    error_code="MODEL_UNAVAILABLE",
                )
            return ProviderAvailability(
                provider=self.provider_name,
                available=True,
                configured=True,
                models=models,
                detail=f"Connected to Ollama at {self.base_url} ({len(models)} installed model(s)).",
                latency_ms=latency,
            )
        except Exception as exc:
            return ProviderAvailability(
                provider=self.provider_name,
                available=False,
                configured=True,
                models=[],
                detail=f"Ollama unreachable at {self.base_url}: {exc}",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                error_code="PROVIDER_UNAVAILABLE",
            )

    def generate(
        self,
        messages: List[ChatMessage],
        *,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
        timeout_sec: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        num_ctx: Optional[int] = None,
    ) -> InferenceResponse:
        if cancel_event and cancel_event.is_set():
            return InferenceResponse(
                ok=False,
                provider=self.provider_name,
                model=model,
                error="Inference cancelled by caller.",
                error_code="CANCELLED",
            )
        started = time.perf_counter()
        options: Dict[str, Any] = {"temperature": float(temperature), "num_predict": int(max_tokens)}
        if num_ctx is not None:
            options["num_ctx"] = int(num_ctx)
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": options,
        }
        if json_mode:
            payload["format"] = "json"
        try:
            resp = self._request("POST", f"{self.base_url}/api/chat", json=payload, timeout=timeout_sec)
            if resp.status_code != 200:
                return _http_error_response(self.provider_name, model, resp, started)
            data = resp.json()
            text = str((data.get("message") or {}).get("content", "") or data.get("response", ""))
            pt = int(data.get("prompt_eval_count") or 0)
            ct = int(data.get("eval_count") or 0)
            return InferenceResponse(
                ok=True,
                provider=self.provider_name,
                model=model,
                text=text,
                finish_reason=data.get("done_reason") or ("stop" if data.get("done") else None),
                usage=TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct, estimated_cost_usd=0.0),
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
        except Exception as exc:
            return InferenceResponse(
                ok=False,
                provider=self.provider_name,
                model=model,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                error=f"Ollama inference failed: {exc}",
                error_code="PROVIDER_UNAVAILABLE",
            )

    def generate_stream(
        self,
        messages: List[ChatMessage],
        *,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        timeout_sec: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[StreamChunk]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {"temperature": float(temperature), "num_predict": int(max_tokens)},
        }
        try:
            client = self._get_client()
            with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=timeout_sec if timeout_sec is not None else self.timeout_sec,
            ) as resp:
                if resp.status_code != 200:
                    yield StreamChunk(provider=self.provider_name, model=model, done=True, error=f"Ollama HTTP {resp.status_code}")
                    return
                for line in resp.iter_lines():
                    if cancel_event and cancel_event.is_set():
                        yield StreamChunk(provider=self.provider_name, model=model, done=True, error="Cancelled")
                        return
                    if not line:
                        continue
                    obj = json.loads(line)
                    delta = str((obj.get("message") or {}).get("content", ""))
                    done = bool(obj.get("done", False))
                    usage = None
                    if done:
                        pt = int(obj.get("prompt_eval_count") or 0)
                        ct = int(obj.get("eval_count") or 0)
                        usage = TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct)
                    yield StreamChunk(provider=self.provider_name, model=model, delta=delta, done=done, usage=usage)
        except Exception as exc:
            yield StreamChunk(provider=self.provider_name, model=model, done=True, error=f"Ollama stream failed: {exc}")


class OpenAIProvider(BaseModelProvider):
    """OpenAI REST v1 chat/completions adapter."""

    provider_name = "openai"
    is_local = False

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_sec: float = 45.0,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        super().__init__(timeout_sec=timeout_sec, transport=transport)
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def list_models(self) -> List[str]:
        if not self.api_key:
            return []
        resp = self._request("GET", f"{self.base_url}/models", headers=self._headers(), timeout=min(self.timeout_sec, 8.0))
        resp.raise_for_status()
        ids = [str(m["id"]) for m in resp.json().get("data", []) if m.get("id")]
        return sorted(i for i in ids if any(p in i for p in ("gpt", "o1", "o3", "o4"))) or ids[:25]

    def check_availability(self) -> ProviderAvailability:
        if not self.api_key:
            return ProviderAvailability(
                provider=self.provider_name,
                available=False,
                configured=False,
                detail="OPENAI_API_KEY is not configured.",
                error_code="NOT_CONFIGURED",
            )
        started = time.perf_counter()
        try:
            models = self.list_models()
            return ProviderAvailability(
                provider=self.provider_name,
                available=True,
                configured=True,
                models=models[:30],
                detail=f"Connected to OpenAI ({len(models)} models discovered).",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
        except Exception as exc:
            return ProviderAvailability(
                provider=self.provider_name,
                available=False,
                configured=True,
                detail=f"OpenAI connection test failed: {exc}",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                error_code=_classify_probe_exception(exc),
            )

    def generate(
        self,
        messages: List[ChatMessage],
        *,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
        timeout_sec: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> InferenceResponse:
        if not self.api_key:
            return InferenceResponse(
                ok=False,
                provider=self.provider_name,
                model=model,
                error="OpenAI API key is not configured.",
                error_code="NOT_CONFIGURED",
            )
        if cancel_event and cancel_event.is_set():
            return InferenceResponse(ok=False, provider=self.provider_name, model=model, error="Cancelled.", error_code="CANCELLED")
        started = time.perf_counter()
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            resp = self._request("POST", f"{self.base_url}/chat/completions", headers=self._headers(), json=payload, timeout=timeout_sec)
            if resp.status_code != 200:
                return _http_error_response(self.provider_name, model, resp, started)
            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            text = str((choice.get("message") or {}).get("content", "") or "")
            u = data.get("usage") or {}
            pt = int(u.get("prompt_tokens") or 0)
            ct = int(u.get("completion_tokens") or 0)
            tt = int(u.get("total_tokens") or (pt + ct))
            return InferenceResponse(
                ok=True,
                provider=self.provider_name,
                model=model,
                text=text,
                finish_reason=choice.get("finish_reason"),
                usage=TokenUsage(
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    total_tokens=tt,
                    estimated_cost_usd=estimate_cost_usd(model, pt, ct),
                ),
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
        except Exception as exc:
            return InferenceResponse(
                ok=False,
                provider=self.provider_name,
                model=model,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                error=f"OpenAI request failed: {exc}",
                error_code="PROVIDER_UNAVAILABLE",
            )

    def generate_stream(
        self,
        messages: List[ChatMessage],
        *,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        timeout_sec: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[StreamChunk]:
        if not self.api_key:
            yield StreamChunk(provider=self.provider_name, model=model, done=True, error="OpenAI API key not configured.")
            return
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": True,
        }
        try:
            client = self._get_client()
            with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
                timeout=timeout_sec if timeout_sec is not None else self.timeout_sec,
            ) as resp:
                if resp.status_code != 200:
                    yield StreamChunk(provider=self.provider_name, model=model, done=True, error=f"OpenAI HTTP {resp.status_code}")
                    return
                for line in resp.iter_lines():
                    if cancel_event and cancel_event.is_set():
                        yield StreamChunk(provider=self.provider_name, model=model, done=True, error="Cancelled")
                        return
                    if not line or not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if raw == "[DONE]":
                        yield StreamChunk(provider=self.provider_name, model=model, done=True)
                        return
                    obj = json.loads(raw)
                    choice = (obj.get("choices") or [{}])[0]
                    delta = str((choice.get("delta") or {}).get("content") or "")
                    if delta:
                        yield StreamChunk(provider=self.provider_name, model=model, delta=delta, done=False)
        except Exception as exc:
            yield StreamChunk(provider=self.provider_name, model=model, done=True, error=f"OpenAI stream failed: {exc}")


class GeminiProvider(BaseModelProvider):
    """Google Gemini REST API adapter (x-goog-api-key header)."""

    provider_name = "gemini"
    is_local = False

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_sec: float = 45.0,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        super().__init__(timeout_sec=timeout_sec, transport=transport)
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")

    def _headers(self) -> Dict[str, str]:
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def list_models(self) -> List[str]:
        if not self.api_key:
            return []
        resp = self._request("GET", f"{self.base_url}/models", headers=self._headers(), timeout=min(self.timeout_sec, 8.0))
        resp.raise_for_status()
        out = []
        for m in resp.json().get("models", []):
            name = str(m.get("name", "")).removeprefix("models/")
            methods = m.get("supportedGenerationMethods") or []
            if name and ("generateContent" in methods or not methods):
                out.append(name)
        return out

    def check_availability(self) -> ProviderAvailability:
        if not self.api_key:
            return ProviderAvailability(
                provider=self.provider_name,
                available=False,
                configured=False,
                detail="GEMINI_API_KEY is not configured.",
                error_code="NOT_CONFIGURED",
            )
        started = time.perf_counter()
        try:
            models = self.list_models()
            return ProviderAvailability(
                provider=self.provider_name,
                available=True,
                configured=True,
                models=models[:30],
                detail=f"Connected to Google Gemini ({len(models)} models discovered).",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
        except Exception as exc:
            return ProviderAvailability(
                provider=self.provider_name,
                available=False,
                configured=True,
                detail=f"Gemini connection test failed: {exc}",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                error_code=_classify_probe_exception(exc),
            )

    def _build_body(self, messages: List[ChatMessage], temperature: float, max_tokens: int, json_mode: bool) -> Dict[str, Any]:
        system_parts = [m.content for m in messages if m.role == "system"]
        contents = [
            {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
            for m in messages
            if m.role != "system"
        ]
        gen_cfg: Dict[str, Any] = {"temperature": float(temperature), "maxOutputTokens": int(max_tokens)}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        body: Dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return body

    def generate(
        self,
        messages: List[ChatMessage],
        *,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
        timeout_sec: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> InferenceResponse:
        if not self.api_key:
            return InferenceResponse(
                ok=False,
                provider=self.provider_name,
                model=model,
                error="Gemini API key is not configured.",
                error_code="NOT_CONFIGURED",
            )
        if cancel_event and cancel_event.is_set():
            return InferenceResponse(ok=False, provider=self.provider_name, model=model, error="Cancelled.", error_code="CANCELLED")
        started = time.perf_counter()
        model_id = model.removeprefix("models/")
        body = self._build_body(messages, temperature, max_tokens, json_mode)
        try:
            resp = self._request(
                "POST",
                f"{self.base_url}/models/{model_id}:generateContent",
                headers=self._headers(),
                json=body,
                timeout=timeout_sec,
            )
            if resp.status_code != 200:
                return _http_error_response(self.provider_name, model_id, resp, started)
            data = resp.json()
            cand = (data.get("candidates") or [{}])[0]
            parts = (cand.get("content") or {}).get("parts") or []
            text = "".join(str(p.get("text", "")) for p in parts)
            um = data.get("usageMetadata") or {}
            pt = int(um.get("promptTokenCount") or 0)
            ct = int(um.get("candidatesTokenCount") or 0)
            tt = int(um.get("totalTokenCount") or (pt + ct))
            return InferenceResponse(
                ok=True,
                provider=self.provider_name,
                model=model_id,
                text=text,
                finish_reason=cand.get("finishReason"),
                usage=TokenUsage(
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    total_tokens=tt,
                    estimated_cost_usd=estimate_cost_usd(model_id, pt, ct),
                ),
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
        except Exception as exc:
            return InferenceResponse(
                ok=False,
                provider=self.provider_name,
                model=model_id,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                error=f"Gemini request failed: {exc}",
                error_code="PROVIDER_UNAVAILABLE",
            )


class AnthropicProvider(BaseModelProvider):
    """Anthropic Messages REST API adapter."""

    provider_name = "anthropic"
    is_local = False

    DEFAULT_MODELS = [
        "claude-3-5-sonnet-latest",
        "claude-3-5-haiku-latest",
        "claude-3-7-sonnet-latest",
    ]

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.anthropic.com/v1",
        timeout_sec: float = 45.0,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        super().__init__(timeout_sec=timeout_sec, transport=transport)
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")

    def _headers(self) -> Dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

    def list_models(self) -> List[str]:
        if not self.api_key:
            return []
        try:
            resp = self._request("GET", f"{self.base_url}/models", headers=self._headers(), timeout=min(self.timeout_sec, 8.0))
            if resp.status_code == 200:
                ids = [str(m["id"]) for m in resp.json().get("data", []) if m.get("id")]
                if ids:
                    return ids
        except Exception:
            pass
        return list(self.DEFAULT_MODELS)

    def check_availability(self) -> ProviderAvailability:
        if not self.api_key:
            return ProviderAvailability(
                provider=self.provider_name,
                available=False,
                configured=False,
                detail="ANTHROPIC_API_KEY is not configured.",
                error_code="NOT_CONFIGURED",
            )
        started = time.perf_counter()
        try:
            resp = self._request("GET", f"{self.base_url}/models", headers=self._headers(), timeout=min(self.timeout_sec, 8.0))
            if resp.status_code in (401, 403):
                return ProviderAvailability(
                    provider=self.provider_name,
                    available=False,
                    configured=True,
                    detail=f"Anthropic rejected credentials (HTTP {resp.status_code}).",
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    error_code="AUTH_ERROR",
                )
            resp.raise_for_status()
            models = [str(m["id"]) for m in resp.json().get("data", []) if m.get("id")] or list(self.DEFAULT_MODELS)
            return ProviderAvailability(
                provider=self.provider_name,
                available=True,
                configured=True,
                models=models,
                detail=f"Connected to Anthropic ({len(models)} models).",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
        except Exception as exc:
            return ProviderAvailability(
                provider=self.provider_name,
                available=False,
                configured=True,
                detail=f"Anthropic connection test failed: {exc}",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                error_code=_classify_probe_exception(exc),
            )

    def generate(
        self,
        messages: List[ChatMessage],
        *,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
        timeout_sec: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> InferenceResponse:
        if not self.api_key:
            return InferenceResponse(
                ok=False,
                provider=self.provider_name,
                model=model,
                error="Anthropic API key is not configured.",
                error_code="NOT_CONFIGURED",
            )
        if cancel_event and cancel_event.is_set():
            return InferenceResponse(ok=False, provider=self.provider_name, model=model, error="Cancelled.", error_code="CANCELLED")
        started = time.perf_counter()
        system_prompt = "\n\n".join(m.content for m in messages if m.role == "system")
        convo = [
            {"role": m.role if m.role in ("user", "assistant") else "user", "content": m.content}
            for m in messages
            if m.role != "system"
        ]
        payload: Dict[str, Any] = {
            "model": model,
            "messages": convo,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        if system_prompt:
            payload["system"] = system_prompt
        try:
            resp = self._request("POST", f"{self.base_url}/messages", headers=self._headers(), json=payload, timeout=timeout_sec)
            if resp.status_code != 200:
                return _http_error_response(self.provider_name, model, resp, started)
            data = resp.json()
            text = "".join(
                str(block.get("text", ""))
                for block in (data.get("content") or [])
                if block.get("type") == "text"
            )
            u = data.get("usage") or {}
            pt = int(u.get("input_tokens") or 0)
            ct = int(u.get("output_tokens") or 0)
            return InferenceResponse(
                ok=True,
                provider=self.provider_name,
                model=model,
                text=text,
                finish_reason=data.get("stop_reason"),
                usage=TokenUsage(
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    total_tokens=pt + ct,
                    estimated_cost_usd=estimate_cost_usd(model, pt, ct),
                ),
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
        except Exception as exc:
            return InferenceResponse(
                ok=False,
                provider=self.provider_name,
                model=model,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                error=f"Anthropic request failed: {exc}",
                error_code="PROVIDER_UNAVAILABLE",
            )
