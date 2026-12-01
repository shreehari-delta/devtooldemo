"""Tests for Shared Hybrid AI Execution Layer (Ollama, OpenAI, Gemini, Anthropic, Routing, Settings)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.database import DatabaseManager
from backend.app.hybrid_ai.providers import (
    AnthropicProvider,
    ChatMessage,
    GeminiProvider,
    OllamaProvider,
    OpenAIProvider,
)
from backend.app.hybrid_ai.router import HybridModelRouter, TaskComplexity, classify_task
from backend.app.hybrid_ai.settings_store import AISettingsStore


@pytest.fixture()
def isolated_ai_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import sys

    test_db = DatabaseManager(tmp_path / "ai_test.db")
    cfg_mod = sys.modules["backend.app.config"]
    db_mod = sys.modules["backend.app.database"]
    ss_mod = sys.modules["backend.app.hybrid_ai.settings_store"]
    router_mod = sys.modules["backend.app.hybrid_ai.router"]

    monkeypatch.setattr(cfg_mod.settings, "data_dir", tmp_path)
    monkeypatch.setattr(db_mod, "db", test_db)
    monkeypatch.setattr(ss_mod, "db", test_db)
    store = AISettingsStore()
    monkeypatch.setattr(ss_mod, "settings_store", store)
    monkeypatch.setattr(router_mod, "settings_store", store)
    return store, test_db


def test_ollama_provider_generate_and_stream() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:7b"}]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            if body.get("stream"):
                ndjson = (
                    json.dumps({"message": {"content": "hello "}, "done": False}) + "\n" +
                    json.dumps({"message": {"content": "world"}, "done": True, "prompt_eval_count": 5, "eval_count": 2}) + "\n"
                )
                return httpx.Response(200, text=ndjson)
            return httpx.Response(
                200,
                json={"message": {"content": "ollama ok"}, "done": True, "prompt_eval_count": 10, "eval_count": 4},
            )
        return httpx.Response(404)

    prov = OllamaProvider(transport=httpx.MockTransport(handler))
    av = prov.check_availability()
    assert av.available is True
    assert av.models == ["qwen2.5-coder:7b"]

    res = prov.generate([ChatMessage(role="user", content="hi")], model="qwen2.5-coder:7b")
    assert res.ok is True
    assert res.text == "ollama ok"
    assert res.usage.total_tokens == 14
    assert res.usage.estimated_cost_usd == 0.0

    chunks = list(prov.generate_stream([ChatMessage(role="user", content="hi")], model="qwen2.5-coder:7b"))
    assert "".join(c.delta for c in chunks) == "hello world"
    assert chunks[-1].done is True


def test_cloud_providers_openai_gemini_anthropic() -> None:
    def oa_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}, {"id": "gpt-4o"}]})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "openai reply"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            },
        )

    oa = OpenAIProvider(api_key="sk-test-1234567890", transport=httpx.MockTransport(oa_handler))
    assert oa.check_availability().available is True
    oa_res = oa.generate([ChatMessage(role="user", content="test")], model="gpt-4o-mini")
    assert oa_res.ok and oa_res.text == "openai reply" and oa_res.usage.total_tokens == 18

    def gem_handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("x-goog-api-key") == "AIzaTestKey1234567890"
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "gemini reply"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 5, "totalTokenCount": 13},
            },
        )

    gem = GeminiProvider(api_key="AIzaTestKey1234567890", transport=httpx.MockTransport(gem_handler))
    assert gem.check_availability().available is True
    gem_res = gem.generate([ChatMessage(role="user", content="test")], model="gemini-2.5-flash")
    assert gem_res.ok and gem_res.text == "gemini reply" and gem_res.usage.total_tokens == 13

    def ant_handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("x-api-key") == "sk-ant-test-123456"
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "claude-3-5-sonnet-latest"}]})
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "anthropic reply"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 9, "output_tokens": 7},
            },
        )

    ant = AnthropicProvider(api_key="sk-ant-test-123456", transport=httpx.MockTransport(ant_handler))
    assert ant.check_availability().available is True
    ant_res = ant.generate([ChatMessage(role="user", content="test")], model="claude-3-5-sonnet-latest")
    assert ant_res.ok and ant_res.text == "anthropic reply" and ant_res.usage.total_tokens == 16


def test_router_privacy_redaction_fallback_and_offline_honesty(isolated_ai_db) -> None:
    store, _ = isolated_ai_db
    seen_cloud_prompts: list[str] = []

    def offline_ollama(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    def flaky_openai(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-4o"}]})
        return httpx.Response(500, json={"error": {"message": "upstream failure"}})

    def good_gemini(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"models": [{"name": "models/gemini-2.5-pro", "supportedGenerationMethods": ["generateContent"]}]})
        seen_cloud_prompts.append(req.content.decode())
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "fallback ok"}]}}], "usageMetadata": {"totalTokenCount": 5}},
        )

    r = HybridModelRouter(
        provider_overrides={
            "ollama": OllamaProvider(transport=httpx.MockTransport(offline_ollama)),
            "openai": OpenAIProvider(api_key="sk-test", transport=httpx.MockTransport(flaky_openai)),
            "gemini": GeminiProvider(api_key="AIzaTest", transport=httpx.MockTransport(good_gemini)),
        }
    )

    # 1. Fallback from offline ollama -> failing openai -> healthy gemini + secret redaction!
    secret_prompt = 'api_key = "super_secret_token_value_12345" fix this'
    res = r.generate([ChatMessage(role="user", content=secret_prompt)], task_name="repair_code", require_zero_secret=False)
    assert res.ok is True
    assert res.decision.provider.value == "gemini"
    assert res.redactions_applied >= 1
    assert "super_secret_token_value_12345" not in seen_cloud_prompts[0]
    assert "<SECRET_API_KEY_1>" in seen_cloud_prompts[0]

    # 2. Strict zero-secret mode must block cloud fallback and honestly fail instead of faking!
    blocked = r.generate([ChatMessage(role="user", content="hello")], require_zero_secret=True)
    assert blocked.ok is False
    assert blocked.configuration_issue is not None

    # 3. Settings store encrypts keys and NEVER exposes raw keys via get_public_settings()
    store.update_settings({"openai_api_key": "sk-live-secret-9999", "preference": "cloud_first"})
    pub = store.get_public_settings()
    serialized = json.dumps(pub)
    assert "sk-live-secret-9999" not in serialized
    assert pub["providers"]["openai"]["configured"] is True
    assert pub["providers"]["openai"]["masked_key"] == "sk-l...9999"


def test_task_classification() -> None:
    kind, comp = classify_task("architecture_design", 1200)
    assert kind.value == "architecture"
    assert comp == TaskComplexity.COMPLEX
