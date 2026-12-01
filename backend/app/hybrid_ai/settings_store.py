"""Secure AI provider configuration & routing preference store.

API keys are encrypted at rest with AES-256-GCM via cryptography and are NEVER
returned in raw form to any frontend response.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from backend.app.config import settings
from backend.app.database import db

_VALID_ROUTING_MODES = {"auto", "manual"}
_VALID_PREFERENCES = {"local_first", "cloud_first", "local_only"}
_VALID_PRIVACY = {"strict_local", "redacted_cloud", "allow_cloud"}
_VALID_PROVIDERS = {"ollama", "openai", "gemini", "anthropic"}


def _key_file_path() -> Path:
    return settings.data_dir / ".ai_provider_secret.key"


def _load_or_create_secret_key() -> bytes:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    kf = _key_file_path()
    if kf.exists():
        try:
            raw = base64.b64decode(kf.read_text(encoding="utf-8").strip())
            if len(raw) == 32:
                return raw
        except Exception:
            pass
    key = os.urandom(32)
    kf.write_text(base64.b64encode(key).decode("ascii"), encoding="utf-8")
    return key


def _encrypt_secret(secret: str) -> str:
    if not secret:
        return ""
    aes = AESGCM(_load_or_create_secret_key())
    nonce = os.urandom(12)
    ct = aes.encrypt(nonce, secret.encode("utf-8"), associated_data=b"causalgate-ai-key-v1")
    return base64.b64encode(nonce + ct).decode("ascii")


def _decrypt_secret(token: str) -> str:
    if not token:
        return ""
    try:
        blob = base64.b64decode(token)
        nonce, ct = blob[:12], blob[12:]
        aes = AESGCM(_load_or_create_secret_key())
        return aes.decrypt(nonce, ct, associated_data=b"causalgate-ai-key-v1").decode("utf-8")
    except Exception:
        return ""


def _mask_secret(secret: str) -> Optional[str]:
    s = secret.strip()
    if not s:
        return None
    if len(s) <= 8:
        return "***"
    return f"{s[:4]}...{s[-4:]}"


def _default_config() -> Dict[str, Any]:
    return {
        "routing_mode": "auto",
        "preference": "local_first",
        "privacy_mode": "redacted_cloud",
        "manual_provider": None,
        "manual_model": None,
        "ollama_url": settings.ollama_url,
        "ollama_model": settings.ollama_model,
        "openai_model": "gpt-4o-mini",
        "gemini_model": "gemini-2.5-flash",
        "anthropic_model": "claude-3-5-sonnet-latest",
        "timeout_sec": 45.0,
        "max_retries": 2,
        "max_tokens": 4096,
        "max_context_chars": 32000,
        "max_cost_per_task_usd": 0.50,
        "encrypted_keys": {},
    }


class AISettingsStore:
    """Server-side persistent configuration manager for Hybrid AI providers."""

    def load_raw(self) -> Dict[str, Any]:
        cfg = _default_config()
        stored = db.get_ai_config("default")
        if isinstance(stored, dict):
            for k, v in stored.items():
                if k in cfg and v is not None:
                    cfg[k] = v
        return cfg

    def get_api_key(self, provider: str) -> str:
        """Resolve provider API key from encrypted DB config or environment variable."""
        cfg = self.load_raw()
        enc_map = cfg.get("encrypted_keys") or {}
        if provider in enc_map and enc_map[provider]:
            dec = _decrypt_secret(str(enc_map[provider]))
            if dec:
                return dec
        env_candidates = {
            "openai": ("OPENAI_API_KEY",),
            "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            "anthropic": ("ANTHROPIC_API_KEY",),
        }
        for env_name in env_candidates.get(provider, ()):
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        return ""

    def get_public_settings(self) -> Dict[str, Any]:
        """Return settings safe for frontend exposure (API keys strictly masked)."""
        cfg = self.load_raw()
        openai_key = self.get_api_key("openai")
        gemini_key = self.get_api_key("gemini")
        anthropic_key = self.get_api_key("anthropic")
        return {
            "routing_mode": cfg["routing_mode"],
            "preference": cfg["preference"],
            "privacy_mode": cfg["privacy_mode"],
            "manual_provider": cfg["manual_provider"],
            "manual_model": cfg["manual_model"],
            "ollama_url": cfg["ollama_url"],
            "ollama_model": cfg["ollama_model"],
            "openai_model": cfg["openai_model"],
            "gemini_model": cfg["gemini_model"],
            "anthropic_model": cfg["anthropic_model"],
            "timeout_sec": cfg["timeout_sec"],
            "max_retries": cfg["max_retries"],
            "max_tokens": cfg["max_tokens"],
            "max_context_chars": cfg["max_context_chars"],
            "max_cost_per_task_usd": cfg["max_cost_per_task_usd"],
            "providers": {
                "ollama": {"configured": True, "url": cfg["ollama_url"], "model": cfg["ollama_model"]},
                "openai": {"configured": bool(openai_key), "masked_key": _mask_secret(openai_key), "model": cfg["openai_model"]},
                "gemini": {"configured": bool(gemini_key), "masked_key": _mask_secret(gemini_key), "model": cfg["gemini_model"]},
                "anthropic": {"configured": bool(anthropic_key), "masked_key": _mask_secret(anthropic_key), "model": cfg["anthropic_model"]},
            },
        }

    def update_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and persist updated provider configuration and encrypted keys."""
        cfg = self.load_raw()
        enc_map = dict(cfg.get("encrypted_keys") or {})

        if "routing_mode" in updates and updates["routing_mode"] in _VALID_ROUTING_MODES:
            cfg["routing_mode"] = updates["routing_mode"]
        if "preference" in updates and updates["preference"] in _VALID_PREFERENCES:
            cfg["preference"] = updates["preference"]
        if "privacy_mode" in updates and updates["privacy_mode"] in _VALID_PRIVACY:
            cfg["privacy_mode"] = updates["privacy_mode"]
        if "manual_provider" in updates:
            mp = updates["manual_provider"]
            cfg["manual_provider"] = mp if mp in _VALID_PROVIDERS else None
        if "manual_model" in updates:
            cfg["manual_model"] = str(updates["manual_model"]).strip() or None
        for str_key in ("ollama_url", "ollama_model", "openai_model", "gemini_model", "anthropic_model"):
            if str_key in updates and updates[str_key]:
                cfg[str_key] = str(updates[str_key]).strip()
        if "timeout_sec" in updates and updates["timeout_sec"] is not None:
            cfg["timeout_sec"] = max(2.0, min(180.0, float(updates["timeout_sec"])))
        if "max_retries" in updates and updates["max_retries"] is not None:
            cfg["max_retries"] = max(0, min(5, int(updates["max_retries"])))
        if "max_tokens" in updates and updates["max_tokens"] is not None:
            cfg["max_tokens"] = max(128, min(16384, int(updates["max_tokens"])))
        if "max_context_chars" in updates and updates["max_context_chars"] is not None:
            cfg["max_context_chars"] = max(2000, min(128000, int(updates["max_context_chars"])))
        if "max_cost_per_task_usd" in updates and updates["max_cost_per_task_usd"] is not None:
            cfg["max_cost_per_task_usd"] = max(0.0, min(25.0, float(updates["max_cost_per_task_usd"])))

        # Optional API key updates (empty string clears saved key; None leaves unchanged)
        key_fields = {
            "openai_api_key": "openai",
            "gemini_api_key": "gemini",
            "anthropic_api_key": "anthropic",
        }
        for field_name, prov in key_fields.items():
            if field_name in updates and updates[field_name] is not None:
                val = str(updates[field_name]).strip()
                if val == "":
                    enc_map.pop(prov, None)
                else:
                    enc_map[prov] = _encrypt_secret(val)

        cfg["encrypted_keys"] = enc_map
        db.upsert_ai_config("default", cfg)
        return self.get_public_settings()


settings_store = AISettingsStore()
