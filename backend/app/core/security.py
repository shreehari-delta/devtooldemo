"""Security, input validation, atomic I/O, and safe subprocess helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file incrementally."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_source_input(source: str, language: str) -> str:
    """Validate untrusted C/C++ source code size and language."""
    if language not in {"c", "cpp", "c++"}:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Unsupported language '{language}'. Supported: c, cpp.",
            stage="input_validation",
            status_code=422,
        )
    if not isinstance(source, str) or not source.strip():
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            "Source code must be a non-empty string.",
            stage="input_validation",
            status_code=422,
        )
    byte_len = len(source.encode("utf-8", errors="replace"))
    if byte_len > settings.max_source_bytes:
        raise CausalGateError(
            ErrorCode.RESOURCE_LIMIT_ERROR,
            f"Source size ({byte_len} bytes) exceeds limit ({settings.max_source_bytes} bytes).",
            stage="input_validation",
            status_code=413,
            details={"byte_length": byte_len, "max_bytes": settings.max_source_bytes},
        )
    return "cpp" if language == "c++" else language


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomically write bytes via temporary file in the same directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_path), str(target))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(target: Path, payload: Any, indent: int = 2) -> None:
    """Atomically write JSON with UTF-8 encoding."""
    encoded = json.dumps(payload, indent=indent, default=str).encode("utf-8")
    atomic_write_bytes(target, encoded)


_SENSITIVE_ENV_FRAGMENTS = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PRIVATE_KEY",
    "OPENAI",
    "GEMINI",
    "ANTHROPIC",
    "AWS_",
)


def sanitized_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of os.environ stripped of cloud API keys and credentials."""
    clean: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if any(frag in ku for frag in _SENSITIVE_ENV_FRAGMENTS):
            continue
        clean[k] = v
    clean["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        clean.update(extra)
    return clean
