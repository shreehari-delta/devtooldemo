"""Deterministic Zero-Secret Context Firewall for masking credentials before external/RAG lookup."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple


@dataclass
class SecretRedaction:
    placeholder: str
    kind: str
    line: int
    preview_redacted: str


_SECRET_PATTERNS: Tuple[Tuple[str, str, re.Pattern[str]], ...] = (
    ("PRIVATE_KEY", "SECRET_PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----")),
    ("CONN_STR", "SECRET_CONN_STR", re.compile(r"\b(?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis|amqp|mssql)://[^\s\"'`;]+", re.IGNORECASE)),
    ("AWS_KEY", "SECRET_API_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GITHUB_TOKEN", "SECRET_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("GOOGLE_API_KEY", "SECRET_API_KEY", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("SLACK_TOKEN", "SECRET_TOKEN", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b")),
    ("OPENAI_OR_SK_KEY", "SECRET_API_KEY", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9\-_]{16,}\b")),
    ("JWT", "SECRET_TOKEN", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b")),
    (
        "HARDCODED_PASSWORD",
        "SECRET_PASSWORD",
        re.compile(r'(?i)\b(?:password|passwd|pwd|db_pass|secret_key|client_secret)\s*=\s*"([^"\n]{4,})"'),
    ),
    (
        "HARDCODED_API_OR_TOKEN",
        "SECRET_API_KEY",
        re.compile(r'(?i)\b(?:api_key|apikey|access_token|auth_token|bearer_token|secret)\s*=\s*"([^"\n]{6,})"'),
    ),
)

_HIGH_ENTROPY_LITERAL = re.compile(r'"([A-Za-z0-9+/=_\-]{20,})"')


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: Dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _line_for_offset(text: str, offset: int) -> int:
    return text[:offset].count("\n") + 1


def _redact_preview(raw: str) -> str:
    if len(raw) <= 6:
        return "***"
    return f"{raw[:3]}...{raw[-2:]}"


def sanitize_context(text: str) -> Dict[str, Any]:
    """Deterministically mask API keys, tokens, passwords, connection strings, and high-entropy secrets."""
    if not text:
        return {
            "sanitized_text": "",
            "had_secrets": False,
            "masked_count": 0,
            "findings": [],
        }

    sanitized = text
    counters: Dict[str, int] = {}
    findings: List[SecretRedaction] = []

    def next_placeholder(tag: str) -> str:
        counters[tag] = counters.get(tag, 0) + 1
        return f"<{tag}_{counters[tag]}>"

    for kind, tag, pattern in _SECRET_PATTERNS:
        matches = list(pattern.finditer(sanitized))
        # Replace in reverse order so offsets stay valid
        for m in reversed(matches):
            if m.lastindex and m.lastindex >= 1:
                secret_val = m.group(1)
                start, end = m.span(1)
            else:
                secret_val = m.group(0)
                start, end = m.span(0)
            if secret_val.startswith("<SECRET_"):
                continue
            placeholder = next_placeholder(tag)
            line_no = _line_for_offset(sanitized, start)
            findings.append(
                SecretRedaction(
                    placeholder=placeholder,
                    kind=kind,
                    line=line_no,
                    preview_redacted=_redact_preview(secret_val),
                )
            )
            sanitized = sanitized[:start] + placeholder + sanitized[end:]

    # High-entropy string literal pass (e.g. random keys assigned to generic variables)
    ent_matches = list(_HIGH_ENTROPY_LITERAL.finditer(sanitized))
    for m in reversed(ent_matches):
        val = m.group(1)
        if val.startswith("<SECRET_") or "/" in val[:4] or " " in val:
            continue
        if _shannon_entropy(val) >= 3.85 and any(c.isdigit() for c in val) and any(c.isalpha() for c in val):
            placeholder = next_placeholder("SECRET_HIGH_ENTROPY")
            line_no = _line_for_offset(sanitized, m.start(1))
            findings.append(
                SecretRedaction(
                    placeholder=placeholder,
                    kind="HIGH_ENTROPY_SECRET",
                    line=line_no,
                    preview_redacted=_redact_preview(val),
                )
            )
            sanitized = sanitized[: m.start(1)] + placeholder + sanitized[m.end(1) :]

    findings.sort(key=lambda f: (f.line, f.placeholder))
    return {
        "sanitized_text": sanitized,
        "had_secrets": len(findings) > 0,
        "masked_count": len(findings),
        "findings": [asdict(f) for f in findings],
    }
