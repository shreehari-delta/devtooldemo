"""Read-only PR Security Replay Card exporter (Markdown, self-contained HTML, and optional AES-GCM bundle)."""

from __future__ import annotations

import base64
import html
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def build_replay_card_markdown(
    *,
    title: str = "CausalGate PR Security Replay Card",
    language: str = "c",
    model_name: str = "causalgate",
    vulnerable_probability: float,
    patched_probability: Optional[float] = None,
    vulnerable_verdict: str,
    patched_verdict: Optional[str] = None,
    suspicious_lines: Optional[List[int]] = None,
    cwe_hints: Optional[List[str]] = None,
    redline_diff: Optional[List[Dict[str, Any]]] = None,
    secrets_masked: int = 0,
    trust_boundary: str = "ON-DEVICE",
    inference_engine: str = "onnxruntime",
) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    cwe_str = ", ".join(cwe_hints) if cwe_hints else "None"
    lines_str = ", ".join(f"L{ln}" for ln in (suspicious_lines or [])) or "None isolated"
    diff_block = "\n".join(str(d.get("text", "")) for d in (redline_diff or [])) or "(No diff supplied)"

    score_line = f"- **Initial Scan ({model_name} / {inference_engine})**: `{(vulnerable_probability * 100):.2f}%` (`{vulnerable_verdict}`)"
    if patched_probability is not None and patched_verdict is not None:
        score_line += (
            f"\n- **Post-Patch Verification**: `{(patched_probability * 100):.2f}%` "
            f"(`{patched_verdict}`)"
        )

    return (
        f"## {title}\n"
        f"> Read-only verification snapshot · Generated {ts} · Trust Boundary: **{trust_boundary}**\n\n"
        f"{score_line}\n"
        f"- **Language**: `{language}`\n"
        f"- **CWE Hints**: `{cwe_str}`\n"
        f"- **Counterfactual / Flagged Lines**: `{lines_str}`\n"
        f"- **Zero-Secret Context Firewall**: `{secrets_masked}` secret literal(s) redacted prior to review\n\n"
        f"### Verified Redline Diff\n"
        f"```diff\n{diff_block}\n```\n"
    )


def build_replay_card_html(
    *,
    title: str = "CausalGate PR Security Replay Card",
    markdown_summary: str,
    vulnerable_probability: float,
    patched_probability: Optional[float],
    vulnerable_verdict: str,
    patched_verdict: Optional[str],
    redline_diff: Optional[List[Dict[str, Any]]] = None,
    trust_boundary: str = "ON-DEVICE",
) -> str:
    esc = html.escape
    diff_rows = []
    for d in redline_diff or []:
        kind = str(d.get("kind", "ctx"))
        color = "#10B981" if kind == "add" else "#F43F5E" if kind == "del" else "#38BDF8" if kind == "hdr" else "#91A1B8"
        diff_rows.append(f'<div style="color:{color};white-space:pre;">{esc(str(d.get("text", "")))}</div>')
    diff_html = "\n".join(diff_rows) or '<div style="color:#91A1B8;">No diff supplied.</div>'

    after_badge = (
        f'<span style="color:#10B981;font-weight:700;">After: {(patched_probability * 100):.1f}% ({esc(patched_verdict or "")})</span>'
        if patched_probability is not None
        else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>{esc(title)}</title>
</head>
<body style="margin:0;padding:24px;background:#090D14;color:#E7EDF6;font-family:Inter,system-ui,sans-serif;">
  <div style="max-width:860px;margin:0 auto;border:1px solid #233248;border-radius:12px;background:#0D1420;padding:20px;">
    <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #233248;padding-bottom:12px;">
      <h1 style="margin:0;font-size:18px;color:#38BDF8;">{esc(title)}</h1>
      <span style="border:1px solid #10B981;border-radius:999px;padding:3px 10px;font-size:11px;font-family:monospace;color:#10B981;">{esc(trust_boundary)}</span>
    </div>
    <div style="display:flex;gap:18px;margin:14px 0;font-family:monospace;font-size:13px;">
      <span style="color:#F43F5E;font-weight:700;">Before: {(vulnerable_probability * 100):.1f}% ({esc(vulnerable_verdict)})</span>
      {after_badge}
    </div>
    <h2 style="font-size:13px;color:#91A1B8;text-transform:uppercase;margin:16px 0 8px;">Verified Diff Snapshot</h2>
    <div style="background:#090D14;border:1px solid #233248;border-radius:8px;padding:12px;font-family:monospace;font-size:12px;overflow-x:auto;">
      {diff_html}
    </div>
    <details style="margin-top:16px;">
      <summary style="cursor:pointer;color:#91A1B8;font-size:12px;">Markdown Export</summary>
      <pre style="background:#090D14;border:1px solid #233248;border-radius:8px;padding:12px;font-size:11px;overflow-x:auto;color:#E7EDF6;">{esc(markdown_summary)}</pre>
    </details>
  </div>
</body>
</html>"""


def encrypt_replay_bundle(payload_text: str) -> Dict[str, str]:
    """Encrypt an exported Replay Card using ephemeral AES-256-GCM key for optional zero-knowledge share."""
    key = os.urandom(32)
    nonce = os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, payload_text.encode("utf-8"), associated_data=b"causalgate-replay-v1")
    return {
        "cipher": "AES-256-GCM",
        "iv_b64": base64.b64encode(nonce).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
        "decryption_key_b64": base64.b64encode(key).decode("ascii"),
    }
