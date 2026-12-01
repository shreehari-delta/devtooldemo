"""Normalize CVE / OSV / GHSA JSON payloads into clean local Markdown advisories for BM25 RAG."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from backend.app.config import settings
from backend.app.services.local_rag import ensure_seed_advisories
from backend.app.services.secret_firewall import sanitize_context


def normalize_osv_json_to_markdown(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Convert raw OSV / GHSA / CVE-style dict into clean, sanitized Markdown chunks."""
    raw_id = str(payload.get("id") or payload.get("cve_id") or "ADVISORY-CUSTOM").strip()
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", raw_id)
    summary = str(payload.get("summary") or payload.get("title") or "Security Advisory").strip()
    details = str(payload.get("details") or payload.get("description") or "").strip()

    cwe_ids: List[str] = []
    db_spec = payload.get("database_specific") or {}
    if isinstance(db_spec, dict) and isinstance(db_spec.get("cwe_ids"), list):
        cwe_ids.extend(str(c) for c in db_spec["cwe_ids"])
    if isinstance(payload.get("cwe_ids"), list):
        cwe_ids.extend(str(c) for c in payload["cwe_ids"])
    cwe_line = ", ".join(dict.fromkeys(cwe_ids)) if cwe_ids else "CWE-Unknown"

    refs: List[str] = []
    for r in (payload.get("references") or [])[:5]:
        if isinstance(r, dict) and r.get("url"):
            refs.append(f"- {r['url']}")
        elif isinstance(r, str):
            refs.append(f"- {r}")

    remediation = str(payload.get("remediation") or "Validate bounds, NULL pointers, and allocation lifetimes explicitly.").strip()

    md_raw = (
        f"# {raw_id} — {summary}\n\n"
        f"- **CWE**: {cwe_line}\n\n"
        f"## Details\n{details or 'No narrative details provided.'}\n\n"
        f"## Recommended Remediation\n{remediation}\n\n"
        + ("## References\n" + "\n".join(refs) + "\n" if refs else "")
    )
    fw = sanitize_context(md_raw)
    ensure_seed_advisories()
    out_path = settings.advisories_dir / f"{safe_id}.md"
    out_path.write_text(fw["sanitized_text"], encoding="utf-8")

    return {
        "id": raw_id,
        "filename": out_path.name,
        "path": str(out_path),
        "cwe_ids": cwe_ids,
        "secrets_masked": fw["masked_count"],
        "markdown": fw["sanitized_text"],
    }


def fetch_and_normalize_osv(vuln_id: str, timeout_sec: float = 5.0) -> Dict[str, Any]:
    """Explicit opt-in fetch from public OSV REST API -> local normalized Markdown file."""
    cleaned_id = re.sub(r"[^A-Za-z0-9._-]", "", vuln_id.strip())
    if not cleaned_id:
        raise ValueError("Vulnerability ID cannot be empty.")
    resp = httpx.get(f"https://api.osv.dev/v1/vulns/{cleaned_id}", timeout=timeout_sec)
    resp.raise_for_status()
    return normalize_osv_json_to_markdown(resp.json())


def list_local_advisories() -> List[Dict[str, Any]]:
    ensure_seed_advisories()
    items: List[Dict[str, Any]] = []
    for md_file in sorted(settings.advisories_dir.glob("*.md")):
        text = md_file.read_text(encoding="utf-8", errors="ignore")
        first_line = text.splitlines()[0] if text.splitlines() else md_file.stem
        items.append(
            {
                "filename": md_file.name,
                "title": first_line.lstrip("# ").strip(),
                "bytes": md_file.stat().st_size,
            }
        )
    return items
