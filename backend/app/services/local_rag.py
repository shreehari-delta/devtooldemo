"""Local-first BM25 Markdown RAG over CWE/CVE advisories + optional Ollama adapter."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from backend.app.config import settings
from backend.app.services.secret_firewall import sanitize_context


_SEED_ADVISORIES: Dict[str, str] = {
    "CWE-787.md": (
        "# CWE-787: Out-of-bounds Write\n\n"
        "Unbounded copies (`strcpy`, `strcat`, `sprintf`, unchecked `memcpy`) write past fixed stack/heap buffers.\n"
        "Remediation: Replace with `snprintf(dst, sizeof(dst), \"%s\", src)` or validate `len < dst_cap` before copy.\n"
    ),
    "CWE-416.md": (
        "# CWE-416: Use After Free\n\n"
        "Accessing heap memory through a pointer or alias after `free()` corrupts heap state or leaks data.\n"
        "Remediation: Assign `ptr = NULL;` immediately after `free(ptr)` and enforce single ownership across branches.\n"
    ),
    "CWE-415.md": (
        "# CWE-415: Double Free\n\n"
        "Calling `free()` twice on the same allocation without an intervening reallocation corrupts allocator freelists.\n"
        "Remediation: Nullify pointers after `free()` and ensure mutually exclusive error-cleanup paths.\n"
    ),
    "CWE-476.md": (
        "# CWE-476: NULL Pointer Dereference\n\n"
        "Dereferencing results of `malloc`, `calloc`, `realloc`, or `fopen` without checking for `NULL` causes crashes.\n"
        "Remediation: Guard with `if (ptr == NULL) return ...;` before reading or writing through `ptr`.\n"
    ),
    "CWE-190.md": (
        "# CWE-190: Integer Overflow in Allocation\n\n"
        "Unchecked `count * sizeof(T)` arithmetic can wrap around, yielding an undersized heap allocation.\n"
        "Remediation: Check `count > SIZE_MAX / sizeof(T)` or use overflow-checked `calloc(count, sizeof(T))`.\n"
    ),
    "CWE-134.md": (
        "# CWE-134: Externally-Controlled Format String\n\n"
        "Passing a variable directly to `printf(msg)` or `fprintf(f, msg)` allows format specifier injection (`%n`, `%x`).\n"
        "Remediation: Always pass a constant literal format string: `printf(\"%s\", msg)`.\n"
    ),
}


def ensure_seed_advisories(advisories_dir: Optional[Path] = None) -> Path:
    adir = advisories_dir or settings.advisories_dir
    adir.mkdir(parents=True, exist_ok=True)
    for fname, content in _SEED_ADVISORIES.items():
        p = adir / fname
        if not p.exists():
            p.write_text(content, encoding="utf-8")
    return adir


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class LocalBM25Store:
    """Zero-external-API BM25 retriever over local Markdown advisory chunks."""

    def __init__(self, advisories_dir: Optional[Path] = None) -> None:
        self.advisories_dir = ensure_seed_advisories(advisories_dir)
        self.chunks: List[Dict[str, str]] = []
        self._doc_freqs: Dict[str, int] = {}
        self._doc_tokens: List[List[str]] = []
        self._avg_len: float = 1.0
        self.reload()

    def reload(self) -> None:
        self.chunks = []
        self._doc_tokens = []
        self._doc_freqs = {}

        for md_path in sorted(self.advisories_dir.glob("*.md")):
            raw = md_path.read_text(encoding="utf-8", errors="replace")
            sections = [s.strip() for s in re.split(r"\n(?=# )", raw) if s.strip()]
            for idx, sec in enumerate(sections):
                toks = _tokenize(sec)
                if not toks:
                    continue
                self.chunks.append(
                    {
                        "id": f"{md_path.stem}#{idx}",
                        "source_file": md_path.name,
                        "content": sec[:900],
                    }
                )
                self._doc_tokens.append(toks)
                for term in set(toks):
                    self._doc_freqs[term] = self._doc_freqs.get(term, 0) + 1

        if self._doc_tokens:
            self._avg_len = sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)
        else:
            self._avg_len = 1.0

    def query(self, query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []
        q_tokens = _tokenize(query_text)
        if not q_tokens:
            return []

        n_docs = len(self.chunks)
        k1 = 1.5
        b = 0.75
        scored: List[Dict[str, Any]] = []

        for idx, doc_toks in enumerate(self._doc_tokens):
            tf_map: Dict[str, int] = {}
            for t in doc_toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            dl = len(doc_toks)
            score = 0.0
            for qt in q_tokens:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self._doc_freqs.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / self._avg_len))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append({**self.chunks[idx], "score": round(score, 4)})

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]


def query_ollama_if_available(prompt: str, timeout_sec: float = 4.0) -> Optional[str]:
    """Query local Ollama server if reachable; returns None cleanly when offline."""
    try:
        resp = httpx.post(
            f"{settings.ollama_url}/api/generate",
            json={
                "model": settings.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1, "num_predict": 220},
            },
            timeout=timeout_sec,
        )
        if resp.status_code == 200:
            data = resp.json()
            text = str(data.get("response", "")).strip()
            return text or None
    except Exception:
        return None
    return None


def selective_rag_lookup(
    *,
    code_slice: str,
    is_flagged: bool,
    cwe_hints: List[str],
    use_ollama: bool = False,
) -> Dict[str, Any]:
    """Trigger local RAG ONLY on flagged subgraphs after passing through Zero-Secret Firewall."""
    if not is_flagged:
        return {
            "triggered": False,
            "reason": "Function not flagged as critical/vulnerable; selective RAG skipped (100% on-device).",
            "provider": "none",
            "sanitized_slice": "",
            "secrets_masked": 0,
            "advisories": [],
            "llm_summary": None,
        }

    fw = sanitize_context(code_slice)
    store = LocalBM25Store()
    query_str = " ".join(cwe_hints) + " " + fw["sanitized_text"][:300]
    advisories = store.query(query_str, top_k=3)

    llm_summary: Optional[str] = None
    provider = "local_bm25"
    if use_ollama:
        adv_ctx = "\n".join(a["content"] for a in advisories)
        prompt = (
            "You are a C/C++ security reviewer. Briefly summarize remediation for this sanitized slice:\n"
            f"{fw['sanitized_text'][:1000]}\nAdvisories:\n{adv_ctx[:1000]}"
        )
        ollama_out = query_ollama_if_available(prompt)
        if ollama_out:
            llm_summary = ollama_out
            provider = "local_ollama+bm25"

    return {
        "triggered": True,
        "reason": "Selective RAG triggered for flagged critical subgraph after secret masking.",
        "provider": provider,
        "sanitized_slice": fw["sanitized_text"],
        "secrets_masked": fw["masked_count"],
        "secret_findings": fw["findings"],
        "advisories": advisories,
        "llm_summary": llm_summary,
    }
