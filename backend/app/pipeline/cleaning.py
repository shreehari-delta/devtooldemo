"""Source code cleaning, comment stripping with line preservation, and hashing."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import List, Tuple


FLAW_PATTERN = re.compile(r"\bFLAW\b", re.IGNORECASE)
FIX_PATTERN = re.compile(r"\bFIX\b", re.IGNORECASE)


@dataclass
class CleanedSource:
    """Cleaned C/C++ source with preserved line alignment and extracted annotations."""

    original_source: str
    cleaned_source: str
    normalized_hash: str
    flaw_lines: List[int] = field(default_factory=list)
    fix_lines: List[int] = field(default_factory=list)
    comment_count: int = 0


def strip_comments_preserve_lines(source: str) -> Tuple[str, List[int], List[int], int]:
    """Strip C/C++ comments while preserving exact line numbers and string literals.

    Every non-newline character inside a comment is replaced with a space so that
    1-based line numbers (and column indices) remain identical to the original source.
    """
    n = len(source)
    out: List[str] = []
    i = 0
    line = 1
    in_string = False
    in_char = False
    flaw_lines: List[int] = []
    fix_lines: List[int] = []
    comment_count = 0

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                if source[i + 1] == "\n":
                    line += 1
                i += 2
                continue
            if ch == '"':
                in_string = False
            elif ch == "\n":
                line += 1
                in_string = False
            i += 1
            continue

        if in_char:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                if source[i + 1] == "\n":
                    line += 1
                i += 2
                continue
            if ch == "'":
                in_char = False
            elif ch == "\n":
                line += 1
                in_char = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == "'":
            in_char = True
            out.append(ch)
            i += 1
            continue

        # Single-line comment // ...
        if ch == "/" and nxt == "/":
            comment_count += 1
            start = i
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            comment_text = source[start:i]
            if FLAW_PATTERN.search(comment_text):
                flaw_lines.append(line)
            if FIX_PATTERN.search(comment_text):
                fix_lines.append(line)
            continue

        # Block comment /* ... */
        if ch == "/" and nxt == "*":
            comment_count += 1
            start_line = line
            start = i
            out.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                if source[i] == "\n":
                    out.append("\n")
                    line += 1
                else:
                    out.append(" ")
                i += 1
            comment_text = source[start:i]
            if FLAW_PATTERN.search(comment_text):
                flaw_lines.append(start_line)
            if FIX_PATTERN.search(comment_text):
                fix_lines.append(start_line)
            continue

        if ch == "\n":
            line += 1
        out.append(ch)
        i += 1

    return "".join(out), sorted(set(flaw_lines)), sorted(set(fix_lines)), comment_count


def normalize_for_hashing(source: str) -> str:
    """Collapse whitespace runs for SHA-256 exact deduplication."""
    return re.sub(r"\s+", " ", source).strip()


def clean_source(source: str, *, strip_comments: bool = True) -> CleanedSource:
    """Clean C/C++ source code without mutating line numbers."""
    if strip_comments:
        cleaned, flaw_lines, fix_lines, comment_count = strip_comments_preserve_lines(source)
    else:
        _, flaw_lines, fix_lines, comment_count = strip_comments_preserve_lines(source)
        cleaned = source

    norm = normalize_for_hashing(cleaned)
    digest = hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()
    return CleanedSource(
        original_source=source,
        cleaned_source=cleaned,
        normalized_hash=digest,
        flaw_lines=flaw_lines,
        fix_lines=fix_lines,
        comment_count=comment_count,
    )


def detect_cpp_language(source: str, hint: str | None = None) -> str:
    """Heuristically classify source as 'c' or 'cpp' unless explicitly valid."""
    if hint and hint.lower() in {"c", "cpp", "c++"}:
        return "cpp" if hint.lower() == "c++" else hint.lower()
    cpp_markers = (
        "namespace ",
        "class ",
        "template<",
        "template <",
        "std::",
        "nullptr",
        "cout",
        "cin",
        "public:",
        "private:",
        "protected:",
        "virtual ",
        "new ",
        "delete ",
        "try {",
        "catch (",
        "catch(",
        "#include <iostream>",
        "#include <vector>",
        "#include <string>",
        "#include <memory>",
    )
    for marker in cpp_markers:
        if marker in source:
            return "cpp"
    return "c"
