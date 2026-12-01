"""Semantic Candidate Validator & Whitespace-Only Optimization Blocker.

Validates candidate repairs against original source using:
1. Normalized source comparison
2. AST comparison (Python ast.dump / Tree-sitter C/C++ structure)
3. Token-level comparison (ignoring whitespace/indentation/newlines/comments)
4. Structural diff counting
5. Semantic pattern delta classification
6. Formatting-only / blank-line no-op rejection
"""

from __future__ import annotations

import ast
import difflib
import io
import re
import tokenize
from pathlib import Path
from typing import Any, Dict, List


def normalize_line_endings(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _python_semantic_tokens(source: str, *, include_comments: bool = False) -> Optional[List[tuple[int, str]]]:
    try:
        tokens: List[tuple[int, str]] = []
        skip_types = {
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.ENCODING,
        }
        if hasattr(tokenize, "TYPE_COMMENT"):
            skip_types.add(tokenize.TYPE_COMMENT)
        if not include_comments:
            skip_types.add(tokenize.COMMENT)
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type in skip_types or tok.type == tokenize.ENDMARKER:
                continue
            tokens.append((tok.type, tok.string))
        return tokens
    except Exception:
        return None


def _python_ast_signature(source: str) -> Optional[str]:
    try:
        tree = ast.parse(source)
        return ast.dump(tree, annotate_fields=True, include_attributes=False)
    except SyntaxError:
        return None


def _generic_tokens(source: str) -> List[str]:
    # Strip C/JS style comments and collapse whitespace into code tokens
    no_block = re.sub(r"/\*[\s\S]*?\*/", " ", source)
    no_line = re.sub(r"//.*$", " ", no_block, flags=re.MULTILINE)
    return re.findall(r"[A-Za-z_]\w*|\d+|[^\sA-Za-z0-9_]", no_line)


def analyze_semantic_diff(
    original_source: str,
    candidate_source: str,
    *,
    filename: str = "code.py",
    allow_formatting_only: bool = False,
) -> Dict[str, Any]:
    """Compare original vs candidate source and strictly detect blank-line / whitespace-only no-op diffs."""
    orig_norm = normalize_line_endings(original_source)
    cand_norm = normalize_line_endings(candidate_source)

    orig_nonempty = [ln.strip() for ln in orig_norm.splitlines() if ln.strip()]
    cand_nonempty = [ln.strip() for ln in cand_norm.splitlines() if ln.strip()]

    raw_identical = orig_norm.strip() == cand_norm.strip()
    normalized_lines_equal = orig_nonempty == cand_nonempty

    ext = Path(filename).suffix.lower()
    ast_orig: str | None = None
    ast_cand: str | None = None
    ast_equal: Optional[bool] = None
    tokens_equal: bool = False

    if ext == ".py":
        ast_orig = _python_ast_signature(orig_norm)
        ast_cand = _python_ast_signature(cand_norm)
        if ast_orig is not None and ast_cand is not None:
            ast_equal = ast_orig == ast_cand
        tok_o = _python_semantic_tokens(orig_norm)
        tok_c = _python_semantic_tokens(cand_norm)
        if tok_o is not None and tok_c is not None:
            tokens_equal = tok_o == tok_c
        else:
            tokens_equal = _generic_tokens(orig_norm) == _generic_tokens(cand_norm)
    elif ext in {".c", ".h", ".cpp", ".cc", ".cxx", ".hpp"}:
        try:
            from backend.app.pipeline.ts_parser import parse_source_tree

            t_o, _, _ = parse_source_tree(orig_norm, "cpp" if "pp" in ext else "c")
            t_c, _, _ = parse_source_tree(cand_norm, "cpp" if "pp" in ext else "c")
            if not t_o.root_node.has_error and not t_c.root_node.has_error:
                ast_equal = str(t_o.root_node) == str(t_c.root_node) and _generic_tokens(orig_norm) == _generic_tokens(cand_norm)
        except Exception:
            pass
        tokens_equal = _generic_tokens(orig_norm) == _generic_tokens(cand_norm)
    else:
        tokens_equal = _generic_tokens(orig_norm) == _generic_tokens(cand_norm)

    formatting_only = raw_identical or normalized_lines_equal or (tokens_equal and (ast_equal is not False))

    diff_lines = list(
        difflib.unified_diff(
            orig_norm.splitlines(),
            cand_norm.splitlines(),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            lineterm="",
            n=3,
        )
    )
    added_nonempty = sum(1 for l in diff_lines if l.startswith("+") and not l.startswith("+++") and l[1:].strip())
    removed_nonempty = sum(1 for l in diff_lines if l.startswith("-") and not l.startswith("---") and l[1:].strip())

    semantic_changes: List[str] = []
    if not formatting_only:
        if "execute(" in cand_norm and "?" in cand_norm and "?" not in orig_norm:
            semantic_changes.append("Parameterized SQL query placeholders introduced")
        if ("try:" in cand_norm and "finally:" in cand_norm) and "finally:" not in orig_norm:
            semantic_changes.append("Exception-safe cleanup block (`try/finally`) added")
        if ("if " in cand_norm and orig_norm.count("if ") < cand_norm.count("if ")):
            semantic_changes.append("Conditional boundary / edge-case guard added")
        if "raise " in cand_norm and orig_norm.count("raise ") < cand_norm.count("raise "):
            semantic_changes.append("Explicit validation error handling added")
        if not semantic_changes and (added_nonempty > 0 or removed_nonempty > 0):
            semantic_changes.append(f"Structural code delta (+{added_nonempty}/-{removed_nonempty} non-empty lines)")

    is_noop = formatting_only and not allow_formatting_only
    rejection_reason = None
    if is_noop:
        rejection_reason = (
            "Candidate rejected: contains only whitespace, indentation, blank-line, or formatting differences without semantic or behavioral code changes."
        )

    return {
        "file": filename,
        "raw_identical": raw_identical,
        "normalized_lines_equal": normalized_lines_equal,
        "ast_equal": ast_equal,
        "tokens_equal": tokens_equal,
        "formatting_only": formatting_only,
        "is_noop": is_noop,
        "added_non_empty_lines": added_nonempty,
        "removed_non_empty_lines": removed_nonempty,
        "semantic_changes": semantic_changes,
        "rejection_reason": rejection_reason,
    }
