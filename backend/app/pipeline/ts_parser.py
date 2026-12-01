"""Shared Tree-sitter C/C++ parser helper (avoids circular imports between graph_builder and analyzers)."""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import tree_sitter
import tree_sitter_c
import tree_sitter_cpp
from tree_sitter import Language, Parser

from backend.app.pipeline.cleaning import detect_cpp_language


@lru_cache(maxsize=2)
def _get_language(lang: str) -> Language:
    if lang == "cpp":
        return Language(tree_sitter_cpp.language())
    return Language(tree_sitter_c.language())


def parse_source_tree(source: str, language: str = "c") -> Tuple[tree_sitter.Tree, bytes, str]:
    """Parse C/C++ source with Tree-sitter."""
    lang = detect_cpp_language(source, language)
    ts_lang = _get_language(lang)
    parser = Parser(ts_lang)
    source_bytes = source.encode("utf-8", errors="replace")
    tree = parser.parse(source_bytes)
    return tree, source_bytes, lang
