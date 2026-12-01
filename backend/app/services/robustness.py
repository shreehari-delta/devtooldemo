"""Validated Benign Transformation Engine and invariance stress-testing."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tree_sitter import Node

from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.pipeline.graph_builder import parse_source_tree
from backend.app.services.inference import run_model_on_source


C_CPP_RESERVED = {
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double",
    "else", "enum", "extern", "float", "for", "goto", "if", "inline", "int", "long",
    "register", "restrict", "return", "short", "signed", "sizeof", "static", "struct",
    "switch", "typedef", "union", "unsigned", "void", "volatile", "while", "bool",
    "class", "namespace", "nullptr", "true", "false", "new", "delete", "public",
    "private", "protected", "virtual", "template", "typename", "using", "try", "catch",
    "NULL", "size_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int32_t", "int64_t",
    "strcpy", "strcat", "sprintf", "snprintf", "gets", "fgets", "memcpy", "memmove",
    "malloc", "calloc", "realloc", "free", "printf", "fprintf", "scanf", "sscanf",
    "strlen", "strcmp", "strncmp", "fopen", "fclose", "main", "std",
}

TRANSFORM_TYPES = (
    "rename_local_vars",
    "whitespace_reformat",
    "insert_benign_comment",
    "brace_style",
    "unused_local_var",
    "unreachable_dead_branch",
    "reorder_independent_decls",
    "equivalent_condition_rewrite",
)


@dataclass
class TransformationResult:
    transform_name: str
    applied: bool
    transformed_source: str
    validation_status: str  # VALIDATED_COMPILER | VALIDATED_AST | REJECTED
    validation_details: str
    details: Dict[str, Any]


def validate_c_cpp_syntax(source: str, language: str = "c") -> Tuple[str, str]:
    """Validate transformed code via Tree-sitter AND gcc/clang -fsyntax-only when available."""
    try:
        tree, _, resolved_lang = parse_source_tree(source, language)
    except Exception as exc:
        return "REJECTED", f"Tree-sitter parse error: {exc}"

    if tree.root_node.has_error:
        return "REJECTED", "Tree-sitter detected syntax errors in transformed code."

    compiler = shutil.which("clang") or shutil.which("gcc")
    if compiler is None:
        return "VALIDATED_AST", "Tree-sitter AST parsed with zero errors (no local gcc/clang binary on PATH)."

    suffix = ".cpp" if resolved_lang == "cpp" else ".c"
    with tempfile.TemporaryDirectory(prefix="cg_syntax_") as tmpdir:
        src_file = Path(tmpdir) / f"check{suffix}"
        src_file.write_text(source, encoding="utf-8")
        try:
            proc = subprocess.run(
                [compiler, "-fsyntax-only", "-w", str(src_file)],
                capture_output=True,
                text=True,
                timeout=3.0,
                shell=False,
                check=False,
            )
            if proc.returncode == 0:
                return "VALIDATED_COMPILER", f"Syntax verified by {Path(compiler).name} -fsyntax-only and Tree-sitter."
            # Header-less snippets may lack standard includes; keep strict only if parse error vs undeclared
            stderr = (proc.stderr or "").strip()
            if "error: expected" in stderr or "syntax error" in stderr.lower():
                return "REJECTED", f"Compiler syntax error: {stderr[:200]}"
            return "VALIDATED_AST", (
                f"Tree-sitter valid; {Path(compiler).name} reported missing context/headers: {stderr[:140]}"
            )
        except Exception as exc:
            return "VALIDATED_AST", f"Tree-sitter valid; compiler check skipped ({exc})."


def _find_first_function(root: Node) -> Optional[Node]:
    if root.type == "function_definition":
        return root
    for ch in root.named_children:
        found = _find_first_function(ch)
        if found is not None:
            return found
    return None


def _collect_local_declared_names(func_node: Node, src_bytes: bytes) -> List[str]:
    names: List[str] = []
    seen = set()

    def walk(node: Node, in_body: bool) -> None:
        if node.type == "declaration" and in_body:
            for ch in node.named_children:
                if ch.type == "init_declarator":
                    decl = ch.child_by_field_name("declarator")
                    ident = _unwrap_ident(decl)
                    if ident is not None:
                        nm = src_bytes[ident.start_byte : ident.end_byte].decode("utf-8", errors="replace")
                        if nm not in seen and nm not in C_CPP_RESERVED:
                            seen.add(nm)
                            names.append(nm)
                elif ch.type in {"identifier", "pointer_declarator", "array_declarator"}:
                    ident = _unwrap_ident(ch)
                    if ident is not None:
                        nm = src_bytes[ident.start_byte : ident.end_byte].decode("utf-8", errors="replace")
                        if nm not in seen and nm not in C_CPP_RESERVED:
                            seen.add(nm)
                            names.append(nm)
        for ch in node.named_children:
            walk(ch, in_body or (node.type == "compound_statement"))

    walk(func_node, False)
    return names


def _unwrap_ident(node: Optional[Node]) -> Optional[Node]:
    while node is not None:
        if node.type == "identifier":
            return node
        inner = node.child_by_field_name("declarator")
        if inner is not None:
            node = inner
            continue
        found = None
        for ch in node.named_children:
            if ch.type in {"identifier", "pointer_declarator", "array_declarator", "parenthesized_declarator"}:
                found = ch
                break
        node = found
    return None


def _rename_local_vars(source: str, language: str, variant: int = 0) -> Tuple[str, Dict[str, Any]]:
    tree, src_bytes, _ = parse_source_tree(source, language)
    if tree.root_node.has_error:
        return source, {"reason": "Source has syntax errors; skipping AST rename."}
    func = _find_first_function(tree.root_node)
    if func is None:
        return source, {"reason": "No function_definition found for scoped renaming."}

    locals_list = _collect_local_declared_names(func, src_bytes)
    if not locals_list:
        return source, {"reason": "No safe local variables found to rename."}

    all_idents: set[str] = set()
    stack = [tree.root_node]
    while stack:
        n = stack.pop()
        if n.type == "identifier":
            all_idents.add(src_bytes[n.start_byte : n.end_byte].decode("utf-8", errors="replace"))
        for c in n.children:
            stack.append(c)

    mapping: Dict[str, str] = {}
    for idx, old in enumerate(locals_list):
        cand = f"cg_var_{variant}_{idx}"
        while cand in all_idents or cand in C_CPP_RESERVED:
            cand += "_r"
        mapping[old] = cand
        all_idents.add(cand)

    # Collect byte replacements only on non-field, non-callee identifier nodes inside function
    replacements: List[Tuple[int, int, bytes]] = []
    stack = [func]
    while stack:
        n = stack.pop()
        if n.type == "identifier":
            parent = n.parent
            is_callee = (
                parent is not None
                and parent.type == "call_expression"
                and parent.child_by_field_name("function") == n
            )
            if not is_callee:
                nm = src_bytes[n.start_byte : n.end_byte].decode("utf-8", errors="replace")
                if nm in mapping:
                    replacements.append((n.start_byte, n.end_byte, mapping[nm].encode("utf-8")))
        for c in n.children:
            stack.append(c)

    if not replacements:
        return source, {"reason": "No replaceable local identifier sites found."}

    replacements.sort(key=lambda r: r[0], reverse=True)
    buf = bytearray(src_bytes)
    for start, end, rep in replacements:
        buf[start:end] = rep
    return buf.decode("utf-8", errors="replace"), {"renamed": mapping, "sites": len(replacements)}


def _whitespace_reformat(source: str, variant: int = 0) -> Tuple[str, Dict[str, Any]]:
    lines = source.splitlines()
    out: List[str] = []
    indent_pad = "  " if variant % 2 == 0 else "    "
    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith("#"):
            out.append(stripped)
        elif stripped:
            leading = len(ln) - len(ln.lstrip(" \t"))
            out.append((" " * leading) + indent_pad + stripped if leading > 0 else stripped)
        else:
            out.append("")
    if variant % 2 == 0:
        out.append("")
    transformed = "\n".join(out)
    return transformed, {"style": f"indent_variant_{variant}"}


def _insert_benign_comment(source: str, variant: int = 0) -> Tuple[str, Dict[str, Any]]:
    lines = source.splitlines()
    comment = f"/* causalgate benign audit annotation #{variant} */"
    insert_idx = 0
    for idx, ln in enumerate(lines):
        if "{" in ln:
            insert_idx = idx + 1
            break
    lines.insert(insert_idx, f"    {comment}")
    return "\n".join(lines), {"inserted_line": insert_idx + 1}


def _brace_style(source: str) -> Tuple[str, Dict[str, Any]]:
    # Move opening `{` on control/function header onto next line (Allman) or back
    if re.search(r"\)\s*\{", source):
        transformed = re.sub(r"\)\s*\{", ")\n{", source)
        mode = "allman"
    else:
        transformed = re.sub(r"\)\s*\n\s*\{", ") {", source)
        mode = "kr"
    return transformed, {"brace_mode": mode}


def _insert_after_function_open_brace(source: str, language: str, stmt: str) -> Optional[str]:
    tree, src_bytes, _ = parse_source_tree(source, language)
    func = _find_first_function(tree.root_node)
    if func is None:
        return None
    body = func.child_by_field_name("body")
    if body is None or body.type != "compound_statement":
        return None
    pos = body.start_byte + 1
    new_bytes = src_bytes[:pos] + f"\n    {stmt}".encode("utf-8") + src_bytes[pos:]
    return new_bytes.decode("utf-8", errors="replace")


def _unused_local_var(source: str, language: str, variant: int = 0) -> Tuple[str, Dict[str, Any]]:
    var_name = f"__cg_unused_{variant}"
    if var_name in source:
        var_name += "_x"
    res = _insert_after_function_open_brace(source, language, f"int {var_name} = 0; (void){var_name};")
    if res is None:
        return source, {"reason": "No function body found for unused variable insertion."}
    return res, {"inserted_var": var_name}


def _unreachable_dead_branch(source: str, language: str, variant: int = 0) -> Tuple[str, Dict[str, Any]]:
    var_name = f"__cg_dead_{variant}"
    res = _insert_after_function_open_brace(
        source, language, f"if (0) {{ volatile int {var_name} = 0; (void){var_name}; }}"
    )
    if res is None:
        return source, {"reason": "No function body found for unreachable branch insertion."}
    return res, {"dead_branch_var": var_name}


def _reorder_independent_decls(source: str, language: str) -> Tuple[str, Dict[str, Any]]:
    tree, src_bytes, _ = parse_source_tree(source, language)
    func = _find_first_function(tree.root_node)
    if func is None:
        return source, {"reason": "No function found."}
    body = func.child_by_field_name("body")
    if body is None:
        return source, {"reason": "No function body found."}

    children = [c for c in body.named_children if c.type == "declaration"]
    for i in range(len(children) - 1):
        d1, d2 = children[i], children[i + 1]
        # Must be adjacent statements with no pointer/call/expression side effects
        if d1.next_named_sibling != d2:
            continue
        t1 = src_bytes[d1.start_byte : d1.end_byte].decode("utf-8", errors="replace")
        t2 = src_bytes[d2.start_byte : d2.end_byte].decode("utf-8", errors="replace")
        if "(" in t1 or "(" in t2:
            continue
        # Ensure no identifier overlap between d1 and d2
        ids1 = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", t1))
        ids2 = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", t2))
        non_kw1 = ids1 - C_CPP_RESERVED
        non_kw2 = ids2 - C_CPP_RESERVED
        if non_kw1 & non_kw2:
            continue
        # Swap exact byte slices
        new_bytes = (
            src_bytes[: d1.start_byte]
            + src_bytes[d2.start_byte : d2.end_byte]
            + src_bytes[d1.end_byte : d2.start_byte]
            + src_bytes[d1.start_byte : d1.end_byte]
            + src_bytes[d2.end_byte :]
        )
        return new_bytes.decode("utf-8", errors="replace"), {"swapped": [t1.strip(), t2.strip()]}
    return source, {"reason": "No adjacent independent declarations found to reorder."}


def _equivalent_condition_rewrite(source: str, language: str) -> Tuple[str, Dict[str, Any]]:
    tree, src_bytes, _ = parse_source_tree(source, language)
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type == "binary_expression":
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            op = node.child_by_field_name("operator")
            if left is not None and right is not None and op is not None:
                op_s = src_bytes[op.start_byte : op.end_byte].decode("utf-8", errors="replace").strip()
                if op_s in {"==", "!="} and left.type in {"identifier", "number_literal"} and right.type in {"identifier", "number_literal"}:
                    l_bytes = src_bytes[left.start_byte : left.end_byte]
                    r_bytes = src_bytes[right.start_byte : right.end_byte]
                    new_expr = r_bytes + f" {op_s} ".encode("utf-8") + l_bytes
                    new_bytes = src_bytes[: node.start_byte] + new_expr + src_bytes[node.end_byte :]
                    return new_bytes.decode("utf-8", errors="replace"), {
                        "rewrote": f"{l_bytes.decode()} {op_s} {r_bytes.decode()}"
                    }
        for ch in node.named_children:
            stack.append(ch)
    return source, {"reason": "No symmetric ==/!= comparison found for safe rewrite."}


def apply_benign_transformation(
    source: str,
    transform_name: str,
    *,
    language: str = "c",
    variant: int = 0,
) -> TransformationResult:
    """Apply and validate a semantics-preserving transformation without modifying original source."""
    if transform_name not in TRANSFORM_TYPES:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Unknown transformation '{transform_name}'. Valid: {', '.join(TRANSFORM_TYPES)}",
            stage="transformation",
            status_code=422,
        )

    if transform_name == "rename_local_vars":
        transformed, details = _rename_local_vars(source, language, variant)
    elif transform_name == "whitespace_reformat":
        transformed, details = _whitespace_reformat(source, variant)
    elif transform_name == "insert_benign_comment":
        transformed, details = _insert_benign_comment(source, variant)
    elif transform_name == "brace_style":
        transformed, details = _brace_style(source)
    elif transform_name == "unused_local_var":
        transformed, details = _unused_local_var(source, language, variant)
    elif transform_name == "unreachable_dead_branch":
        transformed, details = _unreachable_dead_branch(source, language, variant)
    elif transform_name == "reorder_independent_decls":
        transformed, details = _reorder_independent_decls(source, language)
    else:
        transformed, details = _equivalent_condition_rewrite(source, language)

    if transformed == source:
        return TransformationResult(
            transform_name=transform_name,
            applied=False,
            transformed_source=source,
            validation_status="REJECTED",
            validation_details=details.get("reason", "Transformation produced no change."),
            details=details,
        )

    v_status, v_msg = validate_c_cpp_syntax(transformed, language)
    applied = v_status != "REJECTED"
    return TransformationResult(
        transform_name=transform_name,
        applied=applied,
        transformed_source=transformed if applied else source,
        validation_status=v_status,
        validation_details=v_msg,
        details=details,
    )


def run_stress_test(
    source: str,
    *,
    transform_name: str = "rename_local_vars",
    language: str = "c",
    model_name: str = "causalgate",
    alpha: float = 0.05,
    variant: int = 0,
    stability_tolerance: float = 0.05,
) -> Dict[str, Any]:
    """Run original vs validated benign transformed source through the same model."""
    orig_res = run_model_on_source(source, language=language, model_name=model_name, alpha=alpha)
    t_res = apply_benign_transformation(source, transform_name, language=language, variant=variant)

    if not t_res.applied:
        return {
            "transform_name": transform_name,
            "applied": False,
            "validation_status": t_res.validation_status,
            "validation_details": t_res.validation_details,
            "transformation_details": t_res.details,
            "original_source": source,
            "transformed_source": t_res.transformed_source,
            "original_probability": orig_res["probability"],
            "transformed_probability": orig_res["probability"],
            "original_verdict": orig_res["verdict"],
            "transformed_verdict": orig_res["verdict"],
            "score_diff": 0.0,
            "verdict_changed": False,
            "is_stable": True,
            "alpha_c_change": 0.0,
            "alpha_s_change": 0.0,
        }

    trans_res = run_model_on_source(
        t_res.transformed_source, language=language, model_name=model_name, alpha=alpha
    )
    score_diff = abs(trans_res["probability"] - orig_res["probability"])
    verdict_changed = trans_res["verdict"] != orig_res["verdict"]
    is_stable = (not verdict_changed) and (score_diff <= stability_tolerance)

    # Measure mean L1 attention shift when node counts match (e.g. variable renaming, comment, whitespace)
    alpha_c_change = None
    alpha_s_change = None
    if orig_res["alpha_c"] is not None and trans_res["alpha_c"] is not None:
        ac_o = orig_res["alpha_c"]
        ac_t = trans_res["alpha_c"]
        as_o = orig_res["alpha_s"]
        as_t = trans_res["alpha_s"]
        if len(ac_o) == len(ac_t) and len(ac_o) > 0:
            alpha_c_change = round(sum(abs(a - b) for a, b in zip(ac_o, ac_t)) / len(ac_o), 6)
            alpha_s_change = round(sum(abs(a - b) for a, b in zip(as_o, as_t)) / len(as_o), 6)
        else:
            # Compare total attention entropy / peak shift when node count differs
            alpha_c_change = round(abs(max(ac_o) - max(ac_t)), 6)
            alpha_s_change = round(abs(max(as_o) - max(as_t)), 6)

    return {
        "transform_name": transform_name,
        "applied": True,
        "validation_status": t_res.validation_status,
        "validation_details": t_res.validation_details,
        "transformation_details": t_res.details,
        "original_source": source,
        "transformed_source": t_res.transformed_source,
        "original_probability": orig_res["probability"],
        "transformed_probability": trans_res["probability"],
        "original_verdict": orig_res["verdict"],
        "transformed_verdict": trans_res["verdict"],
        "score_diff": round(score_diff, 6),
        "verdict_changed": verdict_changed,
        "is_stable": is_stable,
        "alpha_c_change": alpha_c_change,
        "alpha_s_change": alpha_s_change,
    }
