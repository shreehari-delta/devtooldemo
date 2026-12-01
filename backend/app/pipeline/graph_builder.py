"""Unified Tree-sitter C/C++ parser and AST+CFG+DFG+Call graph builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from tree_sitter import Node

from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.security import validate_source_input
from backend.app.pipeline.cfg_builder import CFGBuilder
from backend.app.pipeline.cleaning import clean_source
from backend.app.pipeline.dfg_builder import DFGBuilder
from backend.app.pipeline.kb import KBMatch, get_kb
from backend.app.pipeline.ts_parser import parse_source_tree


NODE_TYPES: Tuple[str, ...] = (
    "FUNCTION",
    "PARAMETER",
    "IDENTIFIER",
    "DECLARATION",
    "ASSIGNMENT",
    "CALL_EXPRESSION",
    "RETURN",
    "IF",
    "ELSE",
    "LOOP",
    "BINARY_EXPRESSION",
    "UNARY_EXPRESSION",
    "POINTER_EXPRESSION",
    "ARRAY_ACCESS",
    "LITERAL",
    "OTHER",
)
NODE_TYPE_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(NODE_TYPES)}

EDGE_TYPES: Tuple[str, ...] = (
    "AST_CHILD",
    "CFG_NEXT",
    "CFG_TRUE",
    "CFG_FALSE",
    "CFG_LOOP_BACK",
    "CFG_RETURN",
    "DFG_DEF_USE",
    "CALL_SITE",
)
EDGE_TYPE_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(EDGE_TYPES)}


def map_ts_type_to_canonical(ts_type: str) -> str:
    """Map Tree-sitter C/C++ node types to CausalGate's 16 canonical node types."""
    if ts_type == "function_definition":
        return "FUNCTION"
    if ts_type in {"parameter_declaration", "parameter_list"}:
        return "PARAMETER"
    if ts_type in {"identifier", "field_identifier", "type_identifier", "namespace_identifier"}:
        return "IDENTIFIER"
    if ts_type in {"declaration", "init_declarator", "field_declaration"}:
        return "DECLARATION"
    if ts_type in {"assignment_expression", "update_expression"}:
        return "ASSIGNMENT"
    if ts_type == "call_expression":
        return "CALL_EXPRESSION"
    if ts_type == "return_statement":
        return "RETURN"
    if ts_type == "if_statement":
        return "IF"
    if ts_type == "else_clause":
        return "ELSE"
    if ts_type in {"for_statement", "while_statement", "do_statement"}:
        return "LOOP"
    if ts_type == "binary_expression":
        return "BINARY_EXPRESSION"
    if ts_type == "unary_expression":
        return "UNARY_EXPRESSION"
    if ts_type in {"pointer_expression", "pointer_declarator", "reference_declarator"}:
        return "POINTER_EXPRESSION"
    if ts_type in {"subscript_expression", "array_declarator"}:
        return "ARRAY_ACCESS"
    if ts_type in {
        "number_literal",
        "string_literal",
        "char_literal",
        "true",
        "false",
        "null",
    }:
        return "LITERAL"
    return "OTHER"


@dataclass
class FunctionSpan:
    name: str
    start_line: int
    end_line: int
    node_count: int


@dataclass
class CodeGraph:
    """Intermediate graph representation before tensor feature encoding."""

    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]
    language: str
    total_lines: int
    functions: List[FunctionSpan] = field(default_factory=list)
    parser_warnings: List[str] = field(default_factory=list)
    is_partial: bool = False
    kb_matches: List[KBMatch] = field(default_factory=list)
    cwe_hints: List[Dict[str, Any]] = field(default_factory=list)
    cleaned_source: str = ""
    source_hash: str = ""

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)


def _extract_func_name(func_node: Node, source_bytes: bytes) -> str:
    decl = func_node.child_by_field_name("declarator")
    cur = decl
    while cur is not None:
        if cur.type in {"identifier", "field_identifier", "qualified_identifier"}:
            return source_bytes[cur.start_byte : cur.end_byte].decode("utf-8", errors="replace")
        inner = cur.child_by_field_name("declarator")
        if inner is not None:
            cur = inner
            continue
        found = None
        for ch in cur.named_children:
            if ch.type in {"identifier", "field_identifier", "function_declarator", "pointer_declarator"}:
                found = ch
                break
        cur = found
    return "<anonymous>"


def _collect_syntax_errors(root: Node, limit: int = 12) -> List[str]:
    warnings: List[str] = []
    stack = [root]
    while stack and len(warnings) < limit:
        node = stack.pop()
        if node.is_error or node.type == "ERROR":
            ln = node.start_point[0] + 1
            col = node.start_point[1] + 1
            warnings.append(f"Syntax error near line {ln}, col {col}")
        elif node.is_missing:
            ln = node.start_point[0] + 1
            warnings.append(f"Missing syntax token '{node.type}' near line {ln}")
        for ch in reversed(node.children):
            if ch.has_error or ch.is_error or ch.is_missing:
                stack.append(ch)
    return warnings


class GraphBuilder:
    """Constructs unified AST + CFG + DFG + Call-site graphs for training and inference."""

    def __init__(
        self,
        max_nodes: Optional[int] = None,
        max_edges: Optional[int] = None,
    ) -> None:
        self.max_nodes = max_nodes or settings.max_nodes
        self.max_edges = max_edges or settings.max_edges
        self.kb = get_kb()

    def build_from_source(
        self,
        source: str,
        language: str = "c",
        *,
        strip_comments_for_model: bool = True,
    ) -> CodeGraph:
        lang = validate_source_input(source, language)
        cleaned = clean_source(source, strip_comments=strip_comments_for_model)
        parse_input = cleaned.cleaned_source if strip_comments_for_model else source
        total_lines = max(1, len(source.splitlines()))

        try:
            tree, source_bytes, resolved_lang = parse_source_tree(parse_input, lang)
        except Exception as exc:
            raise CausalGateError(
                ErrorCode.PARSER_ERROR,
                f"Tree-sitter parser failed: {exc}",
                stage="parsing",
                recoverable=False,
                status_code=500,
            ) from exc

        warnings: List[str] = []
        is_partial = False
        if tree.root_node.has_error:
            is_partial = True
            warnings.extend(_collect_syntax_errors(tree.root_node))
            if not warnings:
                warnings.append("Parser reported syntax recovery errors; graph is partial.")

        # KB + control-flow pointer scan runs on cleaned source (comments stripped so comments don't trigger rules)
        kb_matches = self.kb.scan_lines(parse_input, language=resolved_lang)
        kb_by_line = self.kb.line_risk_map(kb_matches)
        cwe_hints = self.kb.infer_cwe_hints(kb_matches)

        # Find top-level functions
        func_nodes: List[Node] = []
        self._find_functions(tree.root_node, func_nodes)

        roots_to_process: List[Node] = func_nodes
        if not roots_to_process:
            is_partial = True
            warnings.append(
                "No complete function_definition found; analyzing translation_unit as fallback."
            )
            roots_to_process = [tree.root_node]

        nodes: List[Dict[str, Any]] = []
        edges: List[Dict[str, Any]] = []
        ts_to_id: Dict[int, int] = {}
        functions: List[FunctionSpan] = []

        for root in roots_to_process:
            if len(nodes) >= self.max_nodes:
                is_partial = True
                warnings.append(
                    f"Graph truncated at max_nodes={self.max_nodes} for resource safety."
                )
                break

            start_nid = len(nodes)
            local_ts_to_id: Dict[int, int] = {}
            truncated_nodes = self._collect_ast_nodes(
                root,
                parent_id=None,
                depth=0,
                source_bytes=source_bytes,
                kb_by_line=kb_by_line,
                nodes=nodes,
                edges=edges,
                ts_to_id=ts_to_id,
                local_ts_to_id=local_ts_to_id,
            )
            if truncated_nodes:
                is_partial = True
                warnings.append(
                    f"Graph truncated at max_nodes={self.max_nodes} for resource safety."
                )

            func_root_id = local_ts_to_id.get(root.id)
            if func_root_id is not None:
                # Approximate CFG
                cfg_res = CFGBuilder(local_ts_to_id, func_root_id).build(root)
                for src, dst, etype in cfg_res.edges:
                    if len(edges) >= self.max_edges:
                        break
                    edges.append(self._make_edge(src, dst, etype, {"scope": "intraprocedural"}))
                for nid, cdepth in cfg_res.cfg_depth.items():
                    if 0 <= nid < len(nodes):
                        nodes[nid]["cfg_depth"] = cdepth

                # Approximate DFG
                dfg_res = DFGBuilder(local_ts_to_id, source_bytes).build(root)
                for src, dst, etype in dfg_res.edges:
                    if len(edges) >= self.max_edges:
                        break
                    edges.append(self._make_edge(src, dst, etype, {"kind": "reaching_def_approx"}))

                # Call-site edges
                self._collect_call_edges(root, local_ts_to_id, edges)

            if root.type == "function_definition":
                functions.append(
                    FunctionSpan(
                        name=_extract_func_name(root, source_bytes),
                        start_line=root.start_point[0] + 1,
                        end_line=root.end_point[0] + 1,
                        node_count=len(nodes) - start_nid,
                    )
                )

        if len(edges) >= self.max_edges:
            is_partial = True
            warnings.append(f"Edge list capped at max_edges={self.max_edges}.")
            edges = edges[: self.max_edges]

        # Empty graph protection
        if not nodes:
            is_partial = True
            warnings.append("Empty AST; inserted fallback root node.")
            nodes.append(
                {
                    "node_id": 0,
                    "node_type": "OTHER",
                    "node_type_id": NODE_TYPE_TO_ID["OTHER"],
                    "ts_type": "empty_fallback",
                    "token_repr": "<empty>",
                    "start_line": 1,
                    "end_line": 1,
                    "start_col": 0,
                    "end_col": 0,
                    "ast_depth": 0,
                    "cfg_depth": 0,
                    "degree": 0,
                    "in_degree": 0,
                    "out_degree": 0,
                    "dfg_in_degree": 0,
                    "dfg_out_degree": 0,
                    "kb_risk": 0.0,
                    "kb_rule_ids": [],
                }
            )

        # Validate edge indices & compute degree statistics
        valid_edges: List[Dict[str, Any]] = []
        n_nodes = len(nodes)
        for e in edges:
            src, dst = e["source"], e["target"]
            if 0 <= src < n_nodes and 0 <= dst < n_nodes:
                valid_edges.append(e)
                nodes[src]["out_degree"] += 1
                nodes[dst]["in_degree"] += 1
                nodes[src]["degree"] += 1
                nodes[dst]["degree"] += 1
                if e["edge_type"] == "DFG_DEF_USE":
                    nodes[src]["dfg_out_degree"] += 1
                    nodes[dst]["dfg_in_degree"] += 1

        return CodeGraph(
            nodes=nodes,
            edges=valid_edges,
            language=resolved_lang,
            total_lines=total_lines,
            functions=functions,
            parser_warnings=warnings,
            is_partial=is_partial,
            kb_matches=kb_matches,
            cwe_hints=cwe_hints,
            cleaned_source=cleaned.cleaned_source,
            source_hash=cleaned.normalized_hash,
        )

    def _find_functions(self, node: Node, out: List[Node]) -> None:
        if node.type == "function_definition":
            out.append(node)
            return
        for ch in node.named_children:
            self._find_functions(ch, out)

    def _collect_ast_nodes(
        self,
        ts_node: Node,
        parent_id: Optional[int],
        depth: int,
        source_bytes: bytes,
        kb_by_line: Dict[int, List[KBMatch]],
        nodes: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
        ts_to_id: Dict[int, int],
        local_ts_to_id: Dict[int, int],
    ) -> bool:
        if len(nodes) >= self.max_nodes:
            return True
        if ts_node.type == "comment":
            return False

        nid = len(nodes)
        ts_to_id[ts_node.id] = nid
        local_ts_to_id[ts_node.id] = nid

        start_line = ts_node.start_point[0] + 1
        end_line = ts_node.end_point[0] + 1
        start_col = ts_node.start_point[1]
        end_col = ts_node.end_point[1]

        raw_tok = source_bytes[ts_node.start_byte : ts_node.end_byte].decode("utf-8", errors="replace")
        # Compact representation for multi-line container nodes
        token_repr = " ".join(raw_tok.split())
        if len(token_repr) > 96:
            token_repr = token_repr[:93] + "..."

        canonical = map_ts_type_to_canonical(ts_node.type)
        # Attach KB risk only on leaf/expression/call nodes on matching lines to keep signal localized
        line_matches = kb_by_line.get(start_line, []) if (end_line - start_line) <= 1 else []
        kb_risk = max((m.risk_weight for m in line_matches), default=0.0)
        kb_rule_ids = [m.rule_id for m in line_matches]

        nodes.append(
            {
                "node_id": nid,
                "node_type": canonical,
                "node_type_id": NODE_TYPE_TO_ID[canonical],
                "ts_type": ts_node.type,
                "token_repr": token_repr or ts_node.type,
                "start_line": start_line,
                "end_line": end_line,
                "start_col": start_col,
                "end_col": end_col,
                "ast_depth": depth,
                "cfg_depth": depth,
                "degree": 0,
                "in_degree": 0,
                "out_degree": 0,
                "dfg_in_degree": 0,
                "dfg_out_degree": 0,
                "kb_risk": float(kb_risk),
                "kb_rule_ids": kb_rule_ids,
            }
        )

        if parent_id is not None and len(edges) < self.max_edges:
            edges.append(self._make_edge(parent_id, nid, "AST_CHILD", {"depth": depth}))

        truncated = False
        for ch in ts_node.named_children:
            if ch.type == "comment":
                continue
            if len(nodes) >= self.max_nodes:
                truncated = True
                break
            if self._collect_ast_nodes(
                ch,
                parent_id=nid,
                depth=depth + 1,
                source_bytes=source_bytes,
                kb_by_line=kb_by_line,
                nodes=nodes,
                edges=edges,
                ts_to_id=ts_to_id,
                local_ts_to_id=local_ts_to_id,
            ):
                truncated = True
        return truncated

    def _collect_call_edges(
        self,
        ts_node: Node,
        local_ts_to_id: Dict[int, int],
        edges: List[Dict[str, Any]],
    ) -> None:
        stack = [ts_node]
        while stack and len(edges) < self.max_edges:
            cur = stack.pop()
            if cur.type == "call_expression":
                call_id = local_ts_to_id.get(cur.id)
                callee = cur.child_by_field_name("function")
                callee_id = local_ts_to_id.get(callee.id) if callee is not None else None
                if call_id is not None and callee_id is not None and call_id != callee_id:
                    edges.append(
                        self._make_edge(call_id, callee_id, "CALL_SITE", {"resolved": False})
                    )
            for ch in cur.named_children:
                stack.append(ch)

    @staticmethod
    def _make_edge(
        src: int,
        dst: int,
        edge_type: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "source": int(src),
            "target": int(dst),
            "edge_type": edge_type,
            "edge_type_id": EDGE_TYPE_TO_ID[edge_type],
            "attributes": attributes or {},
        }
