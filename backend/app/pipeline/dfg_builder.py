"""Documented reaching-definitions approximation for intraprocedural Data-Flow Graph (DFG)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from tree_sitter import Node


@dataclass
class DFGResult:
    """Output of intraprocedural reaching-definitions approximation."""

    edges: List[Tuple[int, int, str]]  # (def_node_id, use_node_id, 'DFG_DEF_USE')
    def_count: int
    use_count: int


class DFGBuilder:
    """Approximates intraprocedural def-use chains on a Tree-sitter function AST.

    Limitations:
    - Intraprocedural only; does not resolve interprocedural aliasing or heap points-to sets.
    - Tracks variable names across lexical scopes and merges branches conservatively.
    """

    def __init__(self, ts_to_id: Dict[int, int], source_bytes: bytes) -> None:
        self.ts_to_id = ts_to_id
        self.source_bytes = source_bytes
        self.edges: List[Tuple[int, int, str]] = []
        self._seen: Set[Tuple[int, int]] = set()
        self.def_count = 0
        self.use_count = 0

    def _nid(self, node: Optional[Node]) -> Optional[int]:
        return self.ts_to_id.get(node.id) if node is not None else None

    def _text(self, node: Node) -> str:
        return self.source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    def _add_def_use(self, def_id: Optional[int], use_id: Optional[int]) -> None:
        if def_id is None or use_id is None or def_id == use_id:
            return
        if (def_id, use_id) not in self._seen:
            self._seen.add((def_id, use_id))
            self.edges.append((def_id, use_id, "DFG_DEF_USE"))

    def build(self, func_ts_node: Node) -> DFGResult:
        # Map variable name -> set of reaching definition node IDs
        env: Dict[str, Set[int]] = {}

        # Bind parameters first
        declarator = func_ts_node.child_by_field_name("declarator")
        if declarator is not None:
            self._bind_parameters(declarator, env)

        body = func_ts_node.child_by_field_name("body")
        if body is not None:
            self._visit(body, env)
        else:
            self._visit(func_ts_node, env)

        return DFGResult(
            edges=self.edges,
            def_count=self.def_count,
            use_count=self.use_count,
        )

    def _bind_parameters(self, node: Node, env: Dict[str, Set[int]]) -> None:
        if node.type == "parameter_declaration":
            decl = node.child_by_field_name("declarator") or node
            ident = self._extract_declared_identifier(decl)
            if ident is not None:
                name = self._text(ident)
                def_id = self._nid(ident) or self._nid(node)
                if def_id is not None and name:
                    env[name] = {def_id}
                    self.def_count += 1
            return
        for ch in node.named_children:
            self._bind_parameters(ch, env)

    def _extract_declared_identifier(self, node: Node) -> Optional[Node]:
        if node.type == "identifier":
            return node
        if node.type in {"pointer_declarator", "array_declarator", "parenthesized_declarator", "reference_declarator"}:
            inner = node.child_by_field_name("declarator")
            if inner is not None:
                return self._extract_declared_identifier(inner)
        for ch in node.named_children:
            if ch.type in {"identifier", "pointer_declarator", "array_declarator", "parenthesized_declarator"}:
                found = self._extract_declared_identifier(ch)
                if found is not None:
                    return found
        return None

    def _clone_env(self, env: Dict[str, Set[int]]) -> Dict[str, Set[int]]:
        return {k: set(v) for k, v in env.items()}

    def _merge_env(self, a: Dict[str, Set[int]], b: Dict[str, Set[int]]) -> Dict[str, Set[int]]:
        merged = self._clone_env(a)
        for k, vals in b.items():
            merged.setdefault(k, set()).update(vals)
        return merged

    def _record_uses(self, node: Node, env: Dict[str, Set[int]], skip_ids: Optional[Set[int]] = None) -> None:
        skip = skip_ids or set()
        if node.id in skip:
            return
        if node.type == "identifier":
            name = self._text(node)
            use_id = self._nid(node)
            if name in env and use_id is not None:
                self.use_count += 1
                for def_id in env[name]:
                    self._add_def_use(def_id, use_id)
            return
        if node.type == "call_expression":
            func_expr = node.child_by_field_name("function")
            args = node.child_by_field_name("arguments")
            if func_expr is not None and func_expr.type != "identifier":
                self._record_uses(func_expr, env, skip)
            if args is not None:
                self._record_uses(args, env, skip)
            return
        for ch in node.named_children:
            self._record_uses(ch, env, skip)

    def _visit(self, node: Node, env: Dict[str, Set[int]]) -> Dict[str, Set[int]]:
        ntype = node.type

        if ntype == "compound_statement":
            local_env = self._clone_env(env)
            for ch in node.named_children:
                local_env = self._visit(ch, local_env)
            # Propagate updates to outer-scoped variables while dropping new inner declarations
            out = self._clone_env(env)
            for k in list(out.keys()):
                if k in local_env:
                    out[k] = local_env[k]
            return out

        if ntype == "declaration":
            for ch in node.named_children:
                if ch.type == "init_declarator":
                    decl = ch.child_by_field_name("declarator")
                    val = ch.child_by_field_name("value")
                    if val is not None:
                        self._record_uses(val, env)
                    if decl is not None:
                        ident = self._extract_declared_identifier(decl)
                        if ident is not None:
                            name = self._text(ident)
                            def_id = self._nid(ident) or self._nid(ch)
                            if def_id is not None and name:
                                env[name] = {def_id}
                                self.def_count += 1
                elif ch.type in {"identifier", "pointer_declarator", "array_declarator"}:
                    ident = self._extract_declared_identifier(ch)
                    if ident is not None:
                        name = self._text(ident)
                        def_id = self._nid(ident) or self._nid(node)
                        if def_id is not None and name:
                            env[name] = {def_id}
                            self.def_count += 1
            return env

        if ntype == "assignment_expression":
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            op_node = node.child_by_field_name("operator")
            op_text = self._text(op_node) if op_node is not None else "="
            if right is not None:
                self._record_uses(right, env)
            if left is not None:
                if left.type == "identifier":
                    name = self._text(left)
                    if op_text != "=" and name in env:
                        self._record_uses(left, env)
                    def_id = self._nid(left) or self._nid(node)
                    if def_id is not None and name:
                        env[name] = {def_id}
                        self.def_count += 1
                else:
                    # Pointer dereference (*p = v) or array write (arr[i] = v): uses base/index
                    self._record_uses(left, env)
                    base = self._extract_declared_identifier(left)
                    if base is not None:
                        bname = self._text(base)
                        def_id = self._nid(node) or self._nid(left)
                        if def_id is not None and bname:
                            env.setdefault(bname, set()).add(def_id)
                            self.def_count += 1
            return env

        if ntype == "update_expression":
            arg = node.child_by_field_name("argument") or (
                node.named_children[0] if node.named_children else None
            )
            if arg is not None:
                self._record_uses(arg, env)
                if arg.type == "identifier":
                    name = self._text(arg)
                    def_id = self._nid(node) or self._nid(arg)
                    if def_id is not None and name:
                        env[name] = {def_id}
                        self.def_count += 1
            return env

        if ntype == "if_statement":
            cond = node.child_by_field_name("condition")
            cons = node.child_by_field_name("consequence")
            alt = node.child_by_field_name("alternative")
            if cond is not None:
                self._record_uses(cond, env)
            cons_env = self._visit(cons, self._clone_env(env)) if cons is not None else self._clone_env(env)
            alt_env = self._visit(alt, self._clone_env(env)) if alt is not None else self._clone_env(env)
            return self._merge_env(cons_env, alt_env)

        if ntype in {"while_statement", "for_statement", "do_statement"}:
            init = node.child_by_field_name("initializer")
            cond = node.child_by_field_name("condition")
            update = node.child_by_field_name("update")
            body = node.child_by_field_name("body")
            loop_env = self._clone_env(env)
            if init is not None:
                loop_env = self._visit(init, loop_env)
            if cond is not None:
                self._record_uses(cond, loop_env)
            if body is not None:
                loop_env = self._visit(body, loop_env)
            if update is not None:
                loop_env = self._visit(update, loop_env)
            # Second pass for loop-carried dependencies (back-edge approximation)
            if cond is not None:
                self._record_uses(cond, loop_env)
            if body is not None:
                self._visit(body, self._clone_env(loop_env))
            return self._merge_env(env, loop_env)

        if ntype == "call_expression":
            self._record_uses(node, env)
            # Special care: free(ptr) creates a state transition event on ptr
            func_expr = node.child_by_field_name("function")
            args = node.child_by_field_name("arguments")
            if func_expr is not None and self._text(func_expr).strip() == "free" and args is not None:
                for arg in args.named_children:
                    ident = self._extract_declared_identifier(arg)
                    if ident is not None:
                        name = self._text(ident)
                        call_id = self._nid(node)
                        if call_id is not None and name:
                            env.setdefault(name, set()).add(call_id)
                            self.def_count += 1
            return env

        if ntype in {"expression_statement", "return_statement"}:
            for ch in node.named_children:
                if ch.type in {"assignment_expression", "update_expression", "call_expression"}:
                    env = self._visit(ch, env)
                else:
                    self._record_uses(ch, env)
            return env

        # Recurse for any remaining container statements
        if any(
            ch.type in {"compound_statement", "if_statement", "for_statement", "while_statement", "case_statement"}
            for ch in node.named_children
        ):
            for ch in node.named_children:
                env = self._visit(ch, env)
        else:
            self._record_uses(node, env)
        return env
