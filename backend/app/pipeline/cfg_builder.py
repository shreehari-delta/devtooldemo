"""Scoped intraprocedural Control-Flow Graph (CFG) approximation over Tree-sitter ASTs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from tree_sitter import Node


@dataclass
class CFGResult:
    """Output of intraprocedural CFG construction."""

    edges: List[Tuple[int, int, str]]  # (src_node_id, dst_node_id, edge_type)
    cfg_depth: Dict[int, int]


class CFGBuilder:
    """Builds an approximate intraprocedural CFG over AST node IDs.

    Supports sequential blocks, if/else, switch/case, for/while/do-while loops,
    return, break, and continue using an explicit scope stack.
    """

    def __init__(self, ts_to_id: Dict[int, int], func_node_id: int) -> None:
        self.ts_to_id = ts_to_id
        self.func_node_id = func_node_id
        self.edges: List[Tuple[int, int, str]] = []
        self._seen: Set[Tuple[int, int, str]] = set()

    def _nid(self, ts_node: Optional[Node]) -> Optional[int]:
        if ts_node is None:
            return None
        return self.ts_to_id.get(ts_node.id)

    def _add_edge(self, src: Optional[int], dst: Optional[int], etype: str) -> None:
        if src is None or dst is None or src == dst:
            return
        key = (src, dst, etype)
        if key not in self._seen:
            self._seen.add(key)
            self.edges.append(key)

    def build(self, func_ts_node: Node) -> CFGResult:
        body = func_ts_node.child_by_field_name("body")
        if body is None:
            for ch in func_ts_node.named_children:
                if ch.type == "compound_statement":
                    body = ch
                    break

        if body is not None:
            entry, _exits = self._process_stmt(
                body,
                loop_continue_stack=[],
                break_edges=[],
            )
            if entry is not None:
                self._add_edge(self.func_node_id, entry, "CFG_NEXT")

        cfg_depth = self._compute_cfg_depth()
        return CFGResult(edges=self.edges, cfg_depth=cfg_depth)

    def _process_stmt(
        self,
        node: Node,
        loop_continue_stack: List[int],
        break_edges: List[List[Tuple[int, str]]],
    ) -> Tuple[Optional[int], List[Tuple[int, str]]]:
        """Process a statement subtree.

        Returns:
            (entry_node_id, list of (exit_node_id, edge_type) that fall through)
        """
        nid = self._nid(node)
        ntype = node.type

        if ntype == "compound_statement":
            stmts = [c for c in node.named_children if c.type not in {"comment"}]
            if not stmts:
                return nid, [(nid, "CFG_NEXT")] if nid is not None else []
            first_entry: Optional[int] = None
            pending_exits: List[Tuple[int, str]] = []
            for stmt in stmts:
                s_entry, s_exits = self._process_stmt(stmt, loop_continue_stack, break_edges)
                if s_entry is None:
                    continue
                if first_entry is None:
                    first_entry = s_entry
                for p_src, p_etype in pending_exits:
                    self._add_edge(p_src, s_entry, p_etype)
                pending_exits = s_exits
            if first_entry is None and nid is not None:
                return nid, [(nid, "CFG_NEXT")]
            return first_entry, pending_exits

        if ntype == "if_statement":
            cond = node.child_by_field_name("condition")
            cons = node.child_by_field_name("consequence")
            alt = node.child_by_field_name("alternative")
            cond_id = self._nid(cond) or nid

            if nid is not None and cond_id is not None and nid != cond_id:
                self._add_edge(nid, cond_id, "CFG_NEXT")
            entry_id = nid or cond_id

            exits: List[Tuple[int, str]] = []
            if cons is not None:
                c_entry, c_exits = self._process_stmt(cons, loop_continue_stack, break_edges)
                if c_entry is not None:
                    self._add_edge(cond_id, c_entry, "CFG_TRUE")
                exits.extend(c_exits)
            else:
                if cond_id is not None:
                    exits.append((cond_id, "CFG_TRUE"))

            if alt is not None:
                alt_target = alt
                if alt.type == "else_clause" and alt.named_children:
                    alt_target = alt.named_children[0]
                a_entry, a_exits = self._process_stmt(alt_target, loop_continue_stack, break_edges)
                if a_entry is not None:
                    self._add_edge(cond_id, a_entry, "CFG_FALSE")
                exits.extend(a_exits)
            else:
                if cond_id is not None:
                    exits.append((cond_id, "CFG_FALSE"))

            return entry_id, exits

        if ntype in {"while_statement", "for_statement"}:
            init = node.child_by_field_name("initializer")
            cond = node.child_by_field_name("condition")
            update = node.child_by_field_name("update")
            body = node.child_by_field_name("body")

            init_id = self._nid(init)
            cond_id = self._nid(cond) or nid
            update_id = self._nid(update)

            entry_id = init_id or cond_id or nid
            if init_id is not None and cond_id is not None and init_id != cond_id:
                self._add_edge(init_id, cond_id, "CFG_NEXT")
            if nid is not None and cond_id is not None and nid != cond_id and init_id is None:
                self._add_edge(nid, cond_id, "CFG_NEXT")

            continue_target = update_id or cond_id or nid
            if update_id is not None and cond_id is not None:
                self._add_edge(update_id, cond_id, "CFG_LOOP_BACK")

            local_breaks: List[Tuple[int, str]] = []
            if body is not None and continue_target is not None:
                loop_continue_stack.append(continue_target)
                break_edges.append(local_breaks)
                b_entry, b_exits = self._process_stmt(body, loop_continue_stack, break_edges)
                break_edges.pop()
                loop_continue_stack.pop()

                if b_entry is not None and cond_id is not None:
                    self._add_edge(cond_id, b_entry, "CFG_TRUE")
                for bx, betype in b_exits:
                    self._add_edge(bx, continue_target, "CFG_LOOP_BACK")

            exits: List[Tuple[int, str]] = []
            if cond_id is not None:
                exits.append((cond_id, "CFG_FALSE"))
            exits.extend(local_breaks)
            return entry_id, exits

        if ntype == "do_statement":
            body = node.child_by_field_name("body")
            cond = node.child_by_field_name("condition")
            cond_id = self._nid(cond) or nid

            local_breaks = []
            b_entry: Optional[int] = None
            b_exits: List[Tuple[int, str]] = []
            if body is not None and cond_id is not None:
                loop_continue_stack.append(cond_id)
                break_edges.append(local_breaks)
                b_entry, b_exits = self._process_stmt(body, loop_continue_stack, break_edges)
                break_edges.pop()
                loop_continue_stack.pop()

            entry_id = b_entry or cond_id or nid
            for bx, betype in b_exits:
                self._add_edge(bx, cond_id, betype)
            if cond_id is not None and entry_id is not None:
                self._add_edge(cond_id, entry_id, "CFG_LOOP_BACK")

            exits = [(cond_id, "CFG_FALSE")] if cond_id is not None else []
            exits.extend(local_breaks)
            return entry_id, exits

        if ntype == "switch_statement":
            cond = node.child_by_field_name("condition")
            body = node.child_by_field_name("body")
            cond_id = self._nid(cond) or nid
            local_breaks = []
            exits: List[Tuple[int, str]] = []
            if body is not None:
                break_edges.append(local_breaks)
                cases = [c for c in body.named_children if c.type == "case_statement"]
                prev_exits: List[Tuple[int, str]] = []
                for case in cases:
                    c_entry, c_exits = self._process_case(case, loop_continue_stack, break_edges)
                    if c_entry is not None:
                        self._add_edge(cond_id, c_entry, "CFG_TRUE")
                        for px, pet in prev_exits:
                            self._add_edge(px, c_entry, pet)
                        prev_exits = c_exits
                exits.extend(prev_exits)
                break_edges.pop()
            if cond_id is not None and not exits:
                exits.append((cond_id, "CFG_FALSE"))
            exits.extend(local_breaks)
            return cond_id, exits

        if ntype == "return_statement":
            if nid is not None:
                self._add_edge(nid, self.func_node_id, "CFG_RETURN")
            return nid, []

        if ntype == "break_statement":
            if nid is not None and break_edges:
                break_edges[-1].append((nid, "CFG_NEXT"))
            return nid, []

        if ntype == "continue_statement":
            if nid is not None and loop_continue_stack:
                self._add_edge(nid, loop_continue_stack[-1], "CFG_LOOP_BACK")
            return nid, []

        # Simple or expression statement
        return nid, [(nid, "CFG_NEXT")] if nid is not None else []

    def _process_case(
        self,
        case_node: Node,
        loop_continue_stack: List[int],
        break_edges: List[List[Tuple[int, str]]],
    ) -> Tuple[Optional[int], List[Tuple[int, str]]]:
        case_id = self._nid(case_node)
        stmts = [
            c
            for c in case_node.named_children
            if c.type not in {"comment", "number_literal", "identifier"}
        ]
        if not stmts:
            return case_id, [(case_id, "CFG_NEXT")] if case_id is not None else []
        first_entry: Optional[int] = case_id
        pending: List[Tuple[int, str]] = [(case_id, "CFG_NEXT")] if case_id is not None else []
        for stmt in stmts:
            s_entry, s_exits = self._process_stmt(stmt, loop_continue_stack, break_edges)
            if s_entry is None:
                continue
            if first_entry is None:
                first_entry = s_entry
            for px, pet in pending:
                self._add_edge(px, s_entry, pet)
            pending = s_exits
        return first_entry, pending

    def _compute_cfg_depth(self) -> Dict[int, int]:
        adj: Dict[int, List[int]] = {}
        for src, dst, _ in self.edges:
            adj.setdefault(src, []).append(dst)
        depth: Dict[int, int] = {self.func_node_id: 0}
        q: deque[int] = deque([self.func_node_id])
        while q:
            cur = q.popleft()
            d = depth[cur]
            for nxt in adj.get(cur, []):
                if nxt not in depth:
                    depth[nxt] = d + 1
                    q.append(nxt)
        return depth
