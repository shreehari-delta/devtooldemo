"""Control-flow-aware intraprocedural C/C++ pointer state & lifetime analyzer.

Detects:
- CWE-476 (NULL / unchecked allocation pointer dereference)
- CWE-416 (Use After Free, including local pointer aliases across control flow)
- CWE-415 (Double Free on the same allocation without intervening reallocation)

Limitations:
- Intraprocedural only; does not resolve interprocedural ownership transfers or complex heap aliasing.
- Uses conservative branch joining when conditional branches do not terminate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from tree_sitter import Node

from backend.app.pipeline.ts_parser import parse_source_tree


ALLOC_FUNCS = {"malloc", "calloc", "realloc", "aligned_alloc", "strdup", "strndup", "fopen"}
NONNULL_CONST_FUNCS = {"strdup"}  # Still checked above as ALLOC_FUNCS because strdup can return NULL
TERMINATING_FUNCS = {"exit", "_exit", "abort", "__assert_fail"}
NULL_LITERALS = {"NULL", "nullptr", "0"}
DEREF_ARG_FUNCS = {
    "strcpy": (0, 1),
    "strcat": (0, 1),
    "strlen": (0,),
    "strcmp": (0, 1),
    "strncmp": (0, 1),
    "memcpy": (0, 1),
    "memmove": (0, 1),
    "memset": (0,),
    "sprintf": (0,),
    "snprintf": (0,),
    "printf": (),
    "fprintf": (0,),
    "fread": (0, 3),
    "fwrite": (0, 3),
    "fclose": (0,),
}


@dataclass
class PointerVarState:
    null_state: str = "UNKNOWN"  # NULL | NON_NULL | MAYBE_NULL | UNKNOWN
    alloc_id: Optional[int] = None
    origin_line: int = 0

    def copy(self) -> "PointerVarState":
        return PointerVarState(
            null_state=self.null_state,
            alloc_id=self.alloc_id,
            origin_line=self.origin_line,
        )


@dataclass
class AllocRecord:
    alloc_id: int
    state: str = "ALIVE"  # ALIVE | FREED | MAYBE_FREED
    alloc_line: int = 0
    free_line: Optional[int] = None

    def copy(self) -> "AllocRecord":
        return AllocRecord(
            alloc_id=self.alloc_id,
            state=self.state,
            alloc_line=self.alloc_line,
            free_line=self.free_line,
        )


@dataclass
class PointerEnv:
    vars: Dict[str, PointerVarState] = field(default_factory=dict)
    allocs: Dict[int, AllocRecord] = field(default_factory=dict)
    pointer_vars: Set[str] = field(default_factory=set)
    array_vars: Set[str] = field(default_factory=set)
    terminated: bool = False
    # Tracks single-variable mutually exclusive free guards, e.g. `if (flag) free(p); ... if (!flag) free(p);`
    branch_freed_on: Dict[int, Set[str]] = field(default_factory=dict)
    branch_alive_on: Dict[int, Set[str]] = field(default_factory=dict)

    def clone(self) -> "PointerEnv":
        return PointerEnv(
            vars={k: v.copy() for k, v in self.vars.items()},
            allocs={k: v.copy() for k, v in self.allocs.items()},
            pointer_vars=set(self.pointer_vars),
            array_vars=set(self.array_vars),
            terminated=self.terminated,
            branch_freed_on={k: set(v) for k, v in self.branch_freed_on.items()},
            branch_alive_on={k: set(v) for k, v in self.branch_alive_on.items()},
        )


@dataclass
class PointerFinding:
    rule_id: str
    pattern: str
    cwe_hint: str
    severity: str
    risk_weight: float
    line: int
    evidence: str
    explanation: str
    limitations: str
    category: str


class PointerStateAnalyzer:
    """Walks each Tree-sitter C/C++ function AST with path-sensitive pointer state."""

    def __init__(self, source: str, language: str = "c") -> None:
        self.source = source
        self.lines = source.splitlines()
        self.tree, self.src_bytes, self.language = parse_source_tree(source, language)
        self._next_alloc_id = 1
        self.findings: List[PointerFinding] = []
        self._dedup_keys: Set[Tuple[str, int, str]] = set()

    def _text(self, node: Optional[Node]) -> str:
        if node is None:
            return ""
        return self.src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    def _line(self, node: Node) -> int:
        return int(node.start_point[0]) + 1

    def _line_snippet(self, line_no: int) -> str:
        if 1 <= line_no <= len(self.lines):
            return self.lines[line_no - 1].strip()[:160]
        return ""

    def _new_alloc(self, env: PointerEnv, line_no: int, state: str = "ALIVE") -> int:
        aid = self._next_alloc_id
        self._next_alloc_id += 1
        env.allocs[aid] = AllocRecord(alloc_id=aid, state=state, alloc_line=line_no)
        return aid

    def _emit(
        self,
        *,
        rule_id: str,
        pattern: str,
        cwe_hint: str,
        severity: str,
        risk_weight: float,
        line: int,
        var_name: str,
        explanation: str,
        category: str,
    ) -> None:
        key = (cwe_hint, line, var_name)
        if key in self._dedup_keys:
            return
        self._dedup_keys.add(key)
        self.findings.append(
            PointerFinding(
                rule_id=rule_id,
                pattern=pattern,
                cwe_hint=cwe_hint,
                severity=severity,
                risk_weight=risk_weight,
                line=line,
                evidence=self._line_snippet(line),
                explanation=explanation,
                limitations="Intraprocedural AST/CFG pointer analysis; does not model cross-function aliasing.",
                category=category,
            )
        )

    def analyze(self) -> List[PointerFinding]:
        funcs: List[Node] = []
        self._find_functions(self.tree.root_node, funcs)
        if not funcs:
            env = PointerEnv()
            self._analyze_block(self.tree.root_node, env)
        else:
            for fn in funcs:
                self._analyze_function(fn)
        return self.findings

    def _find_functions(self, node: Node, out: List[Node]) -> None:
        if node.type == "function_definition":
            out.append(node)
            return
        for ch in node.named_children:
            self._find_functions(ch, out)

    def _analyze_function(self, fn_node: Node) -> None:
        env = PointerEnv()
        decl = fn_node.child_by_field_name("declarator")
        if decl is not None:
            self._bind_params(decl, env)
        body = fn_node.child_by_field_name("body")
        if body is not None:
            self._analyze_stmt(body, env)

    def _bind_params(self, node: Node, env: PointerEnv) -> None:
        if node.type == "parameter_declaration":
            decl = node.child_by_field_name("declarator")
            if decl is not None and self._is_pointer_declarator(decl):
                ident = self._unwrap_ident(decl)
                if ident is not None:
                    name = self._text(ident)
                    env.pointer_vars.add(name)
                    # Parameters are assumed potentially valid unless explicitly checked/nulled
                    env.vars[name] = PointerVarState(
                        null_state="UNKNOWN",
                        alloc_id=None,
                        origin_line=self._line(ident),
                    )
            return
        for ch in node.named_children:
            self._bind_params(ch, env)

    @staticmethod
    def _is_pointer_declarator(node: Node) -> bool:
        cur: Optional[Node] = node
        while cur is not None:
            if cur.type == "pointer_declarator":
                return True
            cur = cur.child_by_field_name("declarator")
        return False

    @staticmethod
    def _is_array_declarator(node: Node) -> bool:
        cur: Optional[Node] = node
        while cur is not None:
            if cur.type == "array_declarator":
                return True
            cur = cur.child_by_field_name("declarator")
        return False

    @staticmethod
    def _unwrap_ident(node: Optional[Node]) -> Optional[Node]:
        cur = node
        while cur is not None:
            if cur.type == "identifier":
                return cur
            inner = cur.child_by_field_name("declarator")
            if inner is not None:
                cur = inner
                continue
            found = None
            for ch in cur.named_children:
                if ch.type in {"identifier", "pointer_declarator", "array_declarator", "parenthesized_declarator"}:
                    found = ch
                    break
            cur = found
        return None

    def _merge_envs(self, a: PointerEnv, b: PointerEnv) -> PointerEnv:
        out = PointerEnv(
            pointer_vars=a.pointer_vars | b.pointer_vars,
            array_vars=a.array_vars | b.array_vars,
            terminated=a.terminated and b.terminated,
        )
        all_vars = set(a.vars.keys()) | set(b.vars.keys())
        for v in all_vars:
            va = a.vars.get(v)
            vb = b.vars.get(v)
            if va and vb:
                if va.null_state == vb.null_state:
                    ns = va.null_state
                elif "NULL" in {va.null_state, vb.null_state} or "MAYBE_NULL" in {
                    va.null_state,
                    vb.null_state,
                }:
                    ns = "MAYBE_NULL"
                else:
                    ns = "UNKNOWN"
                aid = va.alloc_id if va.alloc_id is not None else vb.alloc_id
                out.vars[v] = PointerVarState(
                    null_state=ns,
                    alloc_id=aid,
                    origin_line=va.origin_line or vb.origin_line,
                )
            else:
                src_v = va or vb
                assert src_v is not None
                out.vars[v] = src_v.copy()

        all_aids = set(a.allocs.keys()) | set(b.allocs.keys())
        for aid in all_aids:
            ra = a.allocs.get(aid)
            rb = b.allocs.get(aid)
            if ra and rb:
                if ra.state == rb.state:
                    st = ra.state
                elif "FREED" in {ra.state, rb.state} or "MAYBE_FREED" in {ra.state, rb.state}:
                    st = "MAYBE_FREED"
                else:
                    st = "ALIVE"
                out.allocs[aid] = AllocRecord(
                    alloc_id=aid,
                    state=st,
                    alloc_line=ra.alloc_line or rb.alloc_line,
                    free_line=ra.free_line or rb.free_line,
                )
            else:
                src_r = ra or rb
                assert src_r is not None
                out.allocs[aid] = src_r.copy()
            # Merge branch guard provenance
            freed_g = set(a.branch_freed_on.get(aid, set())) | set(b.branch_freed_on.get(aid, set()))
            if freed_g:
                out.branch_freed_on[aid] = freed_g
            alive_g = set(a.branch_alive_on.get(aid, set())) | set(b.branch_alive_on.get(aid, set()))
            if alive_g:
                out.branch_alive_on[aid] = alive_g
        return out

    def _refine_condition(self, cond_node: Optional[Node], env: PointerEnv, branch_true: bool) -> PointerEnv:
        """Refine pointer null_states along the true/false branch of an if/while condition."""
        refined = env.clone()
        if cond_node is None:
            return refined
        inner = self._unwrap_parens(cond_node)
        if inner is None:
            return refined

        null_vars, nonnull_vars = self._extract_cond_constraints(inner, branch_true)
        for v in null_vars:
            if v in refined.vars:
                refined.vars[v].null_state = "NULL"
        for v in nonnull_vars:
            if v in refined.vars:
                refined.vars[v].null_state = "NON_NULL"
            elif v in refined.pointer_vars:
                refined.vars[v] = PointerVarState(null_state="NON_NULL")
        return refined

    def _unwrap_parens(self, node: Optional[Node]) -> Optional[Node]:
        cur = node
        while cur is not None and cur.type in {"parenthesized_expression", "condition_clause"}:
            children = [c for c in cur.named_children if c.type != "comment"]
            cur = children[0] if children else None
        return cur

    def _extract_cond_constraints(
        self, node: Node, truth: bool
    ) -> Tuple[Set[str], Set[str]]:
        """Return (definitely_null_vars, definitely_nonnull_vars) when condition evaluates to `truth`."""
        null_set: Set[str] = set()
        nonnull_set: Set[str] = set()

        node = self._unwrap_parens(node) or node
        ntype = node.type

        if ntype == "unary_expression":
            op = self._text(node.child_by_field_name("operator")).strip()
            arg = self._unwrap_parens(node.child_by_field_name("argument"))
            if op == "!" and arg is not None:
                return self._extract_cond_constraints(arg, not truth)

        if ntype == "binary_expression":
            left = self._unwrap_parens(node.child_by_field_name("left"))
            right = self._unwrap_parens(node.child_by_field_name("right"))
            op = self._text(node.child_by_field_name("operator")).strip()

            # Compound logical connectives:
            # If (A && B) is True -> both A and B are True
            # If (A || B) is False -> both A and B are False
            if (op == "&&" and truth) or (op == "||" and not truth):
                if left is not None:
                    ln, lnn = self._extract_cond_constraints(left, truth)
                    null_set |= ln
                    nonnull_set |= lnn
                if right is not None:
                    rn, rnn = self._extract_cond_constraints(right, truth)
                    null_set |= rn
                    nonnull_set |= rnn
                return null_set, nonnull_set

            # Equality against NULL / nullptr / 0
            if op in {"==", "!="} and left is not None and right is not None:
                l_txt = self._text(left).strip()
                r_txt = self._text(right).strip()
                target_var: Optional[str] = None
                if left.type == "identifier" and r_txt in NULL_LITERALS:
                    target_var = l_txt
                elif right.type == "identifier" and l_txt in NULL_LITERALS:
                    target_var = r_txt
                if target_var:
                    is_eq_null = (op == "==" and truth) or (op == "!=" and not truth)
                    if is_eq_null:
                        null_set.add(target_var)
                    else:
                        nonnull_set.add(target_var)
                    return null_set, nonnull_set

        if ntype == "identifier":
            name = self._text(node).strip()
            if name not in NULL_LITERALS:
                if truth:
                    nonnull_set.add(name)
                else:
                    null_set.add(name)

        return null_set, nonnull_set

    def _analyze_block(self, node: Node, env: PointerEnv) -> PointerEnv:
        for ch in node.named_children:
            if ch.type == "comment":
                continue
            env = self._analyze_stmt(ch, env)
            if env.terminated:
                break
        return env

    def _analyze_stmt(self, node: Node, env: PointerEnv) -> PointerEnv:
        if env.terminated:
            return env

        ntype = node.type

        if ntype == "compound_statement":
            return self._analyze_block(node, env)

        if ntype == "declaration":
            self._handle_declaration(node, env)
            return env

        if ntype == "expression_statement":
            for ch in node.named_children:
                self._analyze_expr(ch, env)
            return env

        if ntype == "return_statement":
            for ch in node.named_children:
                self._analyze_expr(ch, env)
            env.terminated = True
            return env

        if ntype in {"break_statement", "continue_statement", "goto_statement"}:
            env.terminated = True
            return env

        if ntype == "if_statement":
            cond = node.child_by_field_name("condition")
            cons = node.child_by_field_name("consequence")
            alt = node.child_by_field_name("alternative")

            if cond is not None:
                self._analyze_expr(cond, env)

            cond_txt = self._text(self._unwrap_parens(cond)).strip() if cond is not None else ""
            neg_cond_txt = (
                cond_txt[1:].strip()
                if cond_txt.startswith("!")
                else f"!{cond_txt}" if cond_txt else ""
            )

            then_env = self._refine_condition(cond, env, branch_true=True)
            else_env = self._refine_condition(cond, env, branch_true=False)

            # Exclude allocations that are guaranteed ALIVE under `cond` (mutually exclusive flag)
            for aid, alive_conds in list(then_env.branch_alive_on.items()):
                if cond_txt and cond_txt in alive_conds and aid in then_env.allocs:
                    if then_env.allocs[aid].state == "MAYBE_FREED":
                        then_env.allocs[aid].state = "ALIVE"
            for aid, alive_conds in list(else_env.branch_alive_on.items()):
                if neg_cond_txt and neg_cond_txt in alive_conds and aid in else_env.allocs:
                    if else_env.allocs[aid].state == "MAYBE_FREED":
                        else_env.allocs[aid].state = "ALIVE"

            pre_freed = {aid: r.state for aid, r in env.allocs.items()}

            if cons is not None:
                then_env = self._analyze_stmt(cons, then_env)
            if alt is not None:
                alt_target = alt
                if alt.type == "else_clause" and alt.named_children:
                    alt_target = alt.named_children[0]
                else_env = self._analyze_stmt(alt_target, else_env)

            # Record condition-correlated free vs alive provenance when no alt branch ran
            if alt is None and cond_txt and then_env.terminated is False:
                for aid, r in then_env.allocs.items():
                    if pre_freed.get(aid) == "ALIVE" and r.state == "FREED":
                        then_env.branch_freed_on.setdefault(aid, set()).add(cond_txt)
                        if neg_cond_txt:
                            else_env.branch_alive_on.setdefault(aid, set()).add(neg_cond_txt)

            if then_env.terminated and not else_env.terminated:
                return else_env
            if else_env.terminated and not then_env.terminated:
                return then_env
            if then_env.terminated and else_env.terminated:
                merged = self._merge_envs(then_env, else_env)
                merged.terminated = True
                return merged
            return self._merge_envs(then_env, else_env)

        if ntype in {"while_statement", "for_statement"}:
            init = node.child_by_field_name("initializer")
            cond = node.child_by_field_name("condition")
            update = node.child_by_field_name("update")
            body = node.child_by_field_name("body")

            if init is not None:
                self._analyze_stmt(init, env)
            if cond is not None:
                self._analyze_expr(cond, env)

            body_env = self._refine_condition(cond, env, branch_true=True)
            if body is not None:
                body_env = self._analyze_stmt(body, body_env)
                if update is not None:
                    self._analyze_expr(update, body_env)
                # Second pass over body if loop mutated pointer/alloc state (catches loop UAF/double-free)
                if not body_env.terminated:
                    second_env = self._refine_condition(cond, body_env, branch_true=True)
                    self._analyze_stmt(body, second_env)

            # Loop exit state
            exit_env = self._refine_condition(cond, env, branch_true=False)
            return self._merge_envs(exit_env, body_env) if not body_env.terminated else exit_env

        if ntype == "do_statement":
            body = node.child_by_field_name("body")
            cond = node.child_by_field_name("condition")
            body_env = env.clone()
            if body is not None:
                body_env = self._analyze_stmt(body, body_env)
            if cond is not None:
                self._analyze_expr(cond, body_env)
            return body_env

        # Fallback for other statements containing expressions
        self._analyze_expr(node, env)
        return env

    def _handle_declaration(self, decl_node: Node, env: PointerEnv) -> None:
        for ch in decl_node.named_children:
            if ch.type == "init_declarator":
                decl = ch.child_by_field_name("declarator")
                val = ch.child_by_field_name("value")
                is_ptr = decl is not None and self._is_pointer_declarator(decl)
                is_arr = decl is not None and self._is_array_declarator(decl)
                ident = self._unwrap_ident(decl)
                if val is not None:
                    self._analyze_expr(val, env)
                if ident is not None:
                    name = self._text(ident)
                    if is_arr:
                        env.array_vars.add(name)
                    elif is_ptr:
                        env.pointer_vars.add(name)
                        env.vars[name] = self._eval_rhs_pointer_state(val, env, self._line(ch))
            elif ch.type in {"pointer_declarator", "array_declarator", "identifier"}:
                is_ptr = self._is_pointer_declarator(ch)
                is_arr = self._is_array_declarator(ch)
                ident = self._unwrap_ident(ch)
                if ident is not None:
                    name = self._text(ident)
                    if is_arr:
                        env.array_vars.add(name)
                    elif is_ptr:
                        env.pointer_vars.add(name)
                        env.vars[name] = PointerVarState(
                            null_state="UNKNOWN",
                            alloc_id=None,
                            origin_line=self._line(ch),
                        )

    def _eval_rhs_pointer_state(
        self, rhs: Optional[Node], env: PointerEnv, line_no: int
    ) -> PointerVarState:
        if rhs is None:
            return PointerVarState(null_state="UNKNOWN", alloc_id=None, origin_line=line_no)

        inner = self._unwrap_parens(rhs) or rhs
        # Unwrap C casts like (char *)malloc(64)
        while inner.type == "cast_expression":
            val = inner.child_by_field_name("value")
            if val is None:
                break
            inner = self._unwrap_parens(val) or val

        txt = self._text(inner).strip()
        if txt in NULL_LITERALS:
            return PointerVarState(null_state="NULL", alloc_id=None, origin_line=line_no)

        if inner.type == "string_literal":
            aid = self._new_alloc(env, line_no, state="ALIVE")
            return PointerVarState(null_state="NON_NULL", alloc_id=aid, origin_line=line_no)

        if inner.type == "pointer_expression":
            op = self._text(inner.child_by_field_name("operator")).strip()
            if op == "&":
                aid = self._new_alloc(env, line_no, state="ALIVE")
                return PointerVarState(null_state="NON_NULL", alloc_id=aid, origin_line=line_no)

        if inner.type == "call_expression":
            fn_name = self._text(inner.child_by_field_name("function")).strip()
            if fn_name in ALLOC_FUNCS:
                aid = self._new_alloc(env, line_no, state="ALIVE")
                return PointerVarState(null_state="MAYBE_NULL", alloc_id=aid, origin_line=line_no)

        if inner.type == "new_expression":
            aid = self._new_alloc(env, line_no, state="ALIVE")
            return PointerVarState(null_state="NON_NULL", alloc_id=aid, origin_line=line_no)

        if inner.type == "identifier" and txt in env.vars:
            return env.vars[txt].copy()

        return PointerVarState(null_state="UNKNOWN", alloc_id=None, origin_line=line_no)

    def _check_pointer_access(self, var_name: str, env: PointerEnv, line_no: int) -> None:
        if var_name not in env.pointer_vars:
            return
        st = env.vars.get(var_name)
        if st is None:
            return

        # 1. Check Use-After-Free (CWE-416) first when pointer still references a freed allocation
        if st.alloc_id is not None and st.null_state != "NULL":
            rec = env.allocs.get(st.alloc_id)
            if rec is not None and rec.state in {"FREED", "MAYBE_FREED"}:
                qual = "along a reachable branch" if rec.state == "MAYBE_FREED" else ""
                self._emit(
                    rule_id="PA-416",
                    pattern="use_after_free",
                    cwe_hint="CWE-416",
                    severity="HIGH",
                    risk_weight=0.95,
                    line=line_no,
                    var_name=var_name,
                    explanation=(
                        f"Pointer '{var_name}' (allocation from line {rec.alloc_line}) is accessed "
                        f"on line {line_no} after free() on line {rec.free_line} {qual}."
                    ).strip(),
                    category="use_after_free",
                )
                return

        # 2. Check NULL / Unchecked allocation dereference (CWE-476)
        if st.null_state == "NULL":
            self._emit(
                rule_id="PA-476",
                pattern="null_pointer_dereference",
                cwe_hint="CWE-476",
                severity="HIGH",
                risk_weight=0.95,
                line=line_no,
                var_name=var_name,
                explanation=f"Pointer '{var_name}' is NULL on this path when dereferenced on line {line_no}.",
                category="null_pointer_dereference",
            )
        elif st.null_state == "MAYBE_NULL":
            self._emit(
                rule_id="PA-476",
                pattern="unchecked_allocation_dereference",
                cwe_hint="CWE-476",
                severity="HIGH",
                risk_weight=0.85,
                line=line_no,
                var_name=var_name,
                explanation=(
                    f"Pointer '{var_name}' allocated on line {st.origin_line} may be NULL and is "
                    f"dereferenced on line {line_no} without a dominating NULL guard."
                ),
                category="null_pointer_dereference",
            )

    def _handle_free(self, arg_node: Optional[Node], env: PointerEnv, line_no: int) -> None:
        if arg_node is None:
            return
        ident = self._unwrap_ident(self._unwrap_parens(arg_node))
        if ident is None:
            return
        name = self._text(ident).strip()
        if name in NULL_LITERALS:
            return
        st = env.vars.get(name)
        if st is None:
            env.pointer_vars.add(name)
            aid = self._new_alloc(env, line_no, state="FREED")
            env.allocs[aid].free_line = line_no
            env.vars[name] = PointerVarState(null_state="UNKNOWN", alloc_id=aid, origin_line=line_no)
            return

        # In C/C++, free(NULL) is a safe no-op
        if st.null_state == "NULL":
            return

        if st.alloc_id is None:
            aid = self._new_alloc(env, st.origin_line or line_no, state="FREED")
            env.allocs[aid].free_line = line_no
            st.alloc_id = aid
            return

        rec = env.allocs.get(st.alloc_id)
        if rec is None:
            return

        if rec.state in {"FREED", "MAYBE_FREED"}:
            self._emit(
                rule_id="PA-415",
                pattern="double_free",
                cwe_hint="CWE-415",
                severity="HIGH",
                risk_weight=0.95,
                line=line_no,
                var_name=name,
                explanation=(
                    f"Double free detected: '{name}' references an allocation already freed on "
                    f"line {rec.free_line} and freed again on line {line_no} without reallocation."
                ),
                category="double_free",
            )
            return

        rec.state = "FREED"
        rec.free_line = line_no

    def _analyze_expr(self, node: Optional[Node], env: PointerEnv) -> None:
        if node is None:
            return
        ntype = node.type

        if ntype == "assignment_expression":
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            self._analyze_expr(right, env)

            if left is not None:
                if left.type == "identifier":
                    lname = self._text(left).strip()
                    if lname in env.pointer_vars:
                        env.vars[lname] = self._eval_rhs_pointer_state(right, env, self._line(node))
                else:
                    # Dereference write such as *p = 'a', p[0] = 'a', p->x = 1
                    self._analyze_expr(left, env)
            return

        if ntype == "pointer_expression":
            op = self._text(node.child_by_field_name("operator")).strip()
            arg = node.child_by_field_name("argument")
            if op == "*" and arg is not None:
                ident = self._unwrap_ident(self._unwrap_parens(arg))
                if ident is not None:
                    self._check_pointer_access(self._text(ident).strip(), env, self._line(node))
            self._analyze_expr(arg, env)
            return

        if ntype == "subscript_expression":
            arr_expr = node.child_by_field_name("argument")
            idx_expr = node.child_by_field_name("index")
            if arr_expr is not None:
                ident = self._unwrap_ident(self._unwrap_parens(arr_expr))
                if ident is not None:
                    vname = self._text(ident).strip()
                    if vname in env.pointer_vars and vname not in env.array_vars:
                        self._check_pointer_access(vname, env, self._line(node))
            self._analyze_expr(arr_expr, env)
            self._analyze_expr(idx_expr, env)
            return

        if ntype == "field_expression":
            arg = node.child_by_field_name("argument")
            raw_txt = self._text(node)
            if "->" in raw_txt and arg is not None:
                ident = self._unwrap_ident(self._unwrap_parens(arg))
                if ident is not None:
                    self._check_pointer_access(self._text(ident).strip(), env, self._line(node))
            self._analyze_expr(arg, env)
            return

        if ntype == "call_expression":
            fn_expr = node.child_by_field_name("function")
            args_node = node.child_by_field_name("arguments")
            fn_name = self._text(fn_expr).strip()
            args = [c for c in args_node.named_children if c.type != "comment"] if args_node else []

            if fn_name == "free" and args:
                self._handle_free(args[0], env, self._line(node))
                return

            if fn_name in TERMINATING_FUNCS:
                env.terminated = True
                return

            # Check arguments recursively (e.g. printf("%c", *p) or printf("%c", p[0]))
            for idx, arg in enumerate(args):
                self._analyze_expr(arg, env)
                if fn_name in DEREF_ARG_FUNCS and idx in DEREF_ARG_FUNCS[fn_name]:
                    ident = self._unwrap_ident(self._unwrap_parens(arg))
                    if ident is not None and arg.type == "identifier":
                        self._check_pointer_access(
                            self._text(ident).strip(), env, self._line(node)
                        )
            return

        if ntype == "sizeof_expression":
            # sizeof(*p) does not dereference at runtime
            return

        for ch in node.named_children:
            self._analyze_expr(ch, env)
