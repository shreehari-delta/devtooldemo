"""Project Context Graph scanner for Python, C/C++, TypeScript, configs, and dependencies."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.app.adaptive_engineer.dependency_intel import analyze_project_dependencies
from backend.app.core.security import sha256_bytes, sha256_text
from backend.app.pipeline.graph_builder import GraphBuilder
from backend.app.pipeline.pointer_analyzer import PointerStateAnalyzer

_SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".venv",
    "venv",
    "dist",
    "build",
    ".mypy_cache",
}

_EXT_LANG = {
    ".py": "python",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
}


@dataclass
class SymbolInfo:
    name: str
    kind: str  # function | class | method
    file: str
    line: int
    end_line: int
    args: List[str] = field(default_factory=list)
    kwonly_args: List[str] = field(default_factory=list)
    defaults_count: int = 0
    has_varargs: bool = False
    has_varkw: bool = False
    bases: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)
    dataflow_defs: List[str] = field(default_factory=list)
    dataflow_uses: List[str] = field(default_factory=list)


def _extract_python_symbols(
    rel_path: str, source: str
) -> Tuple[List[SymbolInfo], List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Parse Python AST for classes, functions, imports, calls, and syntax diagnostics."""
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        return (
            [],
            [],
            [],
            {
                "file": rel_path,
                "line": int(exc.lineno or 1),
                "col": int(exc.offset or 1),
                "message": str(exc.msg),
                "text": (exc.text or "").strip(),
            },
        )

    symbols: List[SymbolInfo] = []
    imports: List[Dict[str, Any]] = []
    calls_detail: List[Dict[str, Any]] = []

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(
                    {
                        "file": rel_path,
                        "line": node.lineno,
                        "module": alias.name,
                        "names": [alias.name.split(".")[-1]],
                        "is_from": False,
                        "level": 0,
                    }
                )
        elif isinstance(node, ast.ImportFrom):
            imports.append(
                {
                    "file": rel_path,
                    "line": node.lineno,
                    "module": node.module or "",
                    "names": [a.name for a in node.names],
                    "is_from": True,
                    "level": int(node.level or 0),
                }
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            calls = []
            defs: Set[str] = {a.arg for a in node.args.args}
            uses: Set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    fn_name = _call_name(sub.func)
                    if fn_name:
                        calls.append(fn_name)
                        calls_detail.append(
                            {
                                "file": rel_path,
                                "caller": node.name,
                                "callee": fn_name,
                                "line": sub.lineno,
                                "pos_args": len(sub.args),
                                "kw_args": [kw.arg for kw in sub.keywords if kw.arg],
                            }
                        )
                elif isinstance(sub, ast.Name):
                    if isinstance(sub.ctx, ast.Store):
                        defs.add(sub.id)
                    elif isinstance(sub.ctx, ast.Load):
                        uses.add(sub.id)
            symbols.append(
                SymbolInfo(
                    name=node.name,
                    kind="function",
                    file=rel_path,
                    line=node.lineno,
                    end_line=int(getattr(node, "end_lineno", node.lineno)),
                    args=[a.arg for a in node.args.args],
                    kwonly_args=[a.arg for a in node.args.kwonlyargs],
                    defaults_count=len(node.args.defaults),
                    has_varargs=node.args.vararg is not None,
                    has_varkw=node.args.kwarg is not None,
                    calls=sorted(set(calls)),
                    dataflow_defs=sorted(defs),
                    dataflow_uses=sorted(uses),
                )
            )
        elif isinstance(node, ast.ClassDef):
            bases = [_call_name(b) or "" for b in node.bases]
            symbols.append(
                SymbolInfo(
                    name=node.name,
                    kind="class",
                    file=rel_path,
                    line=node.lineno,
                    end_line=int(getattr(node, "end_lineno", node.lineno)),
                    bases=[b for b in bases if b],
                )
            )
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_calls = [c for c in (_call_name(s.func) for s in ast.walk(item) if isinstance(s, ast.Call)) if c]
                    symbols.append(
                        SymbolInfo(
                            name=f"{node.name}.{item.name}",
                            kind="method",
                            file=rel_path,
                            line=item.lineno,
                            end_line=int(getattr(item, "end_lineno", item.lineno)),
                            args=[a.arg for a in item.args.args],
                            kwonly_args=[a.arg for a in item.args.kwonlyargs],
                            defaults_count=len(item.args.defaults),
                            has_varargs=item.args.vararg is not None,
                            has_varkw=item.args.kwarg is not None,
                            calls=sorted(set(m_calls)),
                        )
                    )
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    symbols.append(
                        SymbolInfo(
                            name=tgt.id,
                            kind="variable",
                            file=rel_path,
                            line=node.lineno,
                            end_line=int(getattr(node, "end_lineno", node.lineno)),
                        )
                    )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols.append(
                SymbolInfo(
                    name=node.target.id,
                    kind="variable",
                    file=rel_path,
                    line=node.lineno,
                    end_line=int(getattr(node, "end_lineno", node.lineno)),
                )
            )

    return symbols, imports, calls_detail, None


def _call_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return None


def _parse_requirements(req_path: Path) -> List[Dict[str, Any]]:
    deps: List[Dict[str, Any]] = []
    for lineno, raw in enumerate(req_path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(.*)$", line)
        if m:
            deps.append({"name": m.group(1), "spec": m.group(2).strip(), "line": lineno, "raw": line})
    return deps


def build_project_context_graph(project_dir: Path, max_files: int = 300) -> Dict[str, Any]:
    """Scan a project directory completely and build its structural Project Context Graph."""
    root = project_dir.resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Project directory does not exist: {root}")

    files: List[Dict[str, Any]] = []
    file_hashes: Dict[str, str] = {}
    languages: Set[str] = set()
    entry_points: List[str] = []
    config_files: List[str] = []
    test_files: List[str] = []
    dependencies: List[Dict[str, Any]] = []
    symbols: List[Dict[str, Any]] = []
    imports: List[Dict[str, Any]] = []
    calls_detail: List[Dict[str, Any]] = []
    syntax_errors: List[Dict[str, Any]] = []
    c_graphs: Dict[str, Dict[str, Any]] = {}

    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    node_ids: Dict[str, int] = {}

    def add_node(key: str, ntype: str, label: str, **meta: Any) -> int:
        if key in node_ids:
            return node_ids[key]
        nid = len(nodes)
        node_ids[key] = nid
        nodes.append({"id": nid, "key": key, "type": ntype, "label": label, **meta})
        return nid

    c_builder = GraphBuilder()
    scanned = 0

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(p in _SKIP_DIRS for p in rel_parts):
            continue
        if scanned >= max_files:
            break
        scanned += 1

        rel = str(path.relative_to(root)).replace("\\", "/")
        raw_bytes = path.read_bytes()
        digest = sha256_bytes(raw_bytes)
        file_hashes[rel] = digest
        ext = path.suffix.lower()
        lang = _EXT_LANG.get(ext, "config" if path.name in {"requirements.txt", "pyproject.toml", "package.json"} else "other")
        if lang in {"python", "c", "cpp", "typescript", "javascript"}:
            languages.add(lang)

        is_test = (
            path.name.startswith("test_")
            or path.name.endswith("_test.py")
            or ".test." in path.name
            or "tests" in rel_parts
        )
        if is_test and lang in {"python", "c", "cpp", "typescript", "javascript"}:
            test_files.append(rel)

        if path.name in {"main.py", "app.py", "__main__.py", "main.c", "main.cpp", "index.ts", "server.py"}:
            entry_points.append(rel)

        if path.name in {"requirements.txt", "pyproject.toml", "setup.py", "environment.yml", "environment.yaml", "package.json", "CMakeLists.txt", "Makefile"} or (path.name.startswith("requirements") and path.suffix == ".txt"):
            config_files.append(rel)

        f_nid = add_node(f"file:{rel}", "test_file" if is_test else "file", rel, language=lang, sha256=digest)
        files.append(
            {
                "path": rel,
                "language": lang,
                "size_bytes": len(raw_bytes),
                "sha256": digest,
                "is_test": is_test,
            }
        )

        text = raw_bytes.decode("utf-8", errors="ignore")

        if lang == "python":
            syms, imps, calls_list, syn_err = _extract_python_symbols(rel, text)
            if syn_err:
                syntax_errors.append(syn_err)
            for s in syms:
                sd = asdict(s)
                symbols.append(sd)
                s_nid = add_node(f"sym:{rel}:{s.name}", s.kind, f"{s.name} ({rel}:{s.line})", file=rel, line=s.line)
                edges.append({"source": f_nid, "target": s_nid, "type": "DEFINES"})
            for imp in imps:
                imports.append(imp)
                mod_key = imp["module"] or ",".join(imp["names"])
                m_nid = add_node(f"mod:{mod_key}", "module", mod_key)
                edges.append({"source": f_nid, "target": m_nid, "type": "IMPORTS"})
            calls_detail.extend(calls_list)
        elif lang in {"c", "cpp"}:
            try:
                cg = c_builder.build_from_source(text, lang, strip_comments_for_model=False)
                ptr_findings = PointerStateAnalyzer(text, lang).analyze()
                c_graphs[rel] = {
                    "num_nodes": cg.num_nodes,
                    "num_edges": cg.num_edges,
                    "is_partial": cg.is_partial,
                    "parser_warnings": cg.parser_warnings,
                    "functions": [asdict(f) for f in cg.functions],
                    "kb_matches": [m.to_dict() for m in cg.kb_matches],
                    "pointer_findings": [
                        {
                            "rule_id": p.rule_id,
                            "cwe_hint": p.cwe_hint,
                            "line": p.line,
                            "pattern": p.pattern,
                            "explanation": p.explanation,
                        }
                        for p in ptr_findings
                    ],
                }
                for w in cg.parser_warnings:
                    if "Syntax error" in w:
                        syntax_errors.append({"file": rel, "line": 1, "col": 1, "message": w, "text": ""})
                for fn in cg.functions:
                    symbols.append(
                        asdict(
                            SymbolInfo(
                                name=fn.name,
                                kind="function",
                                file=rel,
                                line=fn.start_line,
                                end_line=fn.end_line,
                                calls=list(fn.callees),
                            )
                        )
                    )
                    s_nid = add_node(f"sym:{rel}:{fn.name}", "function", f"{fn.name} ({rel}:{fn.start_line})", file=rel, line=fn.start_line)
                    edges.append({"source": f_nid, "target": s_nid, "type": "DEFINES"})
            except Exception as exc:
                syntax_errors.append({"file": rel, "line": 1, "col": 1, "message": str(exc), "text": ""})

    # Resolve internal call & test edges
    sym_lookup: Dict[str, List[str]] = {}
    for s in symbols:
        short = s["name"].split(".")[-1]
        sym_lookup.setdefault(short, []).append(f"sym:{s['file']}:{s['name']}")

    for c in calls_detail:
        src_key = f"sym:{c['file']}:{c['caller']}"
        callee_short = c["callee"].split(".")[-1]
        for tgt_key in sym_lookup.get(callee_short, []):
            if src_key in node_ids and tgt_key in node_ids and src_key != tgt_key:
                edges.append({"source": node_ids[src_key], "target": node_ids[tgt_key], "type": "CALLS"})

    for tf in test_files:
        t_nid = node_ids.get(f"file:{tf}")
        if t_nid is None:
            continue
        for imp in [i for i in imports if i["file"] == tf]:
            mod_prefix = (imp["module"] or "").replace(".", "/")
            for f in files:
                if mod_prefix and (f["path"].startswith(mod_prefix) or Path(f["path"]).stem == mod_prefix):
                    target_nid = node_ids.get(f"file:{f['path']}")
                    if target_nid is not None:
                        edges.append({"source": t_nid, "target": target_nid, "type": "TESTS"})

    fingerprint_input = "\n".join(f"{k}:{file_hashes[k]}" for k in sorted(file_hashes))
    project_fingerprint = sha256_text(fingerprint_input)

    # Detect installed runtime packages for dependency compatibility profile
    frameworks = {
        pkg: importlib.util.find_spec(pkg) is not None
        for pkg in ("torch", "torch_geometric", "onnx", "onnxruntime", "sklearn", "tensorflow", "keras", "fastapi", "pytest")
    }

    # 6-category dependency intelligence (Declared, Installed, Runtime-Imported, Transitive, Missing, Conflicts)
    dep_intel = analyze_project_dependencies(root, files, imports)
    for d in dep_intel["declared"]:
        d_nid = add_node(f"dep:{d['norm_name']}", "dependency", f"{d['name']} {d['spec']}".strip())
        edges.append({"source": node_ids[f"file:{d['source']}"], "target": d_nid, "type": "DEPENDS_ON"})

    return {
        "project_root": str(root),
        "project_fingerprint": project_fingerprint,
        "file_count": len(files),
        "languages": sorted(languages),
        "entry_points": sorted(set(entry_points)),
        "config_files": sorted(set(config_files)),
        "test_files": sorted(set(test_files)),
        "dependencies": dep_intel["declared"],
        "dependency_intel": dep_intel,
        "frameworks_available": frameworks,
        "files": files,
        "file_hashes": file_hashes,
        "symbols": symbols,
        "imports": imports,
        "calls_detail": calls_detail,
        "syntax_errors": syntax_errors,
        "c_graphs": c_graphs,
        "context_graph": {
            "num_nodes": len(nodes),
            "num_edges": len(edges),
            "nodes": nodes,
            "edges": edges,
        },
    }
