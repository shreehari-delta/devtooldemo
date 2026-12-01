"""Multi-evidence Root Cause Analyzer combining syntax, AST, runtime tests, deps, ML, and security."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.app.adaptive_engineer.context_graph import build_project_context_graph
from backend.app.adaptive_engineer.model_profiler import build_model_compatibility_profile


def _is_local_import(project_dir: Path, module_name: str) -> bool:
    if not module_name:
        return True
    top = module_name.split(".")[0]
    return (
        (project_dir / f"{top}.py").exists()
        or (project_dir / top / "__init__.py").exists()
        or (project_dir / top).is_dir()
    )


def _check_dependency_conflicts(context: Dict[str, Any]) -> List[Dict[str, Any]]:
    dep_intel = context.get("dependency_intel") or {}
    out: List[Dict[str, Any]] = []
    for c in dep_intel.get("conflicts", []):
        out.append(
            {
                "file": c.get("file", "requirements.txt"),
                "line": int(c.get("line", 1)),
                "package": c.get("package", ""),
                "spec": c.get("declared_spec", ""),
                "reason": c.get("reason", "Dependency version conflict"),
            }
        )
    for m in dep_intel.get("missing", []):
        src_parts = str(m.get("source", "requirements.txt:1")).rsplit(":", 1)
        out.append(
            {
                "file": src_parts[0],
                "line": int(src_parts[1]) if len(src_parts) > 1 and src_parts[1].isdigit() else 1,
                "package": m.get("package", ""),
                "spec": "",
                "reason": m.get("reason", f"Missing dependency: {m.get('package')}"),
            }
        )
    return out


def _check_python_imports_and_apis(project_dir: Path, context: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    import_issues: List[Dict[str, Any]] = []
    api_issues: List[Dict[str, Any]] = []

    stdlib = set(sys.stdlib_module_names) if hasattr(sys, "stdlib_module_names") else set()
    # Map top-level module names in project -> exported symbol names
    module_exports: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sym in context.get("symbols", []):
        fstem = str(Path(sym["file"]).with_suffix("")).replace("/", ".")
        module_exports.setdefault(fstem, {})[sym["name"]] = sym

    for imp in context.get("imports", []):
        mod = str(imp.get("module") or "")
        level = int(imp.get("level") or 0)
        if level > 0:
            continue
        top = mod.split(".")[0]
        if not mod:
            continue
        if _is_local_import(project_dir, mod):
            # Check `from mod import missing_sym`
            if imp.get("is_from") and mod in module_exports:
                for nm in imp.get("names", []):
                    if nm != "*" and nm not in module_exports[mod]:
                        import_issues.append(
                            {
                                "file": imp["file"],
                                "line": imp["line"],
                                "module": mod,
                                "symbol": nm,
                                "reason": f"Symbol '{nm}' not defined in local module '{mod}'.",
                            }
                        )
            elif imp.get("is_from") and mod not in module_exports and not (project_dir / mod.replace(".", "/")).exists() and not (project_dir / (mod.replace(".", "/") + ".py")).exists():
                import_issues.append(
                    {
                        "file": imp["file"],
                        "line": imp["line"],
                        "module": mod,
                        "symbol": ",".join(imp.get("names", [])),
                        "reason": f"Cannot resolve local module '{mod}'.",
                    }
                )
        elif top not in stdlib and importlib.util.find_spec(top) is None:
            import_issues.append(
                {
                    "file": imp["file"],
                    "line": imp["line"],
                    "module": mod,
                    "symbol": "",
                    "reason": f"Module '{mod}' not found in Python stdlib, site-packages, or local project.",
                }
            )

    # Check intra-project function calls for clear arity / unexpected keyword errors
    all_funcs: Dict[str, Dict[str, Any]] = {}
    for sym in context.get("symbols", []):
        if sym["kind"] == "function":
            all_funcs[sym["name"]] = sym

    for call in context.get("calls_detail", []):
        cname = str(call["callee"]).split(".")[-1]
        defn = all_funcs.get(cname)
        if not defn:
            continue
        pos = int(call["pos_args"])
        kw = list(call["kw_args"])
        max_pos = len(defn["args"])
        min_pos = max_pos - int(defn["defaults_count"])
        if not defn["has_varargs"] and pos > max_pos:
            api_issues.append(
                {
                    "file": call["file"],
                    "line": call["line"],
                    "caller": call["caller"],
                    "callee": cname,
                    "def_file": defn["file"],
                    "def_line": defn["line"],
                    "reason": f"Call to '{cname}' passes {pos} positional args, expected at most {max_pos} (defined at {defn['file']}:{defn['line']}).",
                }
            )
        allowed_kw = set(defn["args"]) | set(defn["kwonly_args"])
        if not defn["has_varkw"]:
            for k in kw:
                if k not in allowed_kw:
                    api_issues.append(
                        {
                            "file": call["file"],
                            "line": call["line"],
                            "caller": call["caller"],
                            "callee": cname,
                            "def_file": defn["file"],
                            "def_line": defn["line"],
                            "reason": f"Call to '{cname}' passes unexpected keyword '{k}'; allowed={sorted(allowed_kw)}.",
                        }
                    )
        total_supplied = pos + len([k for k in kw if k in defn["args"]])
        if not defn["has_varargs"] and total_supplied < min_pos and not defn["has_varkw"]:
            api_issues.append(
                {
                    "file": call["file"],
                    "line": call["line"],
                    "caller": call["caller"],
                    "callee": cname,
                    "def_file": defn["file"],
                    "def_line": defn["line"],
                    "reason": f"Call to '{cname}' supplies {total_supplied} args, requires at least {min_pos}.",
                }
            )

    return import_issues, api_issues


def _trace_user_source_tensor_origin(
    project_dir: Path,
    context: Dict[str, Any],
    model_profile: Dict[str, Any],
    stdout: str,
) -> Optional[Dict[str, Any]]:
    """Trace a PyTorch tensor shape exception past framework internals to user source & receiving layer."""
    batch_n: Optional[int] = None
    actual_dim: Optional[int] = None
    expected_dim: Optional[int] = None
    out_dim: Optional[int] = None

    shape_m = re.search(
        r"mat1 and mat2 shapes cannot be multiplied \((\d+)x(\d+) and (\d+)x(\d+)\)", stdout
    )
    if shape_m:
        batch_n = int(shape_m.group(1))
        actual_dim = int(shape_m.group(2))
        expected_dim = int(shape_m.group(3))
        out_dim = int(shape_m.group(4))
    else:
        size_m = re.search(r"torch\.Size\(\[(\d+),\s*(\d+)\]\)\s*==\s*\((\d+),\s*(\d+)\)", stdout)
        if size_m:
            batch_n = int(size_m.group(1))
            actual_dim = int(size_m.group(2))
            expected_dim = int(size_m.group(4))
        else:
            chan_m = re.search(
                r"expected .*? to have (\d+) channels?, but got (\d+)|size of tensor a \((\d+)\) must match the size of tensor b \((\d+)\)",
                stdout,
            )
            if chan_m:
                expected_dim = int(chan_m.group(1) or chan_m.group(4))
                actual_dim = int(chan_m.group(2) or chan_m.group(3))
            else:
                return None

    # Identify receiving nn.Module + layer from Model Profile matching expected_dim (and out_dim if available)
    receiving_layer = "unknown"
    receiving_file = "unknown"
    for fw in model_profile.get("frameworks", []):
        if fw.get("framework") == "pytorch":
            for arch in fw.get("architectures", []):
                for lyr in arch.get("layers", []):
                    args = lyr.get("args", [])
                    if len(args) >= 2 and str(expected_dim) == str(args[0]).strip():
                        if out_dim is None or str(out_dim) == str(args[1]).strip():
                            receiving_layer = f"{arch['class_name']}.{lyr['attr']} ({lyr['layer_type']}({','.join(args)}))"
                            receiving_file = f"{arch['file']}:{lyr['line']}"
                            break

    # Extract user-code traceback frames ONLY (excluding site-packages / stdlib)
    user_frames: List[Dict[str, Any]] = []
    project_files = {f["path"] for f in context.get("files", [])}
    for m_frame in re.finditer(r"([A-Za-z0-9_./\\\-]+\.py):(\d+):(?:\s+in\s+([A-Za-z0-9_<>]+))?", stdout):
        fpath_raw = m_frame.group(1).replace("\\", "/")
        ln = int(m_frame.group(2))
        fn = m_frame.group(3) or ""
        if "site-packages" in fpath_raw or "torch/nn" in fpath_raw or "Python" in fpath_raw:
            continue
        rel = next((pf for pf in project_files if fpath_raw.endswith(pf)), fpath_raw)
        user_frames.append({"file": rel, "line": ln, "function": fn})

    # Trace backwards via AST / context graph to locate the EXACT user function & line producing the input tensor!
    origin_file: Optional[str] = None
    origin_func: Optional[str] = None
    origin_line: Optional[int] = None
    origin_code: str = ""
    is_placeholder_generator = False

    import ast as _ast

    for f in context.get("files", []):
        if f["language"] != "python" or f["is_test"]:
            continue
        rel = f["path"]
        src_text = (project_dir / rel).read_text(encoding="utf-8", errors="ignore")
        if "nn.Module" in src_text:
            continue
        try:
            tree = _ast.parse(src_text)
        except SyntaxError:
            continue
        for node in _ast.walk(tree):
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                for sub in _ast.walk(node):
                    seg = _ast.get_source_segment(src_text, sub) or ""
                    # 1. Explicit torch placeholder with literal dimension matching actual_dim
                    if actual_dim is not None and re.search(
                        rf"torch\.(ones|zeros|randn|empty)\(\s*\([^,]+,\s*{actual_dim}\b", seg
                    ):
                        origin_file, origin_func, origin_line = rel, node.name, int(sub.lineno)
                        origin_code = seg.strip()
                        is_placeholder_generator = True
                        break
                    # 2. Explicit slice `[:6]` on semantic feature schema
                    if (
                        actual_dim is not None
                        and isinstance(sub, _ast.Subscript)
                        and isinstance(sub.slice, _ast.Slice)
                        and isinstance(sub.slice.upper, _ast.Constant)
                        and sub.slice.upper.value == actual_dim
                    ):
                        origin_file, origin_func, origin_line = rel, node.name, int(sub.lineno)
                        origin_code = seg.strip()
                        is_placeholder_generator = False
                        break
                if origin_file:
                    break
        if origin_file:
            break

    if not origin_file and user_frames:
        test_frame = user_frames[0]
        origin_file = test_frame["file"]
        origin_func = test_frame["function"]
        origin_line = test_frame["line"]

    return {
        "traced_to_user_source": origin_file is not None,
        "source_file": origin_file,
        "source_function": origin_func,
        "source_line": origin_line,
        "source_expression": origin_code,
        "is_placeholder_generator": is_placeholder_generator,
        "receiving_layer": receiving_layer,
        "receiving_file": receiving_file,
        "original_input_shape": [batch_n, actual_dim] if batch_n is not None else None,
        "actual_feature_dim": actual_dim,
        "expected_feature_dim": expected_dim,
        "user_traceback_frames": user_frames,
    }


def run_project_pytest_diagnostics(project_dir: Path, timeout_sec: int = 25) -> Dict[str, Any]:
    """Execute actual pytest inside project_dir via Shared IsolatedExecutionService."""
    from backend.app.execution.sandbox import execution_service

    return execution_service.run_python_tests(
        project_dir,
        dashboard_type="adaptive_engineer",
        timeout_sec=timeout_sec,
    )


def _is_dynamic_sql_expr(expr: Any, tainted_vars: set[str]) -> bool:
    """Return True if an AST expression constructs SQL dynamically via +, f-string, %, or .format."""
    import ast as _ast

    if isinstance(expr, _ast.Name):
        return expr.id in tainted_vars
    if isinstance(expr, (_ast.JoinedStr,)):
        return any(tok in _ast.unparse(expr).upper() for tok in ("SELECT ", "INSERT ", "UPDATE ", "DELETE ", "WHERE ", "DROP "))
    if isinstance(expr, _ast.BinOp) and isinstance(expr.op, (_ast.Add, _ast.Mod)):
        seg_u = _ast.unparse(expr).upper()
        return any(tok in seg_u for tok in ("SELECT ", "INSERT ", "UPDATE ", "DELETE ", "WHERE ", "DROP "))
    if isinstance(expr, _ast.Call) and isinstance(expr.func, _ast.Attribute) and expr.func.attr == "format":
        seg_u = _ast.unparse(expr).upper()
        return any(tok in seg_u for tok in ("SELECT ", "INSERT ", "UPDATE ", "DELETE ", "WHERE ", "DROP "))
    return False


def analyze_python_security_and_logic_sinks(project_dir: Path, context: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Detect Python SQL injection (CWE-89), unclosed DB handles (CWE-404), and unchecked len() division."""
    import ast as _ast

    findings: List[Dict[str, Any]] = []
    for f in context.get("files", []):
        if f.get("language") != "python" or f.get("is_test"):
            continue
        rel = f["path"]
        p = project_dir / rel
        if not p.exists():
            continue
        src = p.read_text(encoding="utf-8", errors="ignore")
        try:
            tree = _ast.parse(src, filename=rel)
        except SyntaxError:
            continue

        for node in _ast.walk(tree):
            if not isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                continue
            fn_name = node.name
            tainted_vars: set[str] = set()
            has_try_finally = any(isinstance(sub, _ast.Try) and bool(sub.finalbody) for sub in _ast.walk(node))
            has_with_stmt = any(isinstance(sub, (_ast.With, _ast.AsyncWith)) for sub in _ast.walk(node))
            connect_line: Optional[int] = None
            has_close_call = False
            has_len_guard = False

            for sub in _ast.walk(node):
                if isinstance(sub, _ast.Assign):
                    if _is_dynamic_sql_expr(sub.value, tainted_vars):
                        for tgt in sub.targets:
                            if isinstance(tgt, _ast.Name):
                                tainted_vars.add(tgt.id)
                elif isinstance(sub, _ast.If):
                    test_src = _ast.unparse(sub.test)
                    if "len(" in test_src or re.search(r"\bnot\s+[A-Za-z_]\w*", test_src):
                        has_len_guard = True

            for sub in _ast.walk(node):
                if isinstance(sub, _ast.Call) and isinstance(sub.func, _ast.Attribute):
                    attr = sub.func.attr
                    if attr in {"execute", "executemany"} and sub.args:
                        if _is_dynamic_sql_expr(sub.args[0], tainted_vars):
                            findings.append({
                                "file": rel,
                                "line": int(sub.lineno),
                                "function": fn_name,
                                "category": "SECURITY_VULNERABILITY",
                                "confirmed": True,
                                "root_cause": f"CWE-89 SQL Injection in '{fn_name}': dynamic SQL string passed to .{attr}() allows untrusted input to alter query structure.",
                                "evidence": f"Unsanitized string concatenation/formatting into .{attr}() at {rel}:{sub.lineno}",
                                "correction": "Use parameterized SQL placeholders (`?` or `%s`) and pass user values as parameter tuple.",
                                "requirements": ["ast_parse", "security_sql_injection_check", "pytest"],
                            })
                    elif attr == "connect":
                        connect_line = int(sub.lineno)
                    elif attr == "close":
                        has_close_call = True
                elif isinstance(sub, _ast.BinOp) and isinstance(sub.op, _ast.Div):
                    r_seg = _ast.unparse(sub.right)
                    if "len(" in r_seg and not has_len_guard:
                        findings.append({
                            "file": rel,
                            "line": int(sub.lineno),
                            "function": fn_name,
                            "category": "RUNTIME_OR_LOGIC_ERROR",
                            "confirmed": False,
                            "root_cause": f"Potential ZeroDivisionError in '{fn_name}': divides by `{r_seg}` without empty-collection guard.",
                            "evidence": f"Unchecked `/{r_seg}` expression at {rel}:{sub.lineno}",
                            "correction": "Guard against empty sequence (`if not items:` / `len == 0`) before division.",
                            "requirements": ["ast_parse", "pytest"],
                        })

            if connect_line and not has_try_finally and not has_with_stmt:
                leak_msg = (
                    f"CWE-404 Unprotected DB resource handle in '{fn_name}': connection.close() is skipped if query execution raises an exception."
                    if has_close_call
                    else f"CWE-404 Unclosed DB resource handle in '{fn_name}': database connect() opened without close(), try/finally, or with-statement."
                )
                findings.append({
                    "file": rel,
                    "line": connect_line,
                    "function": fn_name,
                    "category": "MEMORY_OR_SECURITY",
                    "confirmed": True,
                    "root_cause": leak_msg,
                    "evidence": f"connect() at {rel}:{connect_line} without try/finally or with-context cleanup.",
                    "correction": "Wrap DB operations in `try ... finally: connection.close()` or `with contextlib.closing(...)`.",
                    "requirements": ["ast_parse", "security_resource_leak_check", "pytest"],
                })
    return findings


def analyze_project_root_causes(project_dir: Path) -> Dict[str, Any]:
    """Run complete read-only multi-evidence diagnosis without modifying files."""
    root = project_dir.resolve()
    context = build_project_context_graph(root)
    model_profile = build_model_compatibility_profile(root, context)
    dep_conflicts = _check_dependency_conflicts(context)
    import_issues, api_issues = _check_python_imports_and_apis(root, context)
    pytest_res = run_project_pytest_diagnostics(root)

    root_causes: List[Dict[str, Any]] = []
    idx = 1

    def add_cause(
        *,
        file: str,
        line: int,
        col: int,
        category: str,
        root_cause: str,
        evidence: str,
        confirmed: bool,
        affected_functions: List[str],
        affected_modules: List[str],
        proposed_correction: str,
        validation_requirements: List[str],
    ) -> None:
        nonlocal idx
        root_causes.append(
            {
                "error_id": f"ERR-{idx:03d}",
                "affected_file": file,
                "line": int(line),
                "col": int(col),
                "category": category,
                "confirmed_status": "CONFIRMED" if confirmed else "SUSPECTED",
                "root_cause": root_cause,
                "supporting_evidence": evidence,
                "related_dependencies": affected_modules,
                "affected_functions": affected_functions,
                "affected_modules": affected_modules,
                "downstream_consequences": (
                    f"Impacts dependents of {', '.join(affected_modules)}" if affected_modules else "Local execution failure"
                ),
                "proposed_correction": proposed_correction,
                "confidence": "HIGH (direct diagnostic match)" if confirmed else "MEDIUM (heuristic/static match)",
                "validation_requirements": validation_requirements,
            }
        )
        idx += 1

    for syn in context["syntax_errors"]:
        add_cause(
            file=syn["file"],
            line=syn["line"],
            col=syn["col"],
            category="SYNTAX_ERROR",
            root_cause=f"Invalid syntax in {syn['file']}: {syn['message']}",
            evidence=f"Parser diagnostic at L{syn['line']}:{syn['col']}: {syn['text'] or syn['message']}",
            confirmed=True,
            affected_functions=[],
            affected_modules=[syn["file"]],
            proposed_correction=f"Fix syntax near line {syn['line']} in {syn['file']}.",
            validation_requirements=["ast_parse", "py_compile", "pytest"],
        )

    for imp in import_issues:
        add_cause(
            file=imp["file"],
            line=imp["line"],
            col=1,
            category="IMPORT_ERROR",
            root_cause=imp["reason"],
            evidence=f"Static import resolver against Project Context Graph & environment packages.",
            confirmed=True,
            affected_functions=[],
            affected_modules=[imp["module"], imp["file"]],
            proposed_correction=f"Correct import path/symbol '{imp['module']}' at {imp['file']}:{imp['line']}.",
            validation_requirements=["ast_parse", "import_check", "pytest"],
        )

    for dc in dep_conflicts:
        add_cause(
            file=dc["file"],
            line=dc["line"],
            col=1,
            category="DEPENDENCY_CONFLICT",
            root_cause=dc["reason"],
            evidence=f"Dependency manifest '{dc['file']}' line {dc['line']}: {dc['package']} {dc['spec']}",
            confirmed=True,
            affected_functions=[],
            affected_modules=[dc["package"], dc["file"]],
            proposed_correction=f"Resolve incompatible or missing dependency constraint for '{dc['package']}'.",
            validation_requirements=["dependency_check"],
        )

    for api in api_issues:
        add_cause(
            file=api["file"],
            line=api["line"],
            col=1,
            category="API_INCOMPATIBILITY",
            root_cause=api["reason"],
            evidence=f"Call site in {api['caller']} vs definition {api['def_file']}:{api['def_line']}",
            confirmed=True,
            affected_functions=[api["caller"], api["callee"]],
            affected_modules=[api["file"], api["def_file"]],
            proposed_correction=f"Align call site '{api['callee']}' in {api['file']}:{api['line']} with target signature.",
            validation_requirements=["ast_parse", "api_signature_check", "pytest"],
        )

    # C/C++ memory/pointer/KB diagnostics
    for rel, cg in context["c_graphs"].items():
        for pf in cg.get("pointer_findings", []):
            add_cause(
                file=rel,
                line=pf["line"],
                col=1,
                category="MEMORY_OR_SECURITY",
                root_cause=f"{pf['cwe_hint']} ({pf['rule_id']}): {pf['explanation']}",
                evidence=f"Control-flow pointer lifecycle analyzer on {rel}:{pf['line']} ({pf['pattern']})",
                confirmed=True,
                affected_functions=[f["name"] for f in cg.get("functions", [])],
                affected_modules=[rel],
                proposed_correction=f"Guard pointer lifetime/NULL state at {rel}:{pf['line']}.",
                validation_requirements=["tree_sitter_parse", "pointer_safety", "onnx_audit"],
            )
        for kb in cg.get("kb_matches", []):
            if kb.get("rule_id") == "KB-001" or kb.get("cwe_hint") in {"CWE-120", "CWE-787", "CWE-134"}:
                add_cause(
                    file=rel,
                    line=kb.get("line", 1),
                    col=1,
                    category="SECURITY_VULNERABILITY",
                    root_cause=f"{kb.get('cwe_hint')} ({kb.get('rule_id')}): {kb.get('explanation')}",
                    evidence=f"Static KB rule {kb.get('rule_id')} matched API '{kb.get('pattern')}' at L{kb.get('line', 1)}",
                    confirmed=False,
                    affected_functions=[f["name"] for f in cg.get("functions", [])],
                    affected_modules=[rel],
                    proposed_correction=f"Replace unsafe '{kb.get('pattern')}' with bounded alternative.",
                    validation_requirements=["tree_sitter_parse", "pointer_safety", "onnx_audit"],
                )

    for py_find in analyze_python_security_and_logic_sinks(root, context):
        add_cause(
            file=py_find["file"],
            line=py_find["line"],
            col=1,
            category=py_find["category"],
            root_cause=py_find["root_cause"],
            evidence=py_find["evidence"],
            confirmed=py_find["confirmed"],
            affected_functions=[py_find["function"]],
            affected_modules=[py_find["file"]],
            proposed_correction=py_find["correction"],
            validation_requirements=py_find["requirements"],
        )

    # Runtime pytest errors & tensor shape / logical errors
    if pytest_res["executed"] and not pytest_res["passed"]:
        summary_text = pytest_res["stdout"]
        is_shape = any(tok in summary_text for tok in ("mat1 and mat2 shapes", "size mismatch", "shape", "expected input"))
        if is_shape:
            trace = _trace_user_source_tensor_origin(root, context, model_profile, summary_text)
            src_file = (
                trace["source_file"]
                if trace and trace.get("source_file")
                else pytest_res["failing_cases"][0].get("file", "unknown")
            )
            src_line = (
                int(trace["source_line"])
                if trace and trace.get("source_line")
                else pytest_res["failing_cases"][0].get("line", 1)
            )
            traced = bool(trace and trace.get("traced_to_user_source") and trace.get("source_function") and src_file != "unknown")
            rec_layer = trace.get("receiving_layer", "unknown") if trace else "unknown"
            act_dim = trace.get("actual_feature_dim") if trace else None
            exp_dim = trace.get("expected_feature_dim") if trace else None
            orig_shape = trace.get("original_input_shape") if trace else None
            src_fn = trace.get("source_function") if trace else None
            is_placeholder = bool(trace and trace.get("is_placeholder_generator"))

            detail_desc = (
                f"Tensor shape mismatch: source function '{src_fn}' ({src_file}:{src_line}) "
                f"produced shape {orig_shape} (actual_dim={act_dim}), while layer {rec_layer} "
                f"at {trace.get('receiving_file')} expects feature dim={exp_dim}."
                if traced
                else "Tensor shape mismatch detected, but user-code tensor origin could not be verified past framework internals."
            )
            if is_placeholder:
                detail_desc += " Source generates constant placeholder tensor (`torch.ones/zeros/randn`) with no feature schema."

            root_causes.append(
                {
                    "error_id": f"ERR-{idx:03d}",
                    "affected_file": src_file,
                    "line": src_line,
                    "col": 1,
                    "category": "TENSOR_SHAPE_MISMATCH",
                    "confirmed_status": "CONFIRMED" if traced else "ROOT CAUSE UNVERIFIED",
                    "root_cause": detail_desc,
                    "supporting_evidence": f"Traced user origin {src_file}:{src_line} ({src_fn}) -> {rec_layer} | Raw error: {summary_text[-700:]}",
                    "related_dependencies": [m.get("file", "") for m in context["files"] if m["language"] == "python"],
                    "affected_functions": [f for f in [src_fn] if f],
                    "affected_modules": [src_file, trace.get("receiving_file", "") if trace else ""],
                    "downstream_consequences": f"Fails forward matrix multiply inside {rec_layer}.",
                    "proposed_correction": (
                        "Refuse placeholder padding; require domain feature definitions for missing columns."
                        if is_placeholder
                        else "Restore missing semantic feature keys/computations in preprocessing without altering target model architecture."
                    ),
                    "confidence": "HIGH (AST + traceback user-source trace)" if traced else "UNVERIFIED (framework traceback only)",
                    "validation_requirements": ["pytest", "pytorch_forward_shape_check", "semantic_feature_check"],
                    "source_trace": trace,
                }
            )
            idx += 1
        else:
            for fc in pytest_res["failing_cases"]:
                f_file = fc.get("file", context["test_files"][0] if context["test_files"] else "unknown")
                traced_user = f_file != "unknown" and "site-packages" not in f_file
                root_causes.append(
                    {
                        "error_id": f"ERR-{idx:03d}",
                        "affected_file": f_file,
                        "line": int(fc.get("line", 1)),
                        "col": 1,
                        "category": "RUNTIME_OR_LOGIC_ERROR",
                        "confirmed_status": "CONFIRMED" if traced_user else "ROOT CAUSE UNVERIFIED",
                        "root_cause": fc.get("summary") or f"Failing test {fc['nodeid']}",
                        "supporting_evidence": summary_text[-1200:],
                        "related_dependencies": [fc.get("file", "")],
                        "affected_functions": [fc["nodeid"]],
                        "affected_modules": [fc.get("file", "")],
                        "downstream_consequences": f"Test failure on {fc['nodeid']}",
                        "proposed_correction": f"Fix failing logic or runtime exception causing {fc['nodeid']}.",
                        "confidence": "HIGH (direct test traceback)" if traced_user else "UNVERIFIED",
                        "validation_requirements": ["py_compile", "pytest"],
                    }
                )
                idx += 1

    # Check ML framework blockers or checkpoint failures
    for fw in model_profile.get("frameworks", []):
        if fw.get("status") == "BLOCKED":
            add_cause(
                file="(environment)",
                line=1,
                col=1,
                category="BLOCKED_ML_FRAMEWORK",
                root_cause=fw.get("reason", f"{fw['framework']} unavailable"),
                evidence=f"Framework probe for {fw['framework']} detected framework_installed=False",
                confirmed=True,
                affected_functions=[],
                affected_modules=[fw["framework"]],
                proposed_correction=f"Install {fw['framework']} or execute on compatible target environment.",
                validation_requirements=["framework_installed"],
            )
        for ck in fw.get("checkpoint_checks", []):
            if not ck.get("loaded", True):
                add_cause(
                    file=ck["file"],
                    line=1,
                    col=1,
                    category="MODEL_LOAD_FAILURE",
                    root_cause=f"Checkpoint load failed: {ck.get('error')}",
                    evidence=f"torch.load('{ck['file']}') raised error: {ck.get('error')}",
                    confirmed=True,
                    affected_functions=[],
                    affected_modules=[ck["file"]],
                    proposed_correction="Fix corrupted checkpoint path or state_dict key/shape mismatch.",
                    validation_requirements=["checkpoint_load", "pytorch_forward_shape_check"],
                )

    compiler_tools = {k: shutil.which(k) is not None for k in ("gcc", "g++", "clang", "pytest", "node")}
    return {
        "context": context,
        "model_profile": model_profile,
        "baseline_pytest": pytest_res,
        "root_causes": root_causes,
        "compiler_tools": compiler_tools,
    }
