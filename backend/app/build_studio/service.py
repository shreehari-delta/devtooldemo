"""Autonomous Build Studio multi-agent synthesis, isolated execution, bounded recovery, and verification engine."""

from __future__ import annotations

import ast
import concurrent.futures
import json
import os
import re
import shutil
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.app.config import settings
from backend.app.core.security import atomic_write_bytes, sha256_text
from backend.app.database import db
from backend.app.execution.sandbox import execution_service
from backend.app.hybrid_ai.providers import ChatMessage
from backend.app.hybrid_ai.router import RoutedExecutionResult, TaskComplexity, router
from backend.app.hybrid_ai.workflow import WorkflowContext, WorkflowState, engine
from backend.app.services.secret_firewall import sanitize_context

def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip()).strip("-").lower() or "generated-project"


def _safe_rel_path(root: Path, rel_path: str) -> Path:
    """Validate relative path stays strictly inside the isolated project workspace."""
    norm = rel_path.replace("\\", "/").strip().lstrip("/")
    if not norm or ".." in Path(norm).parts or ":" in norm:
        raise ValueError(f"Unsafe relative file path rejected: '{rel_path}'")
    resolved_root = root.resolve()
    target = (resolved_root / norm).resolve()
    try:
        target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Path traversal escaped workspace: '{rel_path}'") from exc
    return target


def _parse_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from raw or fenced LLM output."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(text[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("Model output did not contain a valid JSON object.")


_IGNORED_PARTS = {"__pycache__", "node_modules", ".pytest_cache", ".git", ".venv", "venv", ".mypy_cache"}


def _iter_project_files(root: Path) -> List[Path]:
    """List workspace files excluding caches, VCS metadata, and installed dependencies."""
    return [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and not any(part in _IGNORED_PARTS for part in p.relative_to(root).parts)
    ]


def _safe_run(
    args: List[str],
    *,
    cwd: Path,
    timeout: int = 30,
) -> Dict[str, Any]:
    """Execute command via shared IsolatedExecutionService (shell=False, stripped env, timeout, SQLite log)."""
    res = execution_service.execute_command(
        args,
        cwd=cwd,
        dashboard_type="build_studio",
        timeout_sec=timeout,
    )
    return {
        "executed": res["executed"],
        "cmd": res["command"],
        "exit_code": res["exit_code"],
        "stdout": res["stdout"],
        "stderr": res["stderr"],
        "duration_ms": res.get("duration_ms"),
        "isolation": res.get("isolation"),
    }


def _record_model_call(stage: str, exec_res: RoutedExecutionResult) -> Dict[str, Any]:
    usage = exec_res.response.usage if exec_res.response else None
    return {
        "stage": stage,
        "ok": exec_res.ok,
        "provider": exec_res.decision.provider.value,
        "model_id": exec_res.decision.model_name,
        "is_local": exec_res.decision.is_local,
        "latency_ms": exec_res.response.latency_ms if exec_res.response else 0.0,
        "total_tokens": usage.total_tokens if usage else 0,
        "estimated_cost_usd": usage.estimated_cost_usd if usage else 0.0,
        "error": exec_res.configuration_issue or exec_res.error if not exec_res.ok else None,
    }


class RequirementsAgent:
    """Extracts structured requirements and essential clarifications via HybridModelRouter."""

    SYSTEM_PROMPT = (
        "You are CausalGate Requirements Intelligence Agent. "
        "Analyze the user software requirement and return ONLY valid JSON with keys: "
        "summary (string), objectives (list[str]), functional_requirements (list[str]), "
        "non_functional_requirements (list[str]), features (list[str]), user_roles (list[str]), "
        "database_needs (dict with required: bool, engine: str, entities: list[str]), "
        "apis (list[str]), security_requirements (list[str]), technology_preferences (list[str]), "
        "acceptance_criteria (list[str]), clarification_questions (list[str] - ONLY include up to 3 critical missing questions if genuinely ambiguous, else empty list), "
        "complexity ('simple'|'moderate'|'complex')."
    )

    def extract(
        self,
        requirement: str,
        *,
        task_id: str,
        preferred_provider: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], RoutedExecutionResult]:
        exec_res = router.generate(
            [
                ChatMessage(role="system", content=self.SYSTEM_PROMPT),
                ChatMessage(role="user", content=f"Requirement:\n{requirement}"),
            ],
            task_name="requirements_extraction",
            task_id=task_id,
            complexity=TaskComplexity.MODERATE,
            preferred_provider=preferred_provider,
            json_mode=True,
        )
        if not exec_res.ok or exec_res.response is None:
            return None, exec_res
        try:
            parsed = _parse_json_object(exec_res.response.text)
            parsed.setdefault("objectives", [])
            parsed.setdefault("functional_requirements", [])
            parsed.setdefault("non_functional_requirements", [])
            parsed.setdefault("features", [])
            parsed.setdefault("user_roles", [])
            parsed.setdefault("database_needs", {"required": False, "engine": "none", "entities": []})
            parsed.setdefault("apis", [])
            parsed.setdefault("security_requirements", [])
            parsed.setdefault("technology_preferences", [])
            parsed.setdefault("acceptance_criteria", [])
            parsed.setdefault("clarification_questions", [])
            return parsed, exec_res
        except Exception as exc:
            exec_res.ok = False
            exec_res.error = f"Requirements JSON parse failed: {exc}"
            return None, exec_res


class ArchitectureAgent:
    """Generates project-specific architecture tailored to extracted requirements."""

    SYSTEM_PROMPT = (
        "You are CausalGate Architecture Agent. Design a tailored, runnable software architecture "
        "(e.g., fastapi, react, mern, nodejs, fullstack, ai_ml, security, or python_module) matching the requirements. "
        "Prefer runnable stacks verifiable with available Python/Node runtimes. "
        "Return ONLY valid JSON with keys: project_type (str), type (str), backend (str), frontend (str), "
        "database (str), authentication (str), security_controls (list[str]), "
        "api_spec (list[dict with method, path, description]), file_layout (list[str])."
    )

    def design(
        self,
        req_intel: Dict[str, Any],
        project_name: str,
        *,
        clarifications: Optional[Dict[str, str]] = None,
        task_id: str,
        preferred_provider: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], RoutedExecutionResult]:
        user_msg = json.dumps(
            {
                "project_name": project_name,
                "requirements": req_intel,
                "clarification_answers": clarifications or {},
            },
            indent=2,
        )
        exec_res = router.generate(
            [
                ChatMessage(role="system", content=self.SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_msg),
            ],
            task_name="architecture_design",
            task_id=task_id,
            complexity=TaskComplexity.COMPLEX,
            preferred_provider=preferred_provider,
            json_mode=True,
        )
        if not exec_res.ok or exec_res.response is None:
            return None, exec_res
        try:
            arch = _parse_json_object(exec_res.response.text)
            arch.setdefault("type", arch.get("project_type", "Software System"))
            arch.setdefault("file_layout", [])
            return arch, exec_res
        except Exception as exc:
            exec_res.ok = False
            exec_res.error = f"Architecture JSON parse failed: {exc}"
            return None, exec_res


class TaskPlanningAgent:
    """Produces a dependency-aware DAG plan with disjoint file ownership per task."""

    SYSTEM_PROMPT = (
        "You are CausalGate Task Planning Agent. Create a dependency-aware task plan DAG for generating the project. "
        "Each task must own disjoint target_files so parallel waves never write to the same file. "
        "Return ONLY valid JSON: {\"tasks\": [{\"id\": str, \"title\": str, \"role\": str, "
        "\"depends_on\": list[str], \"target_files\": list[str]}]}. "
        "Always include tests and README.md in target_files across the plan."
    )

    def plan(
        self,
        req_intel: Dict[str, Any],
        arch: Dict[str, Any],
        *,
        task_id: str,
        preferred_provider: Optional[str] = None,
    ) -> Tuple[Optional[List[Dict[str, Any]]], RoutedExecutionResult]:
        exec_res = router.generate(
            [
                ChatMessage(role="system", content=self.SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=json.dumps({"requirements": req_intel, "architecture": arch}, indent=2),
                ),
            ],
            task_name="task_planning",
            task_id=task_id,
            complexity=TaskComplexity.MODERATE,
            preferred_provider=preferred_provider,
            json_mode=True,
        )
        if not exec_res.ok or exec_res.response is None:
            return None, exec_res
        try:
            obj = _parse_json_object(exec_res.response.text)
            tasks = obj.get("tasks")
            if not isinstance(tasks, list) or not tasks:
                raise ValueError("Task plan returned empty task list.")
            seen_files: set[str] = set()
            normalized: List[Dict[str, Any]] = []
            for idx, t in enumerate(tasks, start=1):
                tid = str(t.get("id") or idx)
                owned: List[str] = []
                for tf in t.get("target_files") or []:
                    clean_tf = str(tf).replace("\\", "/").strip().lstrip("/")
                    if clean_tf and clean_tf not in seen_files:
                        seen_files.add(clean_tf)
                        owned.append(clean_tf)
                normalized.append({
                    "id": tid,
                    "title": str(t.get("title") or f"Task {tid}"),
                    "role": str(t.get("role") or "Engineer"),
                    "depends_on": [str(d) for d in (t.get("depends_on") or [])],
                    "target_files": owned,
                    "status": "PENDING",
                })
            return normalized, exec_res
        except Exception as exc:
            exec_res.ok = False
            exec_res.error = f"Task planning JSON parse failed: {exc}"
            return None, exec_res

    @staticmethod
    def build_waves(tasks: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """Topologically sort tasks into dependency waves for safe parallel execution."""
        remaining = {t["id"]: t for t in tasks}
        completed: set[str] = set()
        waves: List[List[Dict[str, Any]]] = []
        while remaining:
            ready = [
                t for t in remaining.values()
                if all(dep in completed for dep in t.get("depends_on", []))
            ]
            if not ready:
                # Cycle fallback: take next remaining item sequentially
                first_id = next(iter(remaining))
                ready = [remaining[first_id]]
            waves.append(ready)
            for t in ready:
                completed.add(t["id"])
                remaining.pop(t["id"], None)
        return waves


class CodeGenerationAgent:
    """Generates multi-file project artifacts per task wave via HybridModelRouter."""

    SYSTEM_PROMPT = (
        "You are CausalGate Specialist Code Generation Agent. "
        "Generate complete, clean, runnable source files for the assigned task and target_files. "
        "Do NOT leave TODO stubs or placeholder pass bodies. Ensure imports match the shared project layout. "
        "Return ONLY valid JSON: {\"files\": [{\"path\": str, \"content\": str}]}."
    )

    def generate_for_task(
        self,
        *,
        task: Dict[str, Any],
        project_name: str,
        requirement: str,
        req_intel: Dict[str, Any],
        arch: Dict[str, Any],
        existing_files: Dict[str, str],
        task_id: str,
        preferred_provider: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, str]], RoutedExecutionResult]:
        context_summary = {
            path: content[:1200] for path, content in list(existing_files.items())[:12]
        }
        prompt = json.dumps(
            {
                "project_name": project_name,
                "requirement": requirement,
                "task": task,
                "architecture": arch,
                "functional_requirements": req_intel.get("functional_requirements", []),
                "existing_project_files_preview": context_summary,
            },
            indent=2,
        )
        exec_res = router.generate(
            [
                ChatMessage(role="system", content=self.SYSTEM_PROMPT),
                ChatMessage(role="user", content=prompt),
            ],
            task_name=f"codegen_{task.get('role', 'engineer')}",
            task_id=task_id,
            complexity=TaskComplexity.COMPLEX,
            preferred_provider=preferred_provider,
            json_mode=True,
        )
        if not exec_res.ok or exec_res.response is None:
            return None, exec_res
        try:
            obj = _parse_json_object(exec_res.response.text)
            files_list = obj.get("files")
            if not isinstance(files_list, list):
                raise ValueError("Missing 'files' list in codegen response.")
            out: Dict[str, str] = {}
            for item in files_list:
                p = str(item.get("path", "")).replace("\\", "/").strip().lstrip("/")
                c = str(item.get("content", ""))
                if p and c.strip():
                    out[p] = c
            return out, exec_res
        except Exception as exc:
            exec_res.ok = False
            exec_res.error = f"Codegen JSON parse failed: {exc}"
            return None, exec_res


class BuildExecutionAndRecoveryAgent:
    """Runs isolated compilation, syntax/type/test checks, and bounded LLM repair retries."""

    REPAIR_SYSTEM_PROMPT = (
        "You are CausalGate Build Repair Agent. Fix the reported build or test failure cleanly. "
        "CRITICAL: Never delete, skip, or weaken test assertions to make tests pass. "
        "Return ONLY valid JSON: {\"files\": [{\"path\": str, \"content\": str}], \"note\": str}."
    )

    def verify_workspace(self, root: Path, *, install_deps: bool = False) -> Dict[str, Any]:
        logs: List[str] = []
        checks: List[Dict[str, Any]] = []
        py_files = sorted(p for p in root.rglob("*.py") if ".venv" not in p.parts and "__pycache__" not in p.parts)
        test_files = [
            p for p in py_files
            if p.name.startswith("test_") or p.name.endswith("_test.py") or "tests" in p.parts
        ]
        pkg_json = root / "package.json"
        req_txt = root / "requirements.txt"

        overall_ok = True
        blocked_reason: Optional[str] = None

        # 1. Optional isolated dependency install (disabled by default unless explicitly requested)
        if install_deps and req_txt.exists():
            res = _safe_run([sys.executable, "-m", "pip", "install", "--quiet", "-r", str(req_txt)], cwd=root, timeout=90)
            logs.append(f"$ {res['cmd']}\n{res['stdout']}\n{res['stderr']}".strip())
            checks.append({"check": "pip_install", **res})
            if not res["executed"] or res["exit_code"] != 0:
                overall_ok = False

        # 2. Python AST + compileall check
        if py_files:
            ast_errors: List[str] = []
            for pf in py_files:
                try:
                    ast.parse(pf.read_text(encoding="utf-8", errors="replace"), filename=str(pf.relative_to(root)))
                except SyntaxError as exc:
                    ast_errors.append(f"{pf.relative_to(root)}:{exc.lineno}: {exc.msg}")
            if ast_errors:
                overall_ok = False
                logs.append("Python AST syntax errors:\n" + "\n".join(ast_errors))
                checks.append({"check": "python_ast", "executed": True, "exit_code": 1, "stderr": "\n".join(ast_errors)})
            else:
                comp = _safe_run([sys.executable, "-m", "compileall", "-q", "."], cwd=root, timeout=25)
                logs.append(f"$ {comp['cmd']} -> exit={comp['exit_code']}")
                checks.append({"check": "python_compileall", **comp})
                if comp["exit_code"] != 0:
                    overall_ok = False
                    logs.append(comp["stderr"])

        # 3. Python pytest execution (via shared IsolatedExecutionService)
        if test_files:
            pt_exec = execution_service.run_python_tests(root, dashboard_type="build_studio", timeout_sec=45)
            pt = {
                "executed": pt_exec.get("executed", False),
                "cmd": pt_exec.get("command", "pytest"),
                "exit_code": pt_exec.get("exit_code"),
                "stdout": pt_exec.get("stdout", ""),
                "stderr": pt_exec.get("stderr", ""),
                "passed_count": pt_exec.get("passed_count", 0),
                "failed_count": pt_exec.get("failed_count", 0),
                "skipped_count": pt_exec.get("skipped_count", 0),
            }
            logs.append(f"$ {pt['cmd']}\n{pt['stdout']}\n{pt['stderr']}\nexit_code={pt['exit_code']}".strip())
            checks.append({"check": "pytest", **pt})
            if not pt["executed"] or pt["exit_code"] != 0 or pt.get("skipped_count", 0) > 0:
                overall_ok = False
        elif py_files:
            checks.append({"check": "pytest", "executed": False, "exit_code": None, "stderr": "No Python test files generated."})
            overall_ok = False

        # 4. Node.js / TypeScript / Standalone JS check
        js_files = sorted(
            p for p in root.rglob("*.js")
            if "node_modules" not in p.parts and ".venv" not in p.parts
        )
        if not pkg_json.exists() and js_files and shutil.which("node"):
            for jf in js_files:
                jc = _safe_run(["node", "--check", str(jf)], cwd=root, timeout=15)
                rel_j = str(jf.relative_to(root)).replace("\\", "/")
                logs.append(f"$ node --check {rel_j} -> exit={jc['exit_code']}")
                checks.append({"check": f"js_syntax:{rel_j}", **jc})
                if not jc["executed"] or jc["exit_code"] != 0:
                    overall_ok = False

        if pkg_json.exists():
            try:
                pkg = json.loads(pkg_json.read_text(encoding="utf-8"))
                scripts = pkg.get("scripts") or {}
            except Exception:
                pkg = {}
                scripts = {}
            node_modules = root / "node_modules"
            if not node_modules.exists():
                if install_deps and shutil.which("npm"):
                    ni = _safe_run(["npm", "install", "--no-audit", "--no-fund"], cwd=root, timeout=90)
                    logs.append(f"$ npm install -> exit={ni['exit_code']}\n{ni['stderr']}".strip())
                    checks.append({"check": "npm_install", **ni})
                    if not ni["executed"] or ni["exit_code"] != 0:
                        overall_ok = False
                else:
                    blocked_reason = "Node.js dependencies (node_modules) are not installed in workspace."
                    checks.append({"check": "node_build", "executed": False, "exit_code": None, "stderr": blocked_reason})
            if (root / "node_modules").exists() and "build" in scripts and shutil.which("npm"):
                nb = _safe_run(["npm", "run", "build"], cwd=root, timeout=60)
                logs.append(f"$ npm run build -> exit={nb['exit_code']}\n{nb['stdout']}\n{nb['stderr']}".strip())
                checks.append({"check": "npm_build", **nb})
                if not nb["executed"] or nb["exit_code"] != 0:
                    overall_ok = False

        status = "PASS" if (overall_ok and not blocked_reason) else ("BLOCKED" if blocked_reason and overall_ok else "FAILED")
        return {
            "status": status,
            "passed": status == "PASS",
            "blocked_reason": blocked_reason,
            "isolation": execution_service.isolation_info(),
            "checks": checks,
            "logs": logs,
        }

    def attempt_repair(
        self,
        *,
        root: Path,
        verify_result: Dict[str, Any],
        task_id: str,
        preferred_provider: Optional[str] = None,
    ) -> Tuple[bool, str, RoutedExecutionResult]:
        failed_checks = [c for c in verify_result["checks"] if c.get("exit_code") not in (0, None)]
        files_snapshot: Dict[str, str] = {}
        for p in _iter_project_files(root):
            rel = str(p.relative_to(root)).replace("\\", "/")
            files_snapshot[rel] = p.read_text(encoding="utf-8", errors="replace")[:4000]

        exec_res = router.generate(
            [
                ChatMessage(role="system", content=self.REPAIR_SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=json.dumps(
                        {"failed_checks": failed_checks, "workspace_files": files_snapshot},
                        indent=2,
                    ),
                ),
            ],
            task_name="repair_build_failure",
            task_id=task_id,
            complexity=TaskComplexity.COMPLEX,
            preferred_provider=preferred_provider,
            json_mode=True,
        )
        if not exec_res.ok or exec_res.response is None:
            return False, exec_res.error or "Repair inference failed", exec_res

        try:
            obj = _parse_json_object(exec_res.response.text)
            fixes = obj.get("files") or []
            applied: List[str] = []
            for item in fixes:
                rel = str(item.get("path", "")).replace("\\", "/").strip().lstrip("/")
                content = str(item.get("content", ""))
                if not rel or not content.strip():
                    continue
                # Guard: never allow weakening or replacing existing test files during repair
                fname = Path(rel).name
                if (fname.startswith("test_") or fname.endswith("_test.py")) and (root / rel).exists():
                    continue
                target = _safe_rel_path(root, rel)
                atomic_write_bytes(target, content.encode("utf-8"))
                applied.append(rel)
            note = str(obj.get("note") or f"Updated {applied}")
            return bool(applied), note, exec_res
        except Exception as exc:
            return False, f"Invalid repair payload: {exc}", exec_res


class IndependentReviewAgent:
    """Critic agent verifying requirement coverage, file integrity, security sinks, and real build/test results."""

    def review(
        self,
        *,
        root: Path,
        req_intel: Dict[str, Any],
        verify_result: Dict[str, Any],
        task_id: str,
        preferred_provider: Optional[str] = None,
        codegen_model_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        concerns: List[str] = []
        assertions: List[str] = []
        all_files = _iter_project_files(root)
        if not all_files:
            concerns.append("No project files were generated.")

        total_loc = 0
        for fp in all_files:
            rel = str(fp.relative_to(root)).replace("\\", "/")
            text = fp.read_text(encoding="utf-8", errors="replace")
            total_loc += len(text.splitlines())
            fw = sanitize_context(text)
            if fw["had_secrets"]:
                concerns.append(f"Hardcoded secret pattern found in {rel}")
            if fp.suffix == ".py":
                try:
                    tree = ast.parse(text)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Call):
                            fn = ""
                            if isinstance(node.func, ast.Name):
                                fn = node.func.id
                            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                                fn = f"{node.func.value.id}.{node.func.attr}"
                            if fn in {"os.system", "os.popen", "eval", "exec", "pickle.loads"}:
                                concerns.append(f"Dangerous call `{fn}` found in {rel}:{node.lineno}")
                            if fn in {"subprocess.run", "subprocess.Popen", "subprocess.call"}:
                                for kw in node.keywords:
                                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                        concerns.append(f"Unsafe shell=True subprocess in {rel}:{node.lineno}")
                except SyntaxError as exc:
                    concerns.append(f"Syntax error in {rel}:{exc.lineno}: {exc.msg}")

        assertions.append(f"Audited {len(all_files)} generated file(s) ({total_loc} total lines) for syntax & security sinks.")

        if verify_result["status"] == "PASS":
            assertions.append("All isolated build and test commands passed with exit code 0.")
        elif verify_result["status"] == "BLOCKED":
            concerns.append(f"Verification blocked: {verify_result.get('blocked_reason')}")
        else:
            concerns.append("Build or automated tests failed during isolated execution.")

        # Optional independent LLM requirement-coverage check (advisory; static/test failures always block APPROVED)
        llm_review_note: Optional[str] = None
        reviewer_model_call: Optional[Dict[str, Any]] = None
        if not concerns and all_files:
            file_list = [str(p.relative_to(root)).replace("\\", "/") for p in all_files]
            res = router.generate(
                [
                    ChatMessage(
                        role="system",
                        content=(
                            "You are an independent QA reviewer. Given the functional requirements and generated files, "
                            "reply ONLY in JSON: {\"approved\": bool, \"missing_requirements\": list[str], \"notes\": str}."
                        ),
                    ),
                    ChatMessage(
                        role="user",
                        content=json.dumps(
                            {
                                "functional_requirements": req_intel.get("functional_requirements", []),
                                "generated_files": file_list,
                                "build_checks": [
                                    {"check": c.get("check"), "exit_code": c.get("exit_code")}
                                    for c in verify_result.get("checks", [])
                                ],
                            },
                            indent=2,
                        ),
                    ),
                ],
                task_name="independent_review",
                task_id=task_id,
                complexity=TaskComplexity.MODERATE,
                preferred_provider=preferred_provider,
                prefer_distinct_model=codegen_model_id,
                json_mode=True,
            )
            reviewer_model_call = _record_model_call("independent_review", res)
            if res.ok and res.response is not None:
                try:
                    rv = _parse_json_object(res.response.text)
                    llm_review_note = str(rv.get("notes") or "")
                    if rv.get("approved") is False:
                        for miss in rv.get("missing_requirements") or []:
                            concerns.append(f"Requirement gap flagged by independent reviewer: {miss}")
                except Exception:
                    pass

        decision = "APPROVED" if not concerns else ("BLOCKED" if verify_result["status"] == "BLOCKED" and len(concerns) == 1 else "REJECTED")
        return {
            "status": decision,
            "security_clearance": "PASSED" if not any("Dangerous" in c or "secret" in c.lower() or "shell=True" in c for c in concerns) else "FAILED",
            "findings": concerns,
            "assertions": assertions,
            "llm_review_note": llm_review_note,
            "reviewer_model_call": reviewer_model_call,
            "metrics": {"file_count": len(all_files), "loc": total_loc},
        }


class AutonomousBuildStudioService:
    """Persistent, event-streaming, multi-agent software synthesis orchestrator."""

    def __init__(self) -> None:
        self.req_agent = RequirementsAgent()
        self.arch_agent = ArchitectureAgent()
        self.plan_agent = TaskPlanningAgent()
        self.codegen_agent = CodeGenerationAgent()
        self.exec_agent = BuildExecutionAndRecoveryAgent()
        self.review_agent = IndependentReviewAgent()

    def _persist_project(
        self,
        *,
        project_id: str,
        name: str,
        root: Path,
        requirement: str,
        stage: str,
        build_status: str,
        payload: Dict[str, Any],
    ) -> None:
        db.upsert_build_project(
            project_id=project_id,
            project_name=name,
            project_path=str(root),
            requirement=requirement,
            current_stage=stage,
            build_status=build_status,
            approval_status=str((payload.get("review") or {}).get("status") or "PENDING"),
            payload=payload,
        )

    def _run_pipeline_from_architecture(
        self,
        *,
        ctx: WorkflowContext,
        project_id: str,
        name: str,
        root: Path,
        requirement: str,
        req_intel: Dict[str, Any],
        clarifications: Dict[str, str],
        preferred_provider: Optional[str],
        install_deps: bool,
        terminal: List[str],
        model_calls: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        calls_log: List[Dict[str, Any]] = list(model_calls or [])
        # Architecture
        engine.publish_event(ctx, "stage", "Designing tailored software architecture...", new_state=WorkflowState.ARCHITECTURE_DESIGNED)
        arch, arch_exec = self.arch_agent.design(
            req_intel, name, clarifications=clarifications, task_id=project_id, preferred_provider=preferred_provider
        )
        calls_log.append(_record_model_call("architecture_design", arch_exec))
        if arch is None:
            err = arch_exec.configuration_issue or arch_exec.error or "Architecture synthesis failed."
            terminal.append(f"✗ Architecture blocked: {err}")
            ctx.errors.append(err)
            payload = self._build_payload(
                project_id=project_id,
                name=name,
                root=root,
                requirement=requirement,
                req_intel=req_intel,
                clarifications=clarifications,
                arch={},
                plan=[],
                files_map={},
                verify_result={"status": "BLOCKED", "checks": [], "logs": []},
                review={"status": "BLOCKED", "findings": [err], "assertions": [], "security_clearance": "UNVERIFIED"},
                terminal=terminal,
                route_exec=arch_exec,
                stage=WorkflowState.BLOCKED.value,
                build_status="BLOCKED",
                error=err,
                model_calls=calls_log,
            )
            self._persist_project(project_id=project_id, name=name, root=root, requirement=requirement, stage=WorkflowState.BLOCKED.value, build_status="BLOCKED", payload=payload)
            engine.finish(ctx, WorkflowState.BLOCKED, err)
            return payload

        terminal.append(f"✓ Architecture designed: {arch.get('type')} [{arch_exec.decision.provider.value}:{arch_exec.decision.model_name}]")

        # Dependency-aware Task Planning
        engine.publish_event(ctx, "stage", "Generating dependency-aware task DAG...", new_state=WorkflowState.PLAN_CREATED)
        plan, plan_exec = self.plan_agent.plan(req_intel, arch, task_id=project_id, preferred_provider=preferred_provider)
        calls_log.append(_record_model_call("task_planning", plan_exec))
        if plan is None:
            err = plan_exec.configuration_issue or plan_exec.error or "Task planning failed."
            terminal.append(f"✗ Task planning blocked: {err}")
            ctx.errors.append(err)
            payload = self._build_payload(
                project_id=project_id, name=name, root=root, requirement=requirement, req_intel=req_intel,
                clarifications=clarifications, arch=arch, plan=[], files_map={},
                verify_result={"status": "BLOCKED", "checks": [], "logs": []},
                review={"status": "BLOCKED", "findings": [err], "assertions": [], "security_clearance": "UNVERIFIED"},
                terminal=terminal, route_exec=plan_exec, stage=WorkflowState.BLOCKED.value, build_status="BLOCKED", error=err,
                model_calls=calls_log,
            )
            self._persist_project(project_id=project_id, name=name, root=root, requirement=requirement, stage=WorkflowState.BLOCKED.value, build_status="BLOCKED", payload=payload)
            engine.finish(ctx, WorkflowState.BLOCKED, err)
            return payload

        waves = self.plan_agent.build_waves(plan)
        terminal.append(f"✓ Dependency plan ready: {len(plan)} task(s) across {len(waves)} execution wave(s)")

        # Multi-file Code Generation across waves (parallel per wave with disjoint file ownership)
        engine.publish_event(ctx, "stage", "Synthesizing project source files...", new_state=WorkflowState.GENERATING_CODE)
        generated_files: Dict[str, str] = {}
        last_exec = plan_exec

        for wave_idx, wave in enumerate(waves, start=1):
            engine.publish_event(ctx, "log", f"Executing wave {wave_idx}/{len(waves)} ({len(wave)} task(s))")
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(wave))) as pool:
                fut_map = {
                    pool.submit(
                        self.codegen_agent.generate_for_task,
                        task=t,
                        project_name=name,
                        requirement=requirement,
                        req_intel=req_intel,
                        arch=arch,
                        existing_files=dict(generated_files),
                        task_id=project_id,
                        preferred_provider=preferred_provider,
                    ): t
                    for t in wave
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    t = fut_map[fut]
                    files_dict, cg_exec = fut.result()
                    last_exec = cg_exec
                    calls_log.append(_record_model_call(f"codegen:{t['id']}", cg_exec))
                    if files_dict is None:
                        t["status"] = "FAILED"
                        err = cg_exec.error or f"Codegen failed for task {t['id']}"
                        terminal.append(f"✗ Task {t['id']} ({t['title']}): {err}")
                        continue
                    for rel_path, content in files_dict.items():
                        target = _safe_rel_path(root, rel_path)
                        atomic_write_bytes(target, content.encode("utf-8"))
                        generated_files[rel_path] = content
                    t["status"] = "DONE"
                    terminal.append(f"✓ Task {t['id']} ({t['title']}) wrote {len(files_dict)} file(s)")

        # Build & Test Execution + Bounded Repair Loop
        engine.publish_event(ctx, "stage", "Running isolated build & test suite...", new_state=WorkflowState.BUILDING)
        verify_res = self.exec_agent.verify_workspace(root, install_deps=install_deps)
        terminal.extend(verify_res["logs"])

        repair_attempts: List[Dict[str, Any]] = []
        for attempt in range(1, 3):
            if verify_res["status"] != "FAILED":
                break
            engine.publish_event(ctx, "stage", f"Build/test failed — bounded repair attempt #{attempt}...", new_state=WorkflowState.REPAIRING)
            repaired, note, rep_exec = self.exec_agent.attempt_repair(
                root=root, verify_result=verify_res, task_id=project_id, preferred_provider=preferred_provider
            )
            last_exec = rep_exec
            calls_log.append(_record_model_call(f"build_repair:{attempt}", rep_exec))
            repair_attempts.append({"attempt": attempt, "applied": repaired, "note": note})
            terminal.append(f"Repair attempt #{attempt}: {note}")
            if not repaired:
                break
            verify_res = self.exec_agent.verify_workspace(root, install_deps=False)
            terminal.extend(verify_res["logs"])

        # Independent Review
        engine.publish_event(ctx, "stage", "Running independent security & quality review...", new_state=WorkflowState.INDEPENDENT_VERIFICATION)
        review = self.review_agent.review(
            root=root,
            req_intel=req_intel,
            verify_result=verify_res,
            task_id=project_id,
            preferred_provider=preferred_provider,
            codegen_model_id=last_exec.decision.model_name if last_exec else None,
        )
        if review.get("reviewer_model_call"):
            calls_log.append(review["reviewer_model_call"])
        terminal.append(f"Independent Review: {review['status']} ({review['security_clearance']})")

        if review["status"] == "APPROVED" and verify_res["status"] == "PASS":
            final_stage = WorkflowState.COMPLETED
            build_status = "VERIFIED"
        elif verify_res["status"] == "BLOCKED" or review["status"] == "BLOCKED":
            final_stage = WorkflowState.BLOCKED
            build_status = "BLOCKED"
        else:
            final_stage = WorkflowState.FAILED
            build_status = "FAILED"

        # Refresh file map from disk in case repair updated files
        disk_files: Dict[str, str] = {}
        for fp in _iter_project_files(root):
            rel = str(fp.relative_to(root)).replace("\\", "/")
            disk_files[rel] = fp.read_text(encoding="utf-8", errors="replace")

        payload = self._build_payload(
            project_id=project_id,
            name=name,
            root=root,
            requirement=requirement,
            req_intel=req_intel,
            clarifications=clarifications,
            arch=arch,
            plan=plan,
            files_map=disk_files,
            verify_result=verify_res,
            review=review,
            terminal=terminal,
            route_exec=last_exec,
            stage=final_stage.value,
            build_status=build_status,
            repair_attempts=repair_attempts,
            model_calls=calls_log,
        )
        self._persist_project(
            project_id=project_id,
            name=name,
            root=root,
            requirement=requirement,
            stage=final_stage.value,
            build_status=build_status,
            payload=payload,
        )
        engine.finish(ctx, final_stage, f"Build Studio finished with status {build_status}")
        return payload

    def _build_payload(
        self,
        *,
        project_id: str,
        name: str,
        root: Path,
        requirement: str,
        req_intel: Dict[str, Any],
        clarifications: Dict[str, str],
        arch: Dict[str, Any],
        plan: List[Dict[str, Any]],
        files_map: Dict[str, str],
        verify_result: Dict[str, Any],
        review: Dict[str, Any],
        terminal: List[str],
        route_exec: RoutedExecutionResult,
        stage: str,
        build_status: str,
        repair_attempts: Optional[List[Dict[str, Any]]] = None,
        error: Optional[str] = None,
        model_calls: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        return {
            "project_id": project_id,
            "task_id": project_id,
            "project_name": name,
            "project_path": str(root),
            "requirement": requirement,
            "current_stage": stage,
            "build_status": build_status,
            "error": error,
            "route": {
                "provider": route_exec.decision.provider.value,
                "model": route_exec.decision.model_name,
                "reason": route_exec.decision.reason,
                "is_local": route_exec.decision.is_local,
                "redactions_applied": route_exec.redactions_applied,
            },
            "model_calls": model_calls or [],
            "execution_isolation": execution_service.isolation_info(),
            "requirements_intel": req_intel,
            "clarification_questions": req_intel.get("clarification_questions", []),
            "clarification_answers": clarifications,
            "architecture": arch,
            "task_plan": plan,
            "files": [
                {
                    "path": p,
                    "size_bytes": len(content.encode("utf-8")),
                    "sha256": sha256_text(content),
                    "preview": content[:4000],
                }
                for p, content in sorted(files_map.items())
            ],
            "build_evidence": verify_result,
            "repair_attempts": repair_attempts or [],
            "review": review,
            "terminal": terminal,
        }

    def build_project(
        self,
        requirement: str,
        project_name: str,
        *,
        skip_clarification: bool = False,
        preferred_provider: Optional[str] = None,
        install_deps: bool = False,
    ) -> Dict[str, Any]:
        """Start a Build Studio synthesis task; pauses at NEEDS_CLARIFICATION if essential questions arise."""
        project_id = str(uuid.uuid4())
        name = _slug(project_name)
        root = (settings.data_dir / "build_studio" / project_id).resolve()
        root.mkdir(parents=True, exist_ok=True)

        ctx = engine.create_workflow(
            {"project_name": name, "requirement": requirement, "install_deps": install_deps},
            workflow_id=project_id,
            dashboard_type="build_studio",
            project_ref=name,
        )
        terminal: List[str] = [f"$ causalgate-studio create --name {name}"]

        engine.publish_event(ctx, "stage", "Extracting structured requirements...", new_state=WorkflowState.INITIALIZED)
        req_intel, req_exec = self.req_agent.extract(requirement, task_id=project_id, preferred_provider=preferred_provider)
        req_call = _record_model_call("requirements_extraction", req_exec)
        if req_intel is None:
            err = req_exec.configuration_issue or req_exec.error or "No live AI provider configured."
            terminal.append(f"✗ Blocked: {err}")
            ctx.errors.append(err)
            payload = self._build_payload(
                project_id=project_id,
                name=name,
                root=root,
                requirement=requirement,
                req_intel={},
                clarifications={},
                arch={},
                plan=[],
                files_map={},
                verify_result={"status": "BLOCKED", "checks": [], "logs": []},
                review={"status": "BLOCKED", "findings": [err], "assertions": [], "security_clearance": "UNVERIFIED"},
                terminal=terminal,
                route_exec=req_exec,
                stage=WorkflowState.BLOCKED.value,
                build_status="BLOCKED",
                error=err,
                model_calls=[req_call],
            )
            self._persist_project(project_id=project_id, name=name, root=root, requirement=requirement, stage=WorkflowState.BLOCKED.value, build_status="BLOCKED", payload=payload)
            engine.finish(ctx, WorkflowState.BLOCKED, err)
            return payload

        engine.publish_event(ctx, "stage", "Requirements extracted.", new_state=WorkflowState.REQUIREMENTS_EXTRACTED)
        terminal.append(f"✓ Requirements extracted ({len(req_intel.get('functional_requirements', []))} functional reqs)")

        questions = req_intel.get("clarification_questions") or []
        if questions and not skip_clarification:
            ctx.state_data["req_intel"] = req_intel
            ctx.state_data["terminal"] = terminal
            ctx.state_data["preferred_provider"] = preferred_provider
            ctx.state_data["install_deps"] = install_deps
            ctx.state_data["model_calls"] = [req_call]
            engine.publish_event(
                ctx,
                "clarification",
                f"Awaiting {len(questions)} clarification answer(s) before architecture design.",
                {"questions": questions},
                new_state=WorkflowState.NEEDS_CLARIFICATION,
            )
            payload = self._build_payload(
                project_id=project_id,
                name=name,
                root=root,
                requirement=requirement,
                req_intel=req_intel,
                clarifications={},
                arch={},
                plan=[],
                files_map={},
                verify_result={"status": "PENDING", "checks": [], "logs": []},
                review={"status": "PENDING", "findings": [], "assertions": [], "security_clearance": "PENDING"},
                terminal=terminal,
                route_exec=req_exec,
                stage=WorkflowState.NEEDS_CLARIFICATION.value,
                build_status="NEEDS_CLARIFICATION",
                model_calls=[req_call],
            )
            self._persist_project(
                project_id=project_id,
                name=name,
                root=root,
                requirement=requirement,
                stage=WorkflowState.NEEDS_CLARIFICATION.value,
                build_status="NEEDS_CLARIFICATION",
                payload=payload,
            )
            return payload

        return self._run_pipeline_from_architecture(
            ctx=ctx,
            project_id=project_id,
            name=name,
            root=root,
            requirement=requirement,
            req_intel=req_intel,
            clarifications={},
            preferred_provider=preferred_provider,
            install_deps=install_deps,
            terminal=terminal,
            model_calls=[req_call],
        )

    def submit_clarifications(self, project_id: str, answers: Dict[str, str]) -> Dict[str, Any]:
        """Resume a NEEDS_CLARIFICATION Build Studio project with user answers."""
        existing = db.get_build_project(project_id)
        if not existing:
            raise ValueError(f"Build Studio project '{project_id}' not found.")
        ctx = engine.get_workflow(project_id) or engine.create_workflow(
            {"project_name": existing["project_name"], "requirement": existing["requirement"]},
            workflow_id=project_id,
            dashboard_type="build_studio",
            project_ref=existing["project_name"],
        )
        terminal = list(existing.get("terminal") or [])
        terminal.append(f"Clarifications submitted: {json.dumps(answers)}")
        return self._run_pipeline_from_architecture(
            ctx=ctx,
            project_id=project_id,
            name=existing["project_name"],
            root=Path(existing["project_path"]).resolve(),
            requirement=existing["requirement"],
            req_intel=existing.get("requirements_intel") or {},
            clarifications=answers,
            preferred_provider=ctx.state_data.get("preferred_provider"),
            install_deps=bool(ctx.state_data.get("install_deps", False)),
            terminal=terminal,
            model_calls=list(existing.get("model_calls") or ctx.state_data.get("model_calls") or []),
        )


build_service = AutonomousBuildStudioService()
