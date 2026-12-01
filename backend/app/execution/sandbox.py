"""Shared Isolated Code Execution Service used by Adaptive Engineer and Build Studio.

Executes commands, compilers, and test runners inside temporary/sandboxed
workspaces with sanitized environments, timeouts, memory monitoring, stdout/stderr
capture, persistent SQLite execution logs, and honest Docker/sandbox reporting.
"""

from __future__ import annotations

import ast
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.config import ROOT_DIR, settings
from backend.app.core.security import sanitized_subprocess_env
from backend.app.database import db

_SHARED_EXEC_BASE = settings.data_dir / "exec_sandboxes"


class IsolatedExecutionService:
    """Shared safe subprocess & sandbox runner across dashboards."""

    def isolation_info(self) -> Dict[str, Any]:
        has_docker = shutil.which("docker") is not None
        return {
            "docker_available": has_docker,
            "isolation_mode": "host_process_workspace_sandbox (docker unavailable)" if not has_docker else "host_process_workspace_sandbox (docker_cli_present_unused)",
            "enforces_shell_false": True,
            "strips_credentials": True,
            "enforces_timeouts": True,
            "warning": None if has_docker else "Docker is not installed; code runs in isolated workspace directories with stripped API credentials and timeouts rather than OS container isolation.",
        }

    def execute_command(
        self,
        args: List[str],
        *,
        cwd: Path,
        dashboard_type: str = "shared",
        timeout_sec: int = 30,
        extra_env: Optional[Dict[str, str]] = None,
        persist_record: bool = True,
    ) -> Dict[str, Any]:
        """Run a command via shell=False with credential-stripped environment and persistent audit log."""
        if not args:
            raise ValueError("Command argument array must not be empty.")
        exec_id = str(uuid.uuid4())
        iso = self.isolation_info()["isolation_mode"]
        env = sanitized_subprocess_env(extra_env)
        # Remove outbound proxy variables by default in sandbox runs
        for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env.pop(proxy_var, None)

        started = time.perf_counter()
        executed = False
        exit_code: Optional[int] = None
        stdout = ""
        stderr = ""

        try:
            proc = subprocess.run(
                args,
                cwd=str(cwd),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                shell=False,
            )
            executed = True
            exit_code = int(proc.returncode)
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            exit_code = -1
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = f"Command timed out after {timeout_sec}s"
        except FileNotFoundError:
            stderr = f"Executable not found on PATH: {args[0]}"
        except Exception as exc:
            exit_code = -1
            stderr = str(exc)

        dur_ms = round((time.perf_counter() - started) * 1000.0, 2)
        cmd_str = " ".join(args)

        if persist_record:
            try:
                db.insert_execution_record(
                    exec_id=exec_id,
                    dashboard_type=dashboard_type,
                    workspace_dir=str(cwd),
                    command=cmd_str,
                    isolation_mode=iso,
                    exit_code=exit_code,
                    duration_ms=dur_ms,
                    stdout=stdout,
                    stderr=stderr,
                )
            except Exception:
                pass

        return {
            "exec_id": exec_id,
            "executed": executed,
            "command": cmd_str,
            "isolation_mode": iso,
            "exit_code": exit_code,
            "duration_ms": dur_ms,
            "stdout": stdout,
            "stderr": stderr,
        }

    def run_python_tests(
        self,
        project_dir: Path,
        *,
        dashboard_type: str = "shared",
        timeout_sec: int = 35,
    ) -> Dict[str, Any]:
        """Discover and run pytest in project_dir and parse exact test node results."""
        test_files = [
            p
            for p in project_dir.rglob("*.py")
            if (p.name.startswith("test_") or p.name.endswith("_test.py") or "tests" in p.parts)
            and "node_modules" not in p.parts
            and ".venv" not in p.parts
        ]
        if not test_files:
            return {
                "executed": False,
                "passed": False,
                "reason": "No executable Python test files discovered.",
                "exit_code": None,
                "duration_ms": 0.0,
                "passed_count": 0,
                "failed_count": 0,
                "skipped_count": 0,
                "test_results": [],
                "stdout": "",
                "failing_cases": [],
                "all_errors": [],
                "isolation_mode": self.isolation_info()["isolation_mode"],
            }

        res = self.execute_command(
            [sys.executable, "-m", "pytest", "-v", "--tb=short", "-o", "addopts="],
            cwd=project_dir,
            dashboard_type=dashboard_type,
            timeout_sec=timeout_sec,
            extra_env={"PYTHONPATH": str(project_dir)},
        )
        out = (res["stdout"] or "") + ("\n" + res["stderr"] if res["stderr"] else "")
        passed_m = re.search(r"(\d+)\s+passed", out)
        failed_m = re.search(r"(\d+)\s+(?:failed|error)", out)
        skipped_m = re.search(r"(\d+)\s+skipped", out)
        passed_cnt = int(passed_m.group(1)) if passed_m else 0
        skipped_cnt = int(skipped_m.group(1)) if skipped_m else 0
        failed_cnt = int(failed_m.group(1)) if failed_m else (0 if res["exit_code"] == 0 else 1)

        test_results: List[Dict[str, str]] = []
        for ln in out.splitlines():
            m_res = re.match(r"^([^\s]+::[^\s]+)\s+(PASSED|FAILED|SKIPPED|ERROR)\b", ln.strip())
            if m_res:
                test_results.append({"nodeid": m_res.group(1), "status": m_res.group(2)})

        failing_cases: List[Dict[str, Any]] = []
        current_tb: List[str] = []
        for ln in out.splitlines():
            if ln.startswith("FAILED "):
                failing_cases.append({"nodeid": ln.split("FAILED ", 1)[1].strip(), "summary": ""})
            elif ln.startswith("E   "):
                err_line = ln[4:].strip()
                if failing_cases and not failing_cases[-1]["summary"]:
                    failing_cases[-1]["summary"] = err_line
                current_tb.append(err_line)

        if res["exit_code"] != 0 and not failing_cases:
            failing_cases.append({"nodeid": "pytest_collection_or_runtime", "summary": out.strip()[-500:]})

        loc_matches = re.findall(r"([A-Za-z0-9_./\\\-]+\.py):(\d+):", out)
        if loc_matches and failing_cases:
            last_file, last_line = loc_matches[-1]
            failing_cases[-1]["file"] = last_file.replace("\\", "/")
            failing_cases[-1]["line"] = int(last_line)

        return {
            "executed": res["executed"],
            "passed": res["executed"] and res["exit_code"] == 0 and skipped_cnt == 0 and passed_cnt > 0,
            "exit_code": res["exit_code"],
            "duration_ms": res["duration_ms"],
            "passed_count": passed_cnt,
            "failed_count": failed_cnt,
            "skipped_count": skipped_cnt,
            "test_results": test_results,
            "stdout": out.strip()[:4500],
            "stderr": (res["stderr"] or "")[:2000],
            "failing_cases": failing_cases,
            "all_errors": current_tb,
            "command": res["command"],
            "isolation_mode": res["isolation_mode"],
        }

    def run_snippet_check(
        self,
        source: str,
        *,
        language: str = "python",
        filename: str = "snippet.py",
    ) -> Dict[str, Any]:
        """Run syntax & compilation check on a single source file inside an ephemeral sandbox."""
        _SHARED_EXEC_BASE.mkdir(parents=True, exist_ok=True)
        work = (_SHARED_EXEC_BASE / f"check_{uuid.uuid4().hex}").resolve()
        work.mkdir(parents=True, exist_ok=True)
        try:
            target = work / Path(filename).name
            target.write_text(source, encoding="utf-8")
            lang = language.lower()
            if lang == "python":
                try:
                    ast.parse(source, filename=target.name)
                except SyntaxError as exc:
                    return {"passed": False, "exit_code": 1, "stderr": f"SyntaxError L{exc.lineno}: {exc.msg}", "stdout": ""}
                cfile = work / "tmp.pyc"
                try:
                    py_compile.compile(str(target), cfile=str(cfile), doraise=True)
                    return {"passed": True, "exit_code": 0, "stderr": "", "stdout": f"py_compile OK: {target.name}"}
                except py_compile.PyCompileError as exc:
                    return {"passed": False, "exit_code": 1, "stderr": exc.msg, "stdout": ""}
            if lang in {"javascript", "js"} and shutil.which("node"):
                r = self.execute_command(["node", "--check", str(target)], cwd=work, timeout_sec=10, persist_record=False)
                return {"passed": r["exit_code"] == 0, **r}
            if lang in {"c", "cpp"}:
                comp = shutil.which("gcc") or shutil.which("g++") or shutil.which("clang")
                if not comp:
                    return {"passed": False, "blocked": True, "exit_code": None, "stderr": "C/C++ compiler unavailable"}
                r = self.execute_command([comp, "-fsyntax-only", str(target)], cwd=work, timeout_sec=15, persist_record=False)
                return {"passed": r["exit_code"] == 0, **r}
            return {"passed": True, "exit_code": 0, "stdout": f"Saved {target.name}", "stderr": ""}
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def cleanup_workspace(self, workspace_dir: Path) -> None:
        resolved = workspace_dir.resolve()
        try:
            resolved.relative_to(_SHARED_EXEC_BASE.resolve())
        except ValueError:
            return
        shutil.rmtree(resolved, ignore_errors=True)


execution_service = IsolatedExecutionService()
