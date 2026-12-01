"""Optional Joern CLI adapter for CPG extraction (Tree-sitter remains the default local engine)."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from backend.app.config import settings


def joern_available() -> Dict[str, Any]:
    """Detect whether Joern CLI binaries are available on PATH."""
    joern_bin = shutil.which(settings.joern_bin)
    joern_parse = shutil.which("joern-parse")
    joern_export = shutil.which("joern-export")
    return {
        "available": bool(joern_bin or (joern_parse and joern_export)),
        "joern": joern_bin,
        "joern_parse": joern_parse,
        "joern_export": joern_export,
        "default_engine": "tree-sitter",
    }


def parse_with_joern_if_available(
    source: str,
    language: str = "c",
    *,
    timeout_sec: float = 12.0,
) -> Optional[Dict[str, Any]]:
    """Run controlled Joern CPG export when installed; return None cleanly if unavailable."""
    status = joern_available()
    if not status["available"] or not status["joern_parse"] or not status["joern_export"]:
        return None

    suffix = ".cpp" if language == "cpp" else ".c"
    with tempfile.TemporaryDirectory(prefix="cg_joern_") as tmpdir:
        tmp = Path(tmpdir)
        src_file = tmp / f"buffer{suffix}"
        cpg_bin = tmp / "cpg.bin"
        export_dir = tmp / "export"
        src_file.write_text(source, encoding="utf-8")

        try:
            p1 = subprocess.run(
                [status["joern_parse"], str(src_file), "--output", str(cpg_bin)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                shell=False,
                check=False,
            )
            if p1.returncode != 0 or not cpg_bin.exists():
                return None

            p2 = subprocess.run(
                [status["joern_export"], str(cpg_bin), "--repr", "all", "--format", "neo4jcsv", "--out", str(export_dir)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                shell=False,
                check=False,
            )
            if p2.returncode != 0 or not export_dir.exists():
                return None
            files = sorted(f.name for f in export_dir.iterdir())
            return {
                "engine": "joern",
                "exported_files": files,
            }
        except Exception:
            return None
