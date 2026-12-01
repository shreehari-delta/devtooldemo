"""CausalGate CLI security gate for staged Git C/C++ changes and individual files."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError
from backend.app.models.registry import registry
from backend.app.pipeline.cleaning import detect_cpp_language
from backend.app.pipeline.graph_builder import parse_source_tree
from backend.app.services.audit_service import execute_full_audit


C_EXTENSIONS = {".c", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".hh"}


def _get_staged_c_files() -> List[Path]:
    proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    if proc.returncode != 0:
        return []
    files: List[Path] = []
    for line in proc.stdout.splitlines():
        p = Path(line.strip())
        if p.suffix.lower() in C_EXTENSIONS and p.exists():
            files.append(p)
    return files


def _get_staged_changed_lines(file_path: Path) -> set[int]:
    proc = subprocess.run(
        ["git", "diff", "--cached", "-U0", "--", str(file_path)],
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    changed: set[int] = set()
    if proc.returncode != 0:
        return changed
    for ln in proc.stdout.splitlines():
        if ln.startswith("@@"):
            # Format: @@ -old +new_start,new_len @@
            parts = ln.split("+")
            if len(parts) > 1:
                span = parts[1].split(" ")[0]
                if "," in span:
                    s_str, c_str = span.split(",", 1)
                    start, count = int(s_str), int(c_str)
                    for i in range(start, start + max(1, count)):
                        changed.add(i)
                else:
                    changed.add(int(span))
    return changed


def _extract_functions(source: str, language: str, filter_lines: Optional[set[int]] = None) -> List[Tuple[str, str, int]]:
    tree, src_bytes, _ = parse_source_tree(source, language)
    funcs: List[Tuple[str, str, int]] = []

    def walk(node: Any) -> None:
        if node.type == "function_definition":
            s_line = node.start_point[0] + 1
            e_line = node.end_point[0] + 1
            if filter_lines and not any(s_line <= ln <= e_line for ln in filter_lines):
                return
            decl = node.child_by_field_name("declarator")
            fname = "<function>"
            cur = decl
            while cur is not None:
                if cur.type in {"identifier", "field_identifier"}:
                    fname = src_bytes[cur.start_byte : cur.end_byte].decode("utf-8", errors="replace")
                    break
                cur = cur.child_by_field_name("declarator")
            snippet = src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
            funcs.append((fname, snippet, s_line))
            return
        for ch in node.named_children:
            walk(ch)

    walk(tree.root_node)
    if not funcs and source.strip():
        funcs.append(("<translation_unit>", source, 1))
    return funcs


def run_cli_audit(args: argparse.Namespace) -> int:
    registry.startup()
    targets: List[Tuple[Path, Optional[set[int]]]] = []

    if args.staged:
        staged_files = _get_staged_c_files()
        if not staged_files:
            print("CausalGate CLI: No staged C/C++ files detected.")
            return 0
        for fp in staged_files:
            targets.append((fp, _get_staged_changed_lines(fp)))
    elif args.file:
        fp = Path(args.file)
        if not fp.exists():
            print(f"Error: File not found: {fp}", file=sys.stderr)
            return 2
        targets.append((fp, None))
    else:
        print("Specify --staged or --file <path>.", file=sys.stderr)
        return 2

    findings: List[Dict[str, Any]] = []
    exceeded = False

    for fp, changed_lines in targets:
        raw_src = fp.read_text(encoding="utf-8", errors="replace")
        lang = "cpp" if fp.suffix.lower() in {".cpp", ".cc", ".cxx", ".hpp", ".hh"} else detect_cpp_language(raw_src)
        functions = _extract_functions(raw_src, lang, filter_lines=changed_lines)

        for fname, snippet, start_line in functions:
            if len(snippet.encode("utf-8", errors="replace")) > settings.max_source_bytes:
                snippet = snippet[: settings.max_source_bytes // 2]
            try:
                res = execute_full_audit(
                    source=snippet,
                    language=lang,
                    model_name=args.model,
                    alpha=args.alpha,
                    include_explanation=True,
                )
            except CausalGateError as exc:
                print(f"[{fp}] {fname}: ERROR ({exc.error_code.value}): {exc.message}", file=sys.stderr)
                return 2

            susp_lines = [
                start_line + item["line"] - 1
                for item in res["explanation"].get("suspicious_lines", [])[:5]
            ]
            row = {
                "file": str(fp),
                "function": fname,
                "risk_score": res["probability"],
                "verdict": res["verdict"],
                "relevant_lines": susp_lines,
                "model_status": f"{res['model_name']} ({res['model_state']} / {res['training_status']})",
            }
            findings.append(row)
            if args.fail_above is not None and res["probability"] > args.fail_above:
                exceeded = True

    if args.json:
        print(json.dumps({"warning": settings.mandatory_warning, "findings": findings}, indent=2))
    else:
        print(f"CausalGate Security Gate | {settings.mandatory_warning}")
        print("-" * 78)
        for f in findings:
            lines_str = ", ".join(str(x) for x in f["relevant_lines"]) or "none"
            print(
                f"File: {f['file']} | Function: {f['function']} | "
                f"Score: {f['risk_score']:.4f} | Verdict: {f['verdict']} | "
                f"Lines: [{lines_str}] | Status: {f['model_status']}"
            )
        print("-" * 78)

    if exceeded:
        print(
            f"FAILED GATE: One or more functions exceeded --fail-above {args.fail_above:.2f}.",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="causalgate", description="CausalGate CLI Security Gate")
    sub = parser.add_subparsers(dest="command", required=True)
    p_audit = sub.add_parser("audit", help="Audit staged Git C/C++ changes or a file")
    p_audit.add_argument("--staged", action="store_true", help="Audit staged Git C/C++ changes")
    p_audit.add_argument("--file", type=str, help="Audit a specific C/C++ file")
    p_audit.add_argument("--model", type=str, default="causalgate", help="Model name")
    p_audit.add_argument("--alpha", type=float, default=0.05, help="Conformal target alpha")
    p_audit.add_argument("--fail-above", type=float, default=None, help="Exit non-zero if score exceeds threshold")
    p_audit.add_argument("--json", action="store_true", help="Output JSON")

    parsed = parser.parse_args(argv)
    if parsed.command == "audit":
        return run_cli_audit(parsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
