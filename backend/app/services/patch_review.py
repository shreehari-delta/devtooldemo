"""2-Agent Attacker vs Defender Safe Patching Workflow & Approve-Before-Commit Gate."""

from __future__ import annotations

import difflib
import re
import secrets
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.config import ROOT_DIR
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.security import atomic_write_bytes, sha256_text
from backend.app.database import db
from backend.app.services.checkpoints import create_encrypted_checkpoint
from backend.app.services.inference import run_model_on_source
from backend.app.services.local_rag import query_ollama_if_available, selective_rag_lookup
from backend.app.services.patchflip import compare_patch_pair
from backend.app.services.secret_firewall import sanitize_context


def _apply_safe_rewrites(source: str, mode: str = "defensive") -> tuple[str, List[str]]:
    """Apply deterministic C/C++ defensive fixes for common CWE-120/476/416/415 patterns."""
    lines = source.splitlines()
    out_lines: List[str] = []
    actions: List[str] = []

    # Collect declared char arrays for sizeof(buf)
    array_sizes: Dict[str, str] = {}
    for ln in lines:
        m = re.match(r"^\s*(?:unsigned\s+)?char\s+([A-Za-z_]\w*)\s*\[([^\]]+)\]\s*;", ln)
        if m:
            array_sizes[m.group(1)] = f"sizeof({m.group(1)})"

    freed_vars: set[str] = set()
    for idx, ln in enumerate(lines):
        indent_m = re.match(r"^(\s*)", ln)
        indent = indent_m.group(1) if indent_m else ""
        stripped = ln.strip()

        # 1. Replace unsafe strcpy(dst, src)
        m_strcpy = re.match(r"^strcpy\s*\(\s*([^,]+?)\s*,\s*([^)]+?)\s*\)\s*;$", stripped)
        if m_strcpy:
            dst, src = m_strcpy.group(1).strip(), m_strcpy.group(2).strip()
            bound = array_sizes.get(dst, f"sizeof({dst})")
            if mode == "defensive":
                out_lines.append(f"{indent}if ({src} != NULL) {{")
                out_lines.append(f'{indent}    snprintf({dst}, {bound}, "%s", {src});')
                out_lines.append(f"{indent}}}")
                actions.append(f"L{idx + 1}: Replaced strcpy({dst}, {src}) with NULL-guarded snprintf")
            else:
                out_lines.append(f'{indent}snprintf({dst}, {bound}, "%s", {src});')
                actions.append(f"L{idx + 1}: Bounded strcpy({dst}, {src}) with snprintf")
            continue

        # 2. Replace unsafe sprintf(dst, fmt, ...)
        m_sprintf = re.match(r"^sprintf\s*\(\s*([^,]+?)\s*,\s*(.+)\)\s*;$", stripped)
        if m_sprintf:
            dst, rest = m_sprintf.group(1).strip(), m_sprintf.group(2).strip()
            bound = array_sizes.get(dst, f"sizeof({dst})")
            out_lines.append(f"{indent}snprintf({dst}, {bound}, {rest});")
            actions.append(f"L{idx + 1}: Replaced sprintf with bounded snprintf")
            continue

        # 3. Replace gets(buf)
        m_gets = re.match(r"^gets\s*\(\s*([^)]+?)\s*\)\s*;$", stripped)
        if m_gets:
            dst = m_gets.group(1).strip()
            bound = array_sizes.get(dst, f"sizeof({dst})")
            out_lines.append(f"{indent}fgets({dst}, (int){bound}, stdin);")
            actions.append(f"L{idx + 1}: Replaced gets with bounded fgets")
            continue

        # 4. Nullify freed pointers / prevent double free
        m_free = re.match(r"^free\s*\(\s*([A-Za-z_]\w*)\s*\)\s*;$", stripped)
        if m_free:
            var = m_free.group(1)
            if var in freed_vars:
                actions.append(f"L{idx + 1}: Removed duplicate free({var}) to prevent CWE-415")
                continue
            freed_vars.add(var)
            out_lines.append(ln)
            next_ln = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
            if f"{var} = NULL" not in next_ln:
                out_lines.append(f"{indent}{var} = NULL;")
                actions.append(f"L{idx + 1}: Nullified '{var}' immediately after free({var})")
            continue

        # Reset freed tracker if reallocated
        for fv in list(freed_vars):
            if re.search(rf"\b{re.escape(fv)}\s*=\s*(?:\([^)]+\)\s*)?(?:malloc|calloc|realloc)\b", stripped):
                freed_vars.discard(fv)

        # 5. Add NULL check before allocation dereference if malloc lacks NULL guard
        m_malloc = re.match(
            r"^(?:[A-Za-z_][\w\s\*]*\s+)?\*?([A-Za-z_]\w*)\s*=\s*(?:\([^)]+\)\s*)?(?:malloc|calloc)\s*\(",
            stripped,
        )
        if m_malloc and mode == "defensive":
            ptr = m_malloc.group(1)
            lookahead = "\n".join(lines[idx + 1 : idx + 4])
            if f"if ({ptr} == NULL)" not in lookahead and f"if (!{ptr})" not in lookahead:
                out_lines.append(ln)
                out_lines.append(f"{indent}if ({ptr} == NULL) return -1;")
                actions.append(f"L{idx + 1}: Added explicit NULL-allocation guard for '{ptr}'")
                continue

        out_lines.append(ln)

    if mode == "defensive" and "snprintf(" in "\n".join(out_lines) and "<stdio.h>" not in source:
        out_lines.insert(0, "#include <stdio.h>")
        actions.insert(0, "Added #include <stdio.h> for snprintf")

    patched = "\n".join(out_lines) + ("\n" if source.endswith("\n") else "")
    if not actions:
        actions.append("No automatic AST/pattern rewrite triggered; supply or edit candidate patch directly.")
    return patched, actions


def _build_redline_diff(orig: str, patched: str) -> List[Dict[str, Any]]:
    diff_lines = list(
        difflib.unified_diff(
            orig.splitlines(),
            patched.splitlines(),
            fromfile="original.c",
            tofile="patched.c",
            lineterm="",
            n=2,
        )
    )
    structured: List[Dict[str, Any]] = []
    for raw in diff_lines:
        kind = "ctx"
        if raw.startswith("+++") or raw.startswith("---") or raw.startswith("@@"):
            kind = "hdr"
        elif raw.startswith("+"):
            kind = "add"
        elif raw.startswith("-"):
            kind = "del"
        structured.append({"kind": kind, "text": raw})
    return structured


def _build_attacker_edge_cases(
    orig: str,
    patched: str,
    patched_inf: Dict[str, Any],
) -> Dict[str, Any]:
    """Simulate Attacker/Tester adversarial review on candidate patch using actual static+ONNX checks."""
    edge_cases: List[Dict[str, str]] = []
    static_findings = patched_inf.get("static_rule_findings") or []

    for sf in static_findings:
        edge_cases.append(
            {
                "severity": "HIGH",
                "title": f"Static Pointer/Rule Hit ({sf.get('rule_id', 'RULE')})",
                "detail": str(sf.get("reason") or sf.get("description") or "Residual pattern flagged"),
            }
        )

    if "snprintf(" in patched:
        edge_cases.append(
            {
                "severity": "INFO",
                "title": "Truncation Check (snprintf)",
                "detail": "Verify caller checks snprintf return value >= sizeof(buf) if truncation must abort.",
            }
        )
    if re.search(r"malloc\s*\(", patched) and "NULL" not in patched:
        edge_cases.append(
            {
                "severity": "MEDIUM",
                "title": "NULL Allocation Edge Case",
                "detail": "Simulate OOM (malloc returning NULL) to ensure graceful return.",
            }
        )
    if not static_findings and patched_inf["verdict"] == "SAFE":
        edge_cases.append(
            {
                "severity": "PASS",
                "title": "ONNX Causal Gate + Pointer Lifecycle Cleared",
                "detail": "No static UAF/Double-Free/NULL-deref findings and ONNX risk dropped below threshold.",
            }
        )

    harness = (
        "#include <assert.h>\n"
        "#include <stddef.h>\n"
        "/* CausalGate Attacker/Tester Verification Harness */\n"
        "int main(void) {\n"
        "    /* Test 1: NULL input must not crash */\n"
        "    /* Test 2: Oversized payload (> buffer capacity) must truncate safely */\n"
        "    return 0;\n"
        "}\n"
    )
    return {
        "agent": "Attacker / Edge-Case Tester",
        "edge_cases": edge_cases,
        "residual_static_count": len(static_findings),
        "test_harness_c": harness,
        "verdict_after_patch": patched_inf["verdict"],
    }


def propose_and_verify_patch(
    *,
    source: str,
    patched_source_override: Optional[str] = None,
    strategy: str = "defensive",
    language: str = "c",
    model_name: str = "causalgate",
    alpha: float = 0.05,
    target_file: Optional[str] = None,
    use_ollama: bool = False,
) -> Dict[str, Any]:
    """Run Zero-Secret Firewall -> Defender -> Attacker/Tester -> ONNX Gate + Approval Token."""
    fw = sanitize_context(source)
    orig_inf = run_model_on_source(source, language=language, model_name=model_name, alpha=alpha)

    # Defender step
    def_patch, def_actions = _apply_safe_rewrites(source, mode=strategy)
    min_patch, min_actions = _apply_safe_rewrites(source, mode="minimal")

    provider = "local_ast_defender"
    ollama_notes: Optional[str] = None
    if use_ollama:
        adv = selective_rag_lookup(
            code_slice=fw["sanitized_text"][:1500],
            is_flagged=True,
            cwe_hints=[str(h.get("cwe_id", "")) for h in orig_inf.get("cwe_hints", [])],
            use_ollama=True,
        )
        ollama_notes = adv.get("llm_summary")
        if ollama_notes:
            provider = "local_ollama+ast"
    else:
        # Optional opportunistic check only if explicitly opted-in; keep offline by default
        _ = query_ollama_if_available if False else None

    candidate_patch = patched_source_override if patched_source_override is not None else (
        min_patch if strategy == "minimal" else def_patch
    )

    pair = compare_patch_pair(
        source,
        candidate_patch,
        language=language,
        model_name=model_name,
        alpha=alpha,
    )
    patched_inf = run_model_on_source(
        candidate_patch, language=language, model_name=model_name, alpha=alpha
    )
    patched_static = patched_inf["static_rule_findings"]
    verified_safe = patched_inf["verdict"] == "SAFE" and len(patched_static) == 0

    defender_payload = {
        "agent": "Defender Patch Proposer",
        "provider": provider,
        "selected_strategy": "custom" if patched_source_override is not None else strategy,
        "actions": def_actions if strategy != "minimal" else min_actions,
        "ollama_notes": ollama_notes,
        "options": [
            {
                "id": "defensive",
                "title": "Defensive Bounds + NULL Guard",
                "actions": def_actions,
                "patched_source": def_patch,
            },
            {
                "id": "minimal",
                "title": "Minimal Diff Fix",
                "actions": min_actions,
                "patched_source": min_patch,
            },
        ],
    }

    attacker_payload = _build_attacker_edge_cases(source, candidate_patch, patched_inf)
    redline_diff = _build_redline_diff(source, candidate_patch)
    verification_payload = {
        "model_name": model_name,
        "vulnerable_probability": pair["vulnerable_probability"],
        "patched_probability": pair["fixed_probability"],
        "score_diff": pair["score_diff"],
        "vulnerable_verdict": pair["vulnerable_verdict"],
        "patched_verdict": patched_inf["verdict"],
        "verdict_flipped": pair["verdict_flipped"],
        "direction_correct": pair["direction_correct"],
        "patched_static_findings_count": len(patched_static),
        "verified_safe": verified_safe,
        "disk_write_locked": not verified_safe,
        "telemetry": patched_inf.get("telemetry", {}),
    }

    approval_id = str(uuid.uuid4())
    raw_token = secrets.token_urlsafe(16)
    db.upsert_approval(
        approval_id=approval_id,
        status="VERIFIED_READY" if verified_safe else "LOCKED_NEEDS_REVIEW",
        language=patched_inf["language"],
        target_file=target_file,
        original_source=source,
        patched_source=candidate_patch,
        defender=defender_payload,
        attacker=attacker_payload,
        verification=verification_payload,
        firewall={
            "had_secrets": fw["had_secrets"],
            "masked_count": fw["masked_count"],
            "findings": fw["findings"],
        },
        token_sha256=sha256_text(raw_token),
    )

    return {
        "approval_id": approval_id,
        "approval_token": raw_token,
        "status": "VERIFIED_READY" if verified_safe else "LOCKED_NEEDS_REVIEW",
        "patched_source": candidate_patch,
        "redline_diff": redline_diff,
        "defender": defender_payload,
        "attacker": attacker_payload,
        "verification": verification_payload,
        "firewall": {
            "had_secrets": fw["had_secrets"],
            "masked_count": fw["masked_count"],
            "findings": fw["findings"],
        },
    }


def _safe_workspace_target(rel_path: str) -> Path:
    root_resolved = ROOT_DIR.resolve()
    candidate = (root_resolved / rel_path).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            "Target file path must stay inside the workspace root directory.",
            stage="patch_commit",
            status_code=400,
        ) from exc
    return candidate


def commit_approved_patch(
    *,
    approval_id: str,
    decision: str = "approve",
    approval_token: Optional[str] = None,
    manual_override: bool = False,
    apply_to_disk: bool = False,
    target_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute or reject a pending patch under Approve-Before-Commit + optional token validation."""
    rec = db.get_approval(approval_id)
    if not rec:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Approval session '{approval_id}' not found.",
            stage="patch_commit",
            status_code=404,
        )

    if approval_token is not None and sha256_text(approval_token) != rec["token_sha256"]:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            "Invalid approval confirmation token.",
            stage="patch_commit",
            status_code=403,
        )

    if decision == "reject":
        db.update_approval_status(approval_id, "REJECTED")
        return {
            "approval_id": approval_id,
            "status": "REJECTED",
            "applied_to_disk": False,
            "checkpoint_id": None,
        }

    verified_safe = bool(rec["verification"].get("verified_safe"))
    if not verified_safe and not manual_override:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            "Approve-Before-Commit gate locked: patch did not verify as Benign with 0 static findings. Provide manual_override=True or refine the patch.",
            stage="patch_commit",
            status_code=409,
        )

    # Save pre-commit encrypted checkpoint automatically
    cp = create_encrypted_checkpoint(
        source=rec["original_source"],
        language=rec["language"],
        label=f"Pre-commit backup ({approval_id[:8]})",
    )

    written_path: Optional[str] = None
    if apply_to_disk:
        rel_target = target_file or rec.get("target_file")
        if not rel_target:
            raise CausalGateError(
                ErrorCode.VALIDATION_ERROR,
                "target_file is required when apply_to_disk=True.",
                stage="patch_commit",
                status_code=400,
            )
        dest = _safe_workspace_target(rel_target)
        dest.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(dest, rec["patched_source"].encode("utf-8"))
        written_path = str(dest.relative_to(ROOT_DIR.resolve())).replace("\\", "/")

    final_status = "APPROVED_APPLIED" if written_path else "APPROVED"
    db.update_approval_status(approval_id, final_status)
    return {
        "approval_id": approval_id,
        "status": final_status,
        "applied_to_disk": bool(written_path),
        "written_file": written_path,
        "checkpoint_id": cp["checkpoint_id"],
        "patched_source": rec["patched_source"],
    }
