"""Sequential Adaptive Repair Orchestrator with Sandbox Protection and Regression Gate."""

from __future__ import annotations

import ast
import copy
import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.app.adaptive_engineer.acceptance_gate import evaluate_acceptance_gate
from backend.app.adaptive_engineer.agents import (
    CodeUnderstandingAgent,
    ErrorAnalysisAgent,
    IndependentReviewAgent,
    ModelIntelligenceAgent,
    RepairAgent,
    TestingAgent,
)
from backend.app.adaptive_engineer.semantic_diff import analyze_semantic_diff
from backend.app.adaptive_engineer.workspace_sandbox import (
    apply_verified_diffs_with_conflict_check,
    compute_structured_diffs,
    create_isolated_sandbox,
    discard_sandbox,
    rollback_from_backup,
)
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.security import sha256_bytes, sha256_text
from backend.app.database import db
from backend.app.execution.sandbox import execution_service


def _synthesize_single_file_verification_tests(
    *,
    src_root: Path,
    diffs: List[Dict[str, Any]],
    root_causes: List[Dict[str, Any]],
    analysis_summary: Optional[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Ask LLM Test Engineer to generate standalone pytest tests when no test files exist, and benchmark baseline."""
    py_diffs = [d for d in diffs if str(d.get("file", "")).endswith(".py") and not (d.get("semantic_diff") or {}).get("is_noop")]
    if not py_diffs:
        return None, None, None, None

    from backend.app.build_studio.service import _parse_json_object
    from backend.app.hybrid_ai.providers import ChatMessage
    from backend.app.hybrid_ai.router import TaskComplexity, router as ai_router

    target_diff = py_diffs[0]
    mod_path = str(target_diff["file"])
    mod_stem = mod_path[:-3].replace("/", ".").strip(".")

    res = ai_router.generate(
        [
            ChatMessage(
                role="system",
                content=(
                    "You are CausalGate Test Engineer. Write an isolated pytest verification suite (`_causalgate_verify_test.py`) "
                    "for the target Python module to verify BOTH normal behavior AND defect/security fixes (e.g., SQL injection payloads, "
                    "empty inputs, boundary values, resource cleanup). Never import broken private helpers blindly; import the public functions from "
                    f"the module stem `{mod_stem}` (or file relative import). Use `tmp_path` or `sqlite3` `:memory:`/tmp DB if needed. "
                    "Return ONLY valid JSON: {\"test_code\": str}."
                ),
            ),
            ChatMessage(
                role="user",
                content=json.dumps(
                    {
                        "module_file": mod_path,
                        "module_import": mod_stem,
                        "root_causes": [
                            {"category": c.get("category"), "summary": c.get("message")}
                            for c in root_causes[:4]
                        ],
                        "analysis": analysis_summary,
                        "original_source": str(target_diff.get("original_source") or "")[:4000],
                        "modified_source": str(target_diff.get("modified_source") or "")[:4000],
                    },
                    indent=2,
                ),
            ),
        ],
        task_name="test_generation",
        complexity=TaskComplexity.COMPLEX,
        json_mode=True,
    )
    if not res.ok or res.response is None:
        return None, None, None, {
            "ok": False,
            "stage": "test_generation",
            "provider": res.decision.provider.value,
            "model_id": res.decision.model_name,
            "error": res.configuration_issue or res.error,
        }

    telemetry = {
        "ok": True,
        "stage": "test_generation",
        "provider": res.decision.provider.value,
        "model_id": res.decision.model_name,
        "latency_ms": res.response.latency_ms,
        "usage": {
            "prompt_tokens": res.response.usage.prompt_tokens,
            "completion_tokens": res.response.usage.completion_tokens,
            "total_tokens": res.response.usage.total_tokens,
            "estimated_cost_usd": res.response.usage.estimated_cost_usd,
        },
    }
    try:
        parsed = _parse_json_object(res.response.text)
        test_code = str(parsed.get("test_code") or "").strip()
        if not test_code:
            return None, None, None, {**telemetry, "ok": False, "error": "Empty generated test_code"}
        ast.parse(test_code)
    except Exception as exc:
        return None, None, None, {**telemetry, "ok": False, "error": f"Generated test AST error: {exc}"}

    test_filename = "_causalgate_verify_test.py"
    baseline_pytest_res: Optional[Dict[str, Any]] = None
    with tempfile.TemporaryDirectory(prefix="cg_base_test_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        shutil.copytree(src_root, tmp_path / "proj", dirs_exist_ok=True)
        proj_copy = tmp_path / "proj"
        (proj_copy / test_filename).write_text(test_code + "\n", encoding="utf-8")
        baseline_pytest_res = execution_service.run_python_tests(
            proj_copy, dashboard_type="adaptive_engineer", timeout_sec=30
        )
    return test_filename, test_code + "\n", baseline_pytest_res, telemetry


def analyze_target_project(project_dir: str) -> Dict[str, Any]:
    """Read-only Context Graph, Model Compatibility Profile, Baseline Tests, and Root Cause analysis."""
    target = Path(project_dir).resolve()
    understand = CodeUnderstandingAgent().run(target)
    err_analysis = ErrorAnalysisAgent().run(target)
    model_intel = ModelIntelligenceAgent().run(target, understand)
    return {
        "project_context": understand,
        "model_compatibility": model_intel,
        "root_causes": err_analysis["ordered_root_causes"],
        "baseline_pytest": err_analysis["baseline_pytest"],
        "compiler_tools": err_analysis["compiler_tools"],
    }


def run_sequential_repair(
    *,
    project_dir: str,
    max_attempts: int = 4,
    candidate_overrides: Optional[Dict[str, str]] = None,
    scope: str = "entire_file",
    scope_target: Optional[str] = None,
    objective: str = "all",
    use_llm: bool = False,
) -> Dict[str, Any]:
    """Execute the multi-agent sequential repair & validation pipeline inside an isolated sandbox."""
    session_id = str(uuid.uuid4())
    sb = create_isolated_sandbox(project_dir, session_id)
    src_root = Path(sb["source_dir"])
    sandbox_root = Path(sb["sandbox_dir"])

    # Baseline observation BEFORE any modification
    baseline_analysis = analyze_target_project(sb["source_dir"])
    orig_hashes = dict(baseline_analysis["project_context"]["file_hashes"])
    orig_fingerprint = baseline_analysis["project_context"]["project_fingerprint"]
    model_intel = baseline_analysis["model_compatibility"]
    baseline_causes = list(baseline_analysis["root_causes"])

    repair_agent = RepairAgent()
    testing_agent = TestingAgent()
    reviewer = IndependentReviewAgent()

    attempts: List[Dict[str, Any]] = []
    tried_diff_hashes: Set[str] = set()
    previous_feedback: Optional[str] = None
    last_validation: Optional[Dict[str, Any]] = None
    last_review: Optional[Dict[str, Any]] = None
    last_diffs: List[Dict[str, Any]] = []
    last_gate: Optional[Dict[str, Any]] = None
    last_analysis_before_repair: Optional[Dict[str, Any]] = None
    llm_telemetry_calls: List[Dict[str, Any]] = []
    repair_plan_accum: List[str] = []

    budget = 1 if candidate_overrides else max(1, min(int(max_attempts), 8))

    for attempt_idx in range(1, budget + 1):
        # Always re-diagnose sandbox state so sequential fixes resolve upstream blockers first
        cur_diag = ErrorAnalysisAgent().run(sandbox_root)
        patch_step = repair_agent.generate_plan_and_patch(
            sandbox_dir=sandbox_root,
            diagnosis=cur_diag,
            model_intel=model_intel,
            attempt_idx=attempt_idx,
            previous_feedback=previous_feedback,
            tried_patch_hashes=tried_diff_hashes,
            candidate_overrides=candidate_overrides,
            scope=scope,
            scope_target=scope_target,
            objective=objective,
            use_llm=use_llm,
        )
        if patch_step.get("analysis_before_repair"):
            last_analysis_before_repair = patch_step["analysis_before_repair"]
        if patch_step.get("llm_telemetry"):
            llm_telemetry_calls.append({"attempt": attempt_idx, "stage": "adaptive_repair", **patch_step["llm_telemetry"]})

        if attempt_idx > 1 and not patch_step.get("applied"):
            # Nothing new to patch on subsequent retry; preserve previous attempt's honest evaluation
            break
        repair_plan_accum.extend(patch_step.get("repair_plan", []))

        diffs = compute_structured_diffs(src_root, sandbox_root, orig_hashes)
        if objective == "formatting":
            for d in diffs:
                d["semantic_diff"] = analyze_semantic_diff(
                    d["original_source"],
                    d["modified_source"],
                    filename=d["file"],
                    allow_formatting_only=True,
                )
        # Also include any candidate_overrides added file that didn't exist in orig_hashes
        if candidate_overrides:
            for rel in candidate_overrides:
                if rel not in orig_hashes and (sandbox_root / rel).exists():
                    cand_text = (sandbox_root / rel).read_text(encoding="utf-8", errors="ignore")
                    diffs.append(
                        {
                            "file": rel,
                            "original_sha256": sha256_text(""),
                            "patched_sha256": sha256_text(cand_text),
                            "original_source": "",
                            "modified_source": cand_text,
                            "unified_diff": f"+++ b/{rel}\n" + "\n".join("+" + l for l in cand_text.splitlines()),
                            "semantic_diff": analyze_semantic_diff(
                                "",
                                cand_text,
                                filename=rel,
                                allow_formatting_only=(objective == "formatting"),
                            ),
                        }
                    )

        diff_sig = sha256_text("\n".join(d["unified_diff"] for d in diffs))
        repeated_patch = diff_sig in tried_diff_hashes and len(diffs) > 0
        tried_diff_hashes.add(diff_sig)

        effective_baseline = baseline_analysis
        ephemeral_test_path: Optional[Path] = None
        if (
            use_llm
            and not baseline_analysis["project_context"]["test_files"]
            and diffs
            and not any((d.get("semantic_diff") or {}).get("is_noop") for d in diffs)
        ):
            t_name, t_code, t_base_pytest, t_tel = _synthesize_single_file_verification_tests(
                src_root=src_root,
                diffs=diffs,
                root_causes=baseline_causes or cur_diag["ordered_root_causes"],
                analysis_summary=last_analysis_before_repair,
            )
            if t_tel:
                llm_telemetry_calls.append({"attempt": attempt_idx, **t_tel})
            if t_name and t_code:
                ephemeral_test_path = sandbox_root / t_name
                ephemeral_test_path.write_text(t_code, encoding="utf-8")
                if t_base_pytest is not None:
                    effective_baseline = copy.copy(baseline_analysis)
                    effective_baseline["baseline_pytest"] = t_base_pytest

        try:
            validation = testing_agent.run(
                sandbox_dir=sandbox_root,
                baseline=effective_baseline,
                model_intel=model_intel,
                diffs=diffs,
            )
        finally:
            if ephemeral_test_path is not None and ephemeral_test_path.exists():
                try:
                    ephemeral_test_path.unlink()
                except OSError:
                    pass

        repair_model_used = (patch_step.get("llm_telemetry") or {}).get("model_id")
        review = reviewer.review(
            diffs=diffs,
            root_causes=baseline_causes or cur_diag["ordered_root_causes"],
            validation=validation,
            allow_formatting_only=(objective == "formatting"),
            use_llm_reviewer=use_llm,
            repair_model_id=repair_model_used,
        )
        if review.get("reviewer_telemetry"):
            llm_telemetry_calls.append({"attempt": attempt_idx, "stage": "independent_review", **review["reviewer_telemetry"]})

        if repeated_patch and not candidate_overrides:
            review["decision"] = "REJECTED"
            review["concerns"].append("Repeated identical patch rejected by retry guard.")

        source_still_intact = all(
            (src_root / rel).exists() and sha256_bytes((src_root / rel).read_bytes()) == expected_h
            for rel, expected_h in orig_hashes.items()
        )
        gate = evaluate_acceptance_gate(
            root_causes=baseline_causes or cur_diag["ordered_root_causes"],
            source_hash_matched=source_still_intact,
            parse_result=validation["parse_result"],
            build_result=validation["build_result"],
            dependency_check=validation.get("dependency_check"),
            targeted_tests=validation["targeted_tests"],
            regression_report=validation["regression_report"],
            model_validation=validation["model_validation"],
            security_check=validation["security_check"],
            independent_review=review,
            has_patch=len(diffs) > 0,
        )

        attempts.append(
            {
                "attempt": attempt_idx,
                "strategy": patch_step.get("strategy"),
                "plan_step": patch_step.get("repair_plan"),
                "note": patch_step.get("note"),
                "touched_files": patch_step.get("touched_files", []),
                "llm_telemetry": patch_step.get("llm_telemetry"),
                "gate_status": gate["final_status"],
                "review_decision": review["decision"],
                "review_concerns": review["concerns"],
                "tests_summary": validation["targeted_tests"].get("detail"),
            }
        )

        last_validation = validation
        last_review = review
        last_diffs = diffs
        last_gate = gate

        if gate["final_status"] == "VERIFIED":
            break
        if gate["final_status"] == "BLOCKED":
            break
        if not patch_step.get("applied") or repeated_patch:
            # Stop retrying once repair agent cannot synthesize a distinct candidate
            break
        previous_feedback = review["summary"]

    assert last_validation is not None and last_review is not None and last_gate is not None

    semantic_diff_summary = [
        {
            "file": d["file"],
            **(d.get("semantic_diff") or {}),
        }
        for d in last_diffs
    ]

    session_payload = {
        "session_id": session_id,
        "source_dir": sb["source_dir"],
        "sandbox_dir": sb["sandbox_dir"],
        "backup_dir": sb["backup_dir"],
        "project_fingerprint": orig_fingerprint,
        "project_context": {
            "project_root": baseline_analysis["project_context"]["project_root"],
            "project_fingerprint": orig_fingerprint,
            "file_count": baseline_analysis["project_context"]["file_count"],
            "languages": baseline_analysis["project_context"]["languages"],
            "entry_points": baseline_analysis["project_context"]["entry_points"],
            "config_files": baseline_analysis["project_context"]["config_files"],
            "test_files": baseline_analysis["project_context"]["test_files"],
            "dependencies": baseline_analysis["project_context"]["dependencies"],
            "dependency_intel": baseline_analysis["project_context"].get("dependency_intel", {}),
            "frameworks_available": baseline_analysis["project_context"]["frameworks_available"],
            "context_graph": baseline_analysis["project_context"]["context_graph"],
        },
        "error_analysis": baseline_causes,
        "analysis_before_repair": last_analysis_before_repair,
        "repair_plan": repair_plan_accum,
        "code_diffs": last_diffs,
        "semantic_diff_summary": semantic_diff_summary,
        "llm_telemetry": llm_telemetry_calls,
        "execution_isolation": execution_service.isolation_info(),
        "model_compatibility": {
            "baseline": model_intel,
            "post_patch": last_validation["model_validation"],
        },
        "validation": {
            "parse": last_validation["parse_result"],
            "build": last_validation["build_result"],
            "dependencies": last_validation.get("dependency_check"),
            "targeted_tests": last_validation["targeted_tests"],
            "security": last_validation["security_check"],
            "check_records": last_validation.get("check_records", []),
            "compiler_tools": baseline_analysis["compiler_tools"],
        },
        "regression": last_validation["regression_report"],
        "independent_review": last_review,
        "acceptance_gate": last_gate,
        "remaining_risks": [
            *(
                ["External Python SAST tool (bandit) not installed; security validation reflects Python AST sink visitor + Zero-Secret firewall only."]
                if last_validation["security_check"].get("status") == "PASS"
                else []
            ),
            *(
                ["Baseline had 0 passing tests before repair; post-patch passing tests verify fix behavior but lack pre-existing passing regression corpus."]
                if not last_validation["regression_report"].get("sufficient_baseline_coverage")
                else []
            ),
        ],
        "attempts": attempts,
        "final_status": last_gate["final_status"],
        "can_apply": last_gate["can_apply_to_original"],
        "applied": False,
        "applied_files": [],
    }

    db.upsert_repair_session(
        session_id=session_id,
        project_dir=sb["source_dir"],
        sandbox_dir=sb["sandbox_dir"],
        backup_dir=sb["backup_dir"],
        project_fingerprint=orig_fingerprint,
        final_status=last_gate["final_status"],
        can_apply=last_gate["can_apply_to_original"],
        applied=False,
        payload=session_payload,
    )
    return session_payload


def approve_repair_session(session_id: str) -> Dict[str, Any]:
    """Explicit developer approval step: applies verified diff only after gate + conflict check."""
    row = db.get_repair_session(session_id)
    if not row:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Repair session '{session_id}' not found.",
            stage="approve_repair",
            status_code=404,
        )
    payload = row["payload"]
    if not payload.get("can_apply"):
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Cannot apply unverified repair: Acceptance Gate status is '{payload.get('final_status')}'.",
            stage="approve_repair",
            status_code=409,
        )

    res = apply_verified_diffs_with_conflict_check(
        source_dir=row["project_dir"],
        backup_dir=row["backup_dir"],
        diffs=payload["code_diffs"],
    )
    payload["applied"] = True
    payload["applied_files"] = res["applied_files"]
    db.upsert_repair_session(
        session_id=session_id,
        project_dir=row["project_dir"],
        sandbox_dir=row["sandbox_dir"],
        backup_dir=row["backup_dir"],
        project_fingerprint=row["project_fingerprint"],
        final_status=payload["final_status"],
        can_apply=True,
        applied=True,
        payload=payload,
    )
    return {"session_id": session_id, **res, "final_status": payload["final_status"]}


def rollback_repair_session(session_id: str) -> Dict[str, Any]:
    row = db.get_repair_session(session_id)
    if not row:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Repair session '{session_id}' not found.",
            stage="rollback_repair",
            status_code=404,
        )
    payload = row["payload"]
    files = payload.get("applied_files") or [d["file"] for d in payload.get("code_diffs", [])]
    res = rollback_from_backup(
        source_dir=row["project_dir"],
        backup_dir=row["backup_dir"],
        files=files,
    )
    payload["applied"] = False
    db.upsert_repair_session(
        session_id=session_id,
        project_dir=row["project_dir"],
        sandbox_dir=row["sandbox_dir"],
        backup_dir=row["backup_dir"],
        project_fingerprint=row["project_fingerprint"],
        final_status=payload["final_status"],
        can_apply=payload["can_apply"],
        applied=False,
        payload=payload,
    )
    return {"session_id": session_id, **res}


def reject_repair_session(session_id: str) -> Dict[str, Any]:
    row = db.get_repair_session(session_id)
    if not row:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Repair session '{session_id}' not found.",
            stage="reject_repair",
            status_code=404,
        )
    discard_sandbox(session_id)
    payload = row["payload"]
    payload["applied"] = False
    payload["can_apply"] = False
    payload["rejected_by_developer"] = True
    db.upsert_repair_session(
        session_id=session_id,
        project_dir=row["project_dir"],
        sandbox_dir=row["sandbox_dir"],
        backup_dir=row["backup_dir"],
        project_fingerprint=row["project_fingerprint"],
        final_status="REJECTED_BY_USER",
        can_apply=False,
        applied=False,
        payload=payload,
    )
    return {"session_id": session_id, "discarded": True, "original_files_untouched": True}
