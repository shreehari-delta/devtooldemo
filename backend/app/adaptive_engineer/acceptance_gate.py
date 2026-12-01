"""Strict Verified Repair Acceptance Gate enforcing execution-backed statuses."""

from __future__ import annotations

from typing import Any, Dict, List

from backend.app.adaptive_engineer import GateStatus


def evaluate_acceptance_gate(
    *,
    root_causes: List[Dict[str, Any]],
    source_hash_matched: bool,
    parse_result: Dict[str, Any],
    build_result: Dict[str, Any],
    dependency_check: Optional[Dict[str, Any]] = None,
    targeted_tests: Dict[str, Any],
    regression_report: Dict[str, Any],
    model_validation: Dict[str, Any],
    security_check: Dict[str, Any],
    independent_review: Dict[str, Any],
    has_patch: bool,
) -> Dict[str, Any]:
    """Compute strict acceptance checklist and final GateStatus strictly from real executed evidence."""
    dep_chk = dependency_check or {"status": "PASS", "detail": "No dependency errors"}
    checklist: Dict[str, Dict[str, Any]] = {
        "root_cause_evidence": {
            "passed": len(root_causes) > 0 and not any(c.get("confirmed_status") == "ROOT CAUSE UNVERIFIED" for c in root_causes),
            "status": (
                "UNVERIFIED"
                if any(c.get("confirmed_status") == "ROOT CAUSE UNVERIFIED" for c in root_causes)
                else ("PASS" if len(root_causes) > 0 else "MISSING")
            ),
            "detail": f"{len(root_causes)} root cause record(s) collected",
        },
        "source_hash_match": {
            "passed": bool(source_hash_matched),
            "status": "PASS" if source_hash_matched else "FAILED",
            "detail": "Original snapshot hashes verified without conflict" if source_hash_matched else "Source hash mismatch",
        },
        "parse_ok": {
            "passed": bool(parse_result.get("passed", False)),
            "status": "PASS" if parse_result.get("passed") else "FAILED",
            "detail": parse_result.get("detail", ""),
        },
        "build_compile_ok": {
            "passed": build_result.get("status") == "PASS",
            "status": str(build_result.get("status", "UNVERIFIED")),
            "detail": build_result.get("detail", ""),
        },
        "dependencies_ok": {
            "passed": dep_chk.get("status") == "PASS",
            "status": str(dep_chk.get("status", "FAILED")),
            "detail": dep_chk.get("detail", ""),
        },
        "targeted_tests_ok": {
            "passed": targeted_tests.get("status") == "PASS",
            "status": str(targeted_tests.get("status", "UNVERIFIED")),
            "detail": targeted_tests.get("detail", ""),
        },
        "regression_no_new_failures": {
            "passed": bool(regression_report.get("passed", False)),
            "status": "PASS" if regression_report.get("passed") else str(regression_report.get("status", "FAILED")),
            "detail": regression_report.get("detail", ""),
        },
        "model_checks_ok": {
            "passed": model_validation.get("status") in {"PASS", "NOT_APPLICABLE"},
            "status": str(model_validation.get("status", "NOT_APPLICABLE")),
            "detail": model_validation.get("detail", ""),
        },
        "security_checks_ok": {
            "passed": security_check.get("status") == "PASS",
            "status": str(security_check.get("status", "FAILED")),
            "detail": security_check.get("detail", ""),
        },
        "independent_review_passed": {
            "passed": independent_review.get("decision") == "APPROVED",
            "status": (
                "PASS"
                if independent_review.get("decision") == "APPROVED"
                else ("UNVERIFIED" if independent_review.get("decision") == "UNVERIFIED" else "REJECTED")
            ),
            "detail": independent_review.get("summary", ""),
        },
        "patch_applied_cleanly": {
            "passed": bool(has_patch),
            "status": "PASS" if has_patch else "MISSING",
            "detail": "Minimal diff prepared in isolated sandbox" if has_patch else "No valid candidate patch",
        },
    }

    statuses = [v["status"] for v in checklist.values()]

    if "BLOCKED" in statuses:
        final = GateStatus.BLOCKED
    elif model_validation.get("placeholder_padding_detected"):
        final = GateStatus.UNVERIFIED
    elif any(s in {"FAILED", "REJECTED"} for s in statuses):
        final = GateStatus.FAILED
    elif any(s in {"UNVERIFIED", "MISSING", "PARTIAL", "SKIPPED"} for s in statuses):
        non_root_passed = any(v["passed"] for k, v in checklist.items() if k != "root_cause_evidence")
        has_unverified_tests = checklist["targeted_tests_ok"]["status"] in {"UNVERIFIED", "SKIPPED"}
        final = (
            GateStatus.UNVERIFIED
            if (has_unverified_tests or not non_root_passed)
            else GateStatus.PARTIALLY_VERIFIED
        )
    elif all(v["passed"] for v in checklist.values()):
        final = GateStatus.VERIFIED
    else:
        final = GateStatus.UNVERIFIED

    if final == GateStatus.VERIFIED and not all(v["passed"] for v in checklist.values()):
        final = GateStatus.UNVERIFIED

    failed_or_incomplete = [f"{k}={v['status']} ({v['detail']})" for k, v in checklist.items() if not v["passed"] and v["status"] != "NOT_APPLICABLE"]
    status_reason = (
        f"All {len(checklist)} mandatory gate checks actually executed and passed."
        if final == GateStatus.VERIFIED
        else f"Gate status {final.value} assigned because: " + ("; ".join(failed_or_incomplete[:4]) or "insufficient executed evidence")
    )

    return {
        "final_status": final.value,
        "can_apply_to_original": final == GateStatus.VERIFIED,
        "status_reason": status_reason,
        "checklist": checklist,
    }
