"""Regression tests for control-flow-aware NULL, Use-After-Free, and Double-Free pointer analysis."""

from __future__ import annotations

import pytest

from backend.app.models.registry import ModelState, registry
from backend.app.pipeline.kb import SecurityKnowledgeBase
from backend.app.services.audit_service import execute_full_audit


def _scan(code: str, lang: str = "c"):
    kb = SecurityKnowledgeBase()
    return kb.scan_lines(code, language=lang)


def test_safe_malloc_and_free_has_zero_findings() -> None:
    code = """
#include <stdlib.h>
int safe_alloc_use_free(void) {
    char *ptr = (char *)malloc(32);
    if (ptr == NULL) {
        return -1;
    }
    ptr[0] = 'A';
    *ptr = 'B';
    free(ptr);
    ptr = NULL;
    return 0;
}
"""
    findings = _scan(code)
    assert findings == []


def test_guarded_null_pointer_variants_are_not_flagged() -> None:
    code_bang = """
#include <stdlib.h>
void guarded_bang(void) {
    int *p = (int *)malloc(sizeof(int) * 4);
    if (!p) return;
    p[0] = 42;
    free(p);
}
"""
    assert _scan(code_bang) == []

    code_if_nonnull = """
#include <stdlib.h>
void guarded_then(void) {
    int *p = (int *)malloc(sizeof(int));
    if (p != NULL) {
        *p = 7;
        free(p);
    }
}
"""
    assert _scan(code_if_nonnull) == []


def test_unguarded_null_pointer_is_flagged_cwe476() -> None:
    code_alloc = """
#include <stdlib.h>
char *create_tag(char prefix) {
    char *buf = (char *)malloc(16);
    buf[0] = prefix;
    return buf;
}
"""
    findings = _scan(code_alloc)
    cwes = {f.cwe_hint for f in findings}
    assert "CWE-476" in cwes
    assert any(f.line == 5 for f in findings)

    code_explicit_null = """
#include <stddef.h>
void deref_null(void) {
    char *p = NULL;
    *p = 'x';
}
"""
    findings2 = _scan(code_explicit_null)
    assert any(f.cwe_hint == "CWE-476" and f.line == 5 for f in findings2)


def test_use_after_free_including_alias_is_flagged_cwe416() -> None:
    code_uaf = """
#include <stdlib.h>
int uaf_direct(void) {
    char *buf = (char *)malloc(16);
    if (!buf) return -1;
    free(buf);
    buf[0] = 'x';
    return 0;
}
"""
    findings = _scan(code_uaf)
    assert [f.cwe_hint for f in findings] == ["CWE-416"]
    assert findings[0].line == 7

    code_alias = """
#include <stdlib.h>
int uaf_alias(void) {
    char *p = (char *)malloc(16);
    if (!p) return -1;
    char *alias = p;
    free(p);
    *alias = 'z';
    return 0;
}
"""
    alias_findings = _scan(code_alias)
    assert any(f.cwe_hint == "CWE-416" and f.line == 8 for f in alias_findings)


def test_double_free_is_flagged_cwe415_and_reallocation_is_safe() -> None:
    code_df = """
#include <stdlib.h>
void df_direct(void) {
    char *p = (char *)malloc(16);
    if (!p) return;
    free(p);
    free(p);
}
"""
    findings = _scan(code_df)
    assert [f.cwe_hint for f in findings] == ["CWE-415"]
    assert findings[0].line == 7

    code_realloc = """
#include <stdlib.h>
void realloc_safe(void) {
    char *p = (char *)malloc(16);
    if (!p) return;
    free(p);
    p = (char *)malloc(32);
    if (!p) return;
    p[0] = 'k';
    free(p);
}
"""
    assert _scan(code_realloc) == []


def test_pointer_set_to_null_after_free_is_safe() -> None:
    code = """
#include <stdlib.h>
void safe_null_after_free(void) {
    char *p = (char *)malloc(64);
    if (p == NULL) return;
    p[0] = 'a';
    free(p);
    p = NULL;
    free(p);
}
"""
    assert _scan(code) == []


def test_valid_pointer_dereference_before_free_is_safe() -> None:
    code = """
#include <stdlib.h>
int use_before_free_valid(void) {
    int *arr = (int *)malloc(sizeof(int) * 2);
    if (arr == NULL) return -1;
    arr[0] = 10;
    arr[1] = 20;
    int sum = arr[0] + arr[1];
    free(arr);
    arr = NULL;
    return sum;
}
"""
    assert _scan(code) == []


def test_actual_pipeline_separates_model_and_static_findings() -> None:
    registry.startup()
    if registry.models["causalgate"].state not in (ModelState.READY, ModelState.DEMO):
        pytest.skip("No local trained causalgate checkpoint available")

    safe_code = """
#include <stdlib.h>
int safe_fn(void) {
    char *ptr = (char *)malloc(32);
    if (ptr == NULL) return -1;
    ptr[0] = 'A';
    free(ptr);
    ptr = NULL;
    return 0;
}
"""
    res = execute_full_audit(source=safe_code, language="c", model_name="causalgate")
    assert 0.0 <= res["probability"] <= 1.0
    assert res["static_rule_findings"] == []
    assert res["cwe_hints"] == []
    assert "verdict" in res["model_finding"]
