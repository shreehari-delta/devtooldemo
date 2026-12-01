"""Unit tests for dataset cleaning, validation, deduplication, and leakage-free splitting."""

from __future__ import annotations

import pytest

from backend.app.pipeline.cleaning import clean_source, detect_cpp_language
from backend.app.pipeline.data_pipeline import validate_and_clean_records
from backend.app.pipeline.splitting import split_records_leakage_free, verify_split_leakage


def test_comment_stripping_preserves_line_alignment() -> None:
    src = (
        "void foo(char *s) {\n"
        "  /* FLAW: unbounded copy */\n"
        "  char buf[16]; // inline comment\n"
        "  strcpy(buf, s);\n"
        "}\n"
    )
    cleaned = clean_source(src, strip_comments=True)
    assert len(cleaned.original_source.splitlines()) == len(cleaned.cleaned_source.splitlines())
    assert cleaned.flaw_lines == [2]
    assert "FLAW" not in cleaned.cleaned_source
    assert "inline comment" not in cleaned.cleaned_source
    assert "strcpy(buf, s);" in cleaned.cleaned_source


def test_language_detection() -> None:
    assert detect_cpp_language("int add(int a, int b) { return a + b; }") == "c"
    assert detect_cpp_language("std::vector<int> v; class Foo {};") == "cpp"


def test_validation_dedup_and_quality_report() -> None:
    raw = [
        {"func": "void a() { char b[4]; strcpy(b, \"x\"); }", "target": 1, "cwe": ["CWE-787"], "project": "p1", "commit_id": "c1"},
        {"func": "void a() { char b[4]; /* comment */ strcpy(b, \"x\"); }", "target": 1, "cwe": ["CWE-787"], "project": "p1", "commit_id": "c1"},
        {"func": "", "target": 0, "project": "p1", "commit_id": "c2"},
        {"func": "int safe(int x) { return x + 1; }", "target": 99, "project": "p2", "commit_id": "c3"},
        {"func": "int safe(int x) { return x + 1; }", "target": 0, "project": "p2", "commit_id": "c3"},
    ]
    records, report = validate_and_clean_records(raw, dataset_source="unit_test")
    assert len(records) == 2
    assert report["dropped"]["exact_duplicates"] == 1
    assert report["dropped"]["missing_source"] == 1
    assert report["dropped"]["invalid_label"] == 1
    assert report["class_distribution"]["vulnerable_1"] == 1
    assert report["class_distribution"]["safe_0"] == 1


def test_leakage_free_project_and_commit_splits() -> None:
    raw = []
    for p in range(10):
        for c in range(3):
            for k in range(2):
                raw.append(
                    {
                        "func": f"int fn_{p}_{c}_{k}(int x) {{ return x + {p*10 + c*3 + k}; }}",
                        "target": (p + c + k) % 2,
                        "project": f"proj_{p}",
                        "commit_id": f"commit_{c}",
                        "cwe": ["CWE-190"] if ((p + c + k) % 2) else [],
                    }
                )
    records, _ = validate_and_clean_records(raw, dataset_source="unit_test")
    splits, manifest = split_records_leakage_free(records, seed=42)
    assert manifest["leakage_audit"]["passed"] is True
    unseen = set(manifest["unseen_projects"])
    assert len(unseen) >= 2  # at least 15% of 10 projects = 2
    audit = verify_split_leakage(splits, unseen)
    assert audit["passed"] is True
    for sname in ("train", "val", "calibration", "test_seen"):
        for r in splits[sname]:
            assert r.project not in unseen
