"""Static Security Knowledge Base + control-flow-aware pointer analyzer (non-LLM heuristics)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Pattern, Set, Tuple

from backend.app.config import settings
from backend.app.pipeline.pointer_analyzer import PointerStateAnalyzer


@dataclass
class KBRule:
    rule_id: str
    pattern: str
    compiled_regex: Pattern[str]
    category: str
    cwe_hint: str
    severity: str
    risk_weight: float
    explanation: str
    limitations: str


@dataclass
class KBMatch:
    rule_id: str
    pattern: str
    cwe_hint: str
    severity: str
    risk_weight: float
    line: int
    evidence: str
    explanation: str
    limitations: str
    category: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "pattern": self.pattern,
            "cwe_hint": self.cwe_hint,
            "severity": self.severity,
            "risk_weight": self.risk_weight,
            "line": self.line,
            "evidence": self.evidence,
            "explanation": self.explanation,
            "limitations": self.limitations,
            "category": self.category,
        }


class SecurityKnowledgeBase:
    """Combines context-aware API checks with intraprocedural AST/CFG pointer analysis."""

    def __init__(self, kb_dir: Optional[Path] = None) -> None:
        self.kb_dir = kb_dir or settings.kb_dir
        self.rules: List[KBRule] = []
        self.cwes: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        risky_path = self.kb_dir / "risky_apis.json"
        cwe_path = self.kb_dir / "cwe_mapping.json"

        raw_risky = json.loads(risky_path.read_text(encoding="utf-8"))
        for item in raw_risky.get("rules", []):
            self.rules.append(
                KBRule(
                    rule_id=item["rule_id"],
                    pattern=item["pattern"],
                    compiled_regex=re.compile(item["regex"]),
                    category=item["category"],
                    cwe_hint=item["cwe_hint"],
                    severity=item["severity"],
                    risk_weight=float(item["risk_weight"]),
                    explanation=item["explanation"],
                    limitations=item["limitations"],
                )
            )

        if cwe_path.exists():
            raw_cwe = json.loads(cwe_path.read_text(encoding="utf-8"))
            self.cwes = raw_cwe.get("cwes", {})

    def scan_lines(self, source: str, language: str = "c") -> List[KBMatch]:
        """Run control-flow pointer analysis + API rules and return deduplicated heuristic findings.

        Note: Findings are heuristic risk signals, never formal proof of vulnerability.
        """
        matches: List[KBMatch] = []
        seen_keys: Set[Tuple[str, int, str]] = set()

        # 1. Flow-sensitive pointer lifetime, NULL-guard, UAF (CWE-416), and Double-Free (CWE-415)
        try:
            ptr_findings = PointerStateAnalyzer(source, language=language).analyze()
            for pf in ptr_findings:
                key = (pf.cwe_hint, pf.line, pf.pattern)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                matches.append(
                    KBMatch(
                        rule_id=pf.rule_id,
                        pattern=pf.pattern,
                        cwe_hint=pf.cwe_hint,
                        severity=pf.severity,
                        risk_weight=pf.risk_weight,
                        line=pf.line,
                        evidence=pf.evidence,
                        explanation=pf.explanation,
                        limitations=pf.limitations,
                        category=pf.category,
                    )
                )
        except Exception:
            # Never fail graph building if pointer analyzer hits exotic syntax
            pass

        # 2. Remaining non-pointer hazardous API rules (with bounded-copy context check)
        lines = source.splitlines()
        has_size_guard = bool(
            re.search(r"\bif\s*\([^)]*(>=|>|<=|<)[^)]*(sizeof|size|len|cap)", source)
        )
        for idx, line_text in enumerate(lines, start=1):
            stripped = line_text.strip()
            if not stripped:
                continue
            for rule in self.rules:
                m = rule.compiled_regex.search(line_text)
                if not m:
                    continue
                # Do not flag bounded memcpy/memmove when explicit capacity guard exists
                if rule.rule_id == "KB-005" and has_size_guard:
                    continue
                # Do not flag constant compile-time arithmetic such as malloc(sizeof(int) * 4)
                if rule.rule_id == "KB-007":
                    alloc_m = re.search(r"\b(?:malloc|calloc|realloc|alloca)\s*\(([^;]+)\)", line_text)
                    if alloc_m:
                        arg_expr = alloc_m.group(1)
                        # Strip sizeof(...) and integer literals; if no identifier remains, it's constant
                        stripped_expr = re.sub(r"\bsizeof\s*\([^)]+\)", "", arg_expr)
                        stripped_expr = re.sub(r"\b\d+[uUlL]*\b", "", stripped_expr)
                        if not re.search(r"[A-Za-z_][A-Za-z0-9_]*", stripped_expr):
                            continue
                        # Also skip if explicit overflow guard precedes allocation
                        if re.search(r"\b(?:SIZE_MAX|INT_MAX|UINT_MAX)\s*/", source):
                            continue
                key = (rule.cwe_hint, idx, rule.pattern)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                matches.append(
                    KBMatch(
                        rule_id=rule.rule_id,
                        pattern=rule.pattern,
                        cwe_hint=rule.cwe_hint,
                        severity=rule.severity,
                        risk_weight=rule.risk_weight,
                        line=idx,
                        evidence=stripped[:160],
                        explanation=rule.explanation,
                        limitations=rule.limitations,
                        category=rule.category,
                    )
                )

        return sorted(matches, key=lambda item: (item.line, -item.risk_weight))

    def line_risk_map(self, matches: List[KBMatch]) -> Dict[int, List[KBMatch]]:
        """Group KB matches by 1-based line number."""
        by_line: Dict[int, List[KBMatch]] = {}
        for m in matches:
            by_line.setdefault(m.line, []).append(m)
        return by_line

    def cwe_info(self, cwe_id: str) -> Dict[str, Any]:
        return self.cwes.get(cwe_id, {})

    def infer_cwe_hints(self, matches: List[KBMatch]) -> List[Dict[str, Any]]:
        """Aggregate CWE hints ordered by highest cumulative rule weight."""
        agg: Dict[str, Dict[str, Any]] = {}
        for m in matches:
            if m.cwe_hint not in agg:
                info = self.cwe_info(m.cwe_hint)
                agg[m.cwe_hint] = {
                    "cwe_id": m.cwe_hint,
                    "name": info.get("name", m.cwe_hint),
                    "description": info.get("description", ""),
                    "remediation": info.get("remediation", ""),
                    "score": 0.0,
                    "lines": [],
                    "rules": [],
                    "disclaimer": "Static heuristic CWE hint only; not a verified classification.",
                }
            agg[m.cwe_hint]["score"] = max(agg[m.cwe_hint]["score"], m.risk_weight)
            if m.line not in agg[m.cwe_hint]["lines"]:
                agg[m.cwe_hint]["lines"].append(m.line)
            if m.rule_id not in agg[m.cwe_hint]["rules"]:
                agg[m.cwe_hint]["rules"].append(m.rule_id)
        return sorted(agg.values(), key=lambda x: x["score"], reverse=True)


@lru_cache(maxsize=1)
def get_kb() -> SecurityKnowledgeBase:
    return SecurityKnowledgeBase()
