"""Dataset ingestion, validation, deduplication, and quality reporting for DiverseVul and Juliet."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.logging import get_logger
from backend.app.core.security import atomic_write_json
from backend.app.pipeline.cleaning import clean_source, detect_cpp_language

logger = get_logger("causalgate.data_pipeline")


@dataclass
class FunctionRecord:
    """Validated, cleaned C/C++ function record ready for splitting and graph building."""

    record_id: str
    dataset_source: str
    source_code: str
    cleaned_code: str
    code_hash: str
    label: int
    language: str
    cwe: List[str] = field(default_factory=list)
    project: str = "unknown"
    commit_id: str = "unknown"
    flaw_lines: List[int] = field(default_factory=list)
    pair_id: Optional[str] = None
    pair_role: Optional[str] = None  # 'vulnerable' | 'fixed' | None
    timestamp: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _minhash_signature(text: str, num_perm: int = 32) -> np.ndarray:
    """Compute deterministic MinHash signature over character 5-shingles."""
    norm = re.sub(r"\s+", " ", text).strip()
    if len(norm) < 5:
        shingles = {norm}
    else:
        shingles = {norm[i : i + 5] for i in range(len(norm) - 4)}
    rng = np.random.default_rng(42)
    a = rng.integers(1, (1 << 31) - 1, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, (1 << 31) - 1, size=num_perm, dtype=np.uint64)
    prime = np.uint64((1 << 31) - 1)

    sig = np.full(num_perm, prime, dtype=np.uint64)
    for sh in shingles:
        h = int.from_bytes(hashlib.blake2b(sh.encode("utf-8", errors="replace"), digest_size=8).digest(), "little")
        vals = (a * np.uint64(h) + b) % prime
        sig = np.minimum(sig, vals)
    return sig


def normalize_cwe_field(raw_cwe: Any) -> List[str]:
    if raw_cwe is None:
        return []
    if isinstance(raw_cwe, list):
        out = [str(c).strip() for c in raw_cwe if str(c).strip()]
        return out
    s = str(raw_cwe).strip()
    if not s or s.lower() in {"none", "nan", "[]"}:
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = json.loads(s.replace("'", '"'))
            if isinstance(parsed, list):
                return [str(c).strip() for c in parsed if str(c).strip()]
        except Exception:
            pass
    return [p.strip() for p in s.split(",") if p.strip()]


def validate_and_clean_records(
    raw_records: Iterable[Dict[str, Any]],
    *,
    dataset_source: str,
    max_records: Optional[int] = None,
    enable_minhash_dedup: bool = False,
    minhash_threshold: float = 0.9,
) -> Tuple[List[FunctionRecord], Dict[str, Any]]:
    """Validate schema, clean code, deduplicate, and produce a data quality report."""
    records: List[FunctionRecord] = []
    seen_hashes: Set[str] = set()
    minhash_buckets: Dict[Tuple[int, int], List[Tuple[np.ndarray, Set[str]]]] = {}

    total_seen = 0
    missing_source = 0
    invalid_label = 0
    oversized = 0
    exact_duplicates = 0
    near_duplicates = 0
    missing_project = 0
    missing_commit = 0

    label_counts: Counter[int] = Counter()
    lang_counts: Counter[str] = Counter()
    cwe_counts: Counter[str] = Counter()
    project_counts: Counter[str] = Counter()

    for idx, row in enumerate(raw_records):
        if max_records is not None and len(records) >= max_records:
            break
        total_seen += 1

        func_code = row.get("func") or row.get("code") or row.get("source")
        if not isinstance(func_code, str) or not func_code.strip():
            missing_source += 1
            continue

        if len(func_code.encode("utf-8", errors="replace")) > settings.max_source_bytes:
            oversized += 1
            continue

        raw_target = row.get("target", row.get("label"))
        try:
            label = int(raw_target)
        except (TypeError, ValueError):
            invalid_label += 1
            continue
        if label not in (0, 1):
            invalid_label += 1
            continue

        project = str(row.get("project") or "").strip()
        if not project or project.lower() in {"none", "nan", "unknown"}:
            missing_project += 1
            project = "unknown"

        commit_id = str(row.get("commit_id") or row.get("commit") or "").strip()
        if not commit_id or commit_id.lower() in {"none", "nan", "unknown"}:
            missing_commit += 1
            commit_id = f"unknown_{idx}"

        cleaned = clean_source(func_code, strip_comments=True)
        if not cleaned.cleaned_source.strip():
            missing_source += 1
            continue

        if cleaned.normalized_hash in seen_hashes:
            exact_duplicates += 1
            continue

        if enable_minhash_dedup:
            sig = _minhash_signature(cleaned.cleaned_source)
            shingles_set = {
                cleaned.cleaned_source[i : i + 5]
                for i in range(max(0, len(cleaned.cleaned_source) - 4))
            }
            is_near_dup = False
            # 8 bands of 4 hashes
            for b_idx in range(8):
                band = (b_idx, hash(tuple(sig[b_idx * 4 : (b_idx + 1) * 4].tolist())))
                for prev_sig, prev_sh in minhash_buckets.get(band, []):
                    est = float(np.mean(sig == prev_sig))
                    if est >= minhash_threshold:
                        if shingles_set and prev_sh:
                            jacc = len(shingles_set & prev_sh) / len(shingles_set | prev_sh)
                            if jacc >= minhash_threshold:
                                is_near_dup = True
                                break
                if is_near_dup:
                    break
            if is_near_dup:
                near_duplicates += 1
                continue
            for b_idx in range(8):
                band = (b_idx, hash(tuple(sig[b_idx * 4 : (b_idx + 1) * 4].tolist())))
                minhash_buckets.setdefault(band, []).append((sig, shingles_set))

        seen_hashes.add(cleaned.normalized_hash)
        lang = detect_cpp_language(func_code, row.get("language"))
        cwes = normalize_cwe_field(row.get("cwe"))

        rec_id = str(row.get("id") or f"{dataset_source}_{len(records)}_{cleaned.normalized_hash[:10]}")
        rec = FunctionRecord(
            record_id=rec_id,
            dataset_source=dataset_source,
            source_code=func_code,
            cleaned_code=cleaned.cleaned_source,
            code_hash=cleaned.normalized_hash,
            label=label,
            language=lang,
            cwe=cwes,
            project=project,
            commit_id=commit_id,
            flaw_lines=cleaned.flaw_lines,
            pair_id=row.get("pair_id"),
            pair_role=row.get("pair_role"),
            timestamp=row.get("timestamp"),
        )
        records.append(rec)

        label_counts[label] += 1
        lang_counts[lang] += 1
        project_counts[project] += 1
        if cwes:
            for c in cwes:
                cwe_counts[c] += 1
        else:
            cwe_counts["UNSPECIFIED"] += 1

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_source": dataset_source,
        "total_raw_scanned": total_seen,
        "retained_records": len(records),
        "dropped": {
            "missing_source": missing_source,
            "invalid_label": invalid_label,
            "oversized": oversized,
            "exact_duplicates": exact_duplicates,
            "near_duplicates": near_duplicates,
        },
        "metadata_gaps": {
            "missing_project": missing_project,
            "missing_commit": missing_commit,
        },
        "class_distribution": {
            "safe_0": label_counts.get(0, 0),
            "vulnerable_1": label_counts.get(1, 0),
            "positive_rate": round(label_counts.get(1, 0) / max(1, len(records)), 4),
        },
        "language_distribution": dict(lang_counts),
        "cwe_distribution_top25": dict(cwe_counts.most_common(25)),
        "distinct_projects": len([p for p in project_counts if p != "unknown"]),
        "project_distribution_top20": dict(project_counts.most_common(20)),
    }
    return records, report


def load_diversevul_hf(
    sample_size: int = 20_000,
    cache_path: Optional[Path] = None,
    *,
    streaming: bool = True,
) -> Tuple[List[Dict[str, Any]], str]:
    """Load bstee615/diversevul from Hugging Face (with local JSONL caching)."""
    cache_file = cache_path or (settings.data_dir / "raw" / "diversevul_cache.jsonl")
    if cache_file.exists() and cache_file.stat().st_size > 0:
        rows: List[Dict[str, Any]] = []
        with cache_file.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
                    if len(rows) >= sample_size:
                        break
        if rows:
            logger.info("Loaded DiverseVul from local cache", extra={"extra_fields": {"count": len(rows)}})
            return rows, "bstee615/diversevul (local cache)"

    try:
        from datasets import load_dataset

        ds = load_dataset("bstee615/diversevul", split="train", streaming=streaming)
        rows = []
        # Scan up to 3x sample_size so deduplication/cleaning still leaves enough records
        fetch_cap = max(sample_size, int(sample_size * 1.5))
        for item in ds:
            rows.append(
                {
                    "func": item.get("func", ""),
                    "target": item.get("target"),
                    "cwe": item.get("cwe"),
                    "project": item.get("project"),
                    "commit_id": item.get("commit_id"),
                    "hash": item.get("hash"),
                    "size": item.get("size"),
                }
            )
            if len(rows) >= fetch_cap:
                break

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with cache_file.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return rows, "bstee615/diversevul"
    except Exception as hf_exc:
        # Fallback: check local wagner-group/diversevul JSON/JSONL file if present
        fallback_files = [
            settings.data_dir / "raw" / "diversevul_20230702.json",
            settings.data_dir / "raw" / "diversevul.json",
            settings.data_dir / "raw" / "diversevul.jsonl",
        ]
        for fb in fallback_files:
            if fb.exists():
                rows = []
                with fb.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            rows.append(json.loads(line))
                            if len(rows) >= int(sample_size * 1.5):
                                break
                return rows, f"wagner-group/diversevul ({fb.name})"
        raise CausalGateError(
            ErrorCode.DATASET_ERROR,
            f"Failed to load bstee615/diversevul from Hugging Face and no local fallback found: {hf_exc}",
            stage="dataset_loading",
            recoverable=True,
        ) from hf_exc


def load_juliet_directory(juliet_dir: Path, max_files: int = 5000) -> List[Dict[str, Any]]:
    """Load NIST SARD Juliet C/C++ testcases from a local directory, extracting bad/good pairs."""
    if not juliet_dir.exists():
        return []
    rows: List[Dict[str, Any]] = []
    cwe_re = re.compile(r"(CWE\d+)")
    for path in sorted(juliet_dir.rglob("*")):
        if path.suffix.lower() not in {".c", ".cpp", ".cc"}:
            continue
        if len(rows) >= max_files:
            break
        text = path.read_text(encoding="utf-8", errors="replace")
        m = cwe_re.search(path.name)
        cwe = [f"CWE-{m.group(1)[3:]}"] if m else []
        # Split Juliet bad() vs good() functions when present in same file
        bad_match = re.search(r"(void\s+\w*bad\w*\s*\([^)]*\)\s*\{.*?\n\})", text, re.DOTALL)
        good_match = re.search(r"(void\s+\w*good(?:G2B|B2G|1)?\w*\s*\([^)]*\)\s*\{.*?\n\})", text, re.DOTALL)
        pair_key = path.stem
        if bad_match:
            rows.append(
                {
                    "func": bad_match.group(1),
                    "target": 1,
                    "cwe": cwe,
                    "project": "nist_sard_juliet",
                    "commit_id": pair_key,
                    "pair_id": pair_key,
                    "pair_role": "vulnerable",
                    "language": "cpp" if path.suffix.lower() in {".cpp", ".cc"} else "c",
                }
            )
        if good_match:
            rows.append(
                {
                    "func": good_match.group(1),
                    "target": 0,
                    "cwe": cwe,
                    "project": "nist_sard_juliet",
                    "commit_id": pair_key,
                    "pair_id": pair_key,
                    "pair_role": "fixed",
                    "language": "cpp" if path.suffix.lower() in {".cpp", ".cc"} else "c",
                }
            )
    return rows


def save_processed_dataset(
    records: List[FunctionRecord],
    report: Dict[str, Any],
    out_dir: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """Save cleaned records (JSONL) and data quality report (JSON) atomically."""
    pdir = out_dir or (settings.data_dir / "processed")
    pdir.mkdir(parents=True, exist_ok=True)
    records_path = pdir / "functions.jsonl"
    report_path = pdir / "data_quality_report.json"

    tmp_path = records_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict()) + "\n")
    tmp_path.replace(records_path)
    atomic_write_json(report_path, report)
    return records_path, report_path


def load_processed_dataset(out_dir: Optional[Path] = None) -> List[FunctionRecord]:
    pdir = out_dir or (settings.data_dir / "processed")
    records_path = pdir / "functions.jsonl"
    if not records_path.exists():
        return []
    records: List[FunctionRecord] = []
    with records_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(FunctionRecord(**json.loads(line)))
    return records
