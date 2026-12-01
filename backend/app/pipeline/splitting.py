"""Leakage-free project/commit grouped splitting for CausalGate."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from backend.app.config import settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.security import atomic_write_json
from backend.app.pipeline.data_pipeline import FunctionRecord


SPLIT_NAMES = ("train", "val", "calibration", "test_seen", "test_unseen")


def split_records_leakage_free(
    records: List[FunctionRecord],
    *,
    dataset_version: str = "1.0.0",
    seed: int = 42,
    unseen_project_ratio: float = 0.15,
    val_ratio: float = 0.10,
    cal_ratio: float = 0.10,
    seen_test_ratio: float = 0.10,
) -> Tuple[Dict[str, List[FunctionRecord]], Dict[str, Any]]:
    """Split records into train, val, calibration, test_seen, test_unseen without leakage.

    Rules:
    1. All records sharing the same code_hash go into a single split (guaranteed zero code leakage).
    2. When >= 5 distinct known projects exist, >= 15% of projects are held out exclusively
       for `test_unseen` and never appear in train, val, calibration, or test_seen.
    3. Remaining records are grouped by `(project, commit_id)` before assignment so all
       functions from the same commit stay in the same split.
    4. If project metadata is missing or insufficient (< 5 distinct projects), the manifest
       explicitly discloses that `test_unseen` could not be formed by project holdout.
    """
    if not records:
        raise CausalGateError(
            ErrorCode.DATASET_ERROR,
            "Cannot split an empty record list.",
            stage="splitting",
            recoverable=False,
        )

    rng = np.random.default_rng(seed)

    # Deduplicate by code_hash defensively before splitting
    unique_by_hash: Dict[str, FunctionRecord] = {}
    for rec in records:
        if rec.code_hash not in unique_by_hash:
            unique_by_hash[rec.code_hash] = rec
    deduped = list(unique_by_hash.values())

    known_projects = sorted({r.project for r in deduped if r.project and r.project != "unknown"})
    limitations: List[str] = []
    unseen_projects: Set[str] = set()

    if len(known_projects) >= 5:
        proj_arr = np.array(known_projects, dtype=object)
        rng.shuffle(proj_arr)
        n_holdout = max(1, int(np.ceil(len(known_projects) * unseen_project_ratio)))
        # Ensure we still leave enough projects for seen splits
        n_holdout = min(n_holdout, max(1, len(known_projects) - 3))
        unseen_projects = set(proj_arr[:n_holdout].tolist())
    else:
        limitations.append(
            f"Only {len(known_projects)} distinct known projects found (< 5); "
            "project-level unseen holdout could not be enforced reliably."
        )

    splits: Dict[str, List[FunctionRecord]] = {name: [] for name in SPLIT_NAMES}
    seen_pool: List[FunctionRecord] = []

    for rec in deduped:
        if rec.project in unseen_projects:
            splits["test_unseen"].append(rec)
        else:
            seen_pool.append(rec)

    # Group seen_pool by (project, commit_id) so same-commit functions never leak across splits
    groups: Dict[Tuple[str, str], List[FunctionRecord]] = defaultdict(list)
    for rec in seen_pool:
        groups[(rec.project, rec.commit_id)].append(rec)

    group_keys = list(groups.keys())
    idx_perm = rng.permutation(len(group_keys))

    total_seen = len(seen_pool)
    target_val = int(round(total_seen * val_ratio))
    target_cal = int(round(total_seen * cal_ratio))
    target_seen_test = int(round(total_seen * seen_test_ratio))

    for g_idx in idx_perm:
        grp = groups[group_keys[int(g_idx)]]
        if len(splits["val"]) < target_val:
            splits["val"].extend(grp)
        elif len(splits["calibration"]) < target_cal:
            splits["calibration"].extend(grp)
        elif len(splits["test_seen"]) < target_seen_test:
            splits["test_seen"].extend(grp)
        else:
            splits["train"].extend(grp)

    # Fallback if calibration or val ended up empty on tiny datasets
    if len(splits["calibration"]) == 0 and len(splits["train"]) > 4:
        splits["calibration"].append(splits["train"].pop())
    if len(splits["val"]) == 0 and len(splits["train"]) > 4:
        splits["val"].append(splits["train"].pop())

    leakage_audit = verify_split_leakage(splits, unseen_projects)
    if not leakage_audit["passed"]:
        raise CausalGateError(
            ErrorCode.DATASET_ERROR,
            f"Split leakage check failed: {leakage_audit['errors']}",
            stage="splitting",
            recoverable=False,
        )

    entries: List[Dict[str, Any]] = []
    for split_name, items in splits.items():
        for rec in items:
            entries.append(
                {
                    "record_id": rec.record_id,
                    "code_hash": rec.code_hash,
                    "project": rec.project,
                    "commit_id": rec.commit_id,
                    "label": rec.label,
                    "split": split_name,
                }
            )

    manifest = {
        "dataset_version": dataset_version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "total_records": len(deduped),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_positive_counts": {k: sum(r.label for r in v) for k, v in splits.items()},
        "unseen_projects": sorted(unseen_projects),
        "unseen_project_fraction": round(
            len(unseen_projects) / max(1, len(known_projects)), 4
        ),
        "limitations": limitations,
        "leakage_audit": leakage_audit,
        "records": entries,
    }
    return splits, manifest


def verify_split_leakage(
    splits: Dict[str, List[FunctionRecord]],
    unseen_projects: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Verify zero code_hash overlap and zero unseen-project leakage across splits."""
    errors: List[str] = []
    seen_hashes: Dict[str, str] = {}
    for split_name, items in splits.items():
        for rec in items:
            prev = seen_hashes.get(rec.code_hash)
            if prev is not None and prev != split_name:
                errors.append(f"Hash {rec.code_hash[:12]} leaked between {prev} and {split_name}")
            seen_hashes[rec.code_hash] = split_name

    if unseen_projects:
        for split_name in ("train", "val", "calibration", "test_seen"):
            for rec in splits.get(split_name, []):
                if rec.project in unseen_projects:
                    errors.append(
                        f"Held-out project '{rec.project}' leaked into '{split_name}'"
                    )

    # Check commit_id leakage within known projects
    commit_to_split: Dict[Tuple[str, str], str] = {}
    for split_name, items in splits.items():
        for rec in items:
            if rec.project == "unknown" or rec.commit_id.startswith("unknown_"):
                continue
            key = (rec.project, rec.commit_id)
            prev = commit_to_split.get(key)
            if prev is not None and prev != split_name:
                errors.append(f"Commit {key} split across {prev} and {split_name}")
            commit_to_split[key] = split_name

    return {"passed": len(errors) == 0, "errors": errors}


def chronological_split_records(
    records: List[FunctionRecord],
    *,
    train_frac: float = 0.75,
) -> Dict[str, List[FunctionRecord]]:
    """Optional chronological evaluation split when timestamp metadata is available."""
    dated = [r for r in records if r.timestamp]
    if len(dated) < 10:
        return {"train_early": [], "test_late": [], "available": []}
    dated_sorted = sorted(dated, key=lambda r: str(r.timestamp))
    cut = int(len(dated_sorted) * train_frac)
    return {
        "train_early": dated_sorted[:cut],
        "test_late": dated_sorted[cut:],
    }


def save_splits(
    splits: Dict[str, List[FunctionRecord]],
    manifest: Dict[str, Any],
    splits_dir: Optional[Path] = None,
) -> Path:
    sdir = splits_dir or (settings.data_dir / "splits")
    sdir.mkdir(parents=True, exist_ok=True)
    for split_name, items in splits.items():
        p = sdir / f"{split_name}.jsonl"
        tmp = p.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for rec in items:
                f.write(json.dumps(rec.to_dict()) + "\n")
        tmp.replace(p)
    manifest_path = sdir / "split_manifest.json"
    atomic_write_json(manifest_path, manifest)
    return manifest_path


def load_split(split_name: str, splits_dir: Optional[Path] = None) -> List[FunctionRecord]:
    sdir = splits_dir or (settings.data_dir / "splits")
    p = sdir / f"{split_name}.jsonl"
    if not p.exists():
        return []
    out: List[FunctionRecord] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(FunctionRecord(**json.loads(line)))
    return out
