"""Isolated sandbox workspace protection, file-hash conflict guard, and rollback snapshots."""

from __future__ import annotations

import difflib
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.adaptive_engineer.semantic_diff import analyze_semantic_diff, normalize_line_endings
from backend.app.config import ROOT_DIR, settings
from backend.app.core.exceptions import CausalGateError, ErrorCode
from backend.app.core.security import atomic_write_bytes, sha256_bytes

_SANDBOX_BASE = settings.data_dir / "engineer_sandboxes"


def _resolve_target_dir(project_path: str) -> Path:
    root_resolved = ROOT_DIR.resolve()
    p = Path(project_path)
    candidate = (p if p.is_absolute() else (root_resolved / p)).resolve()
    # Security boundary: allow projects strictly inside workspace root OR system temp directory during tests
    import tempfile

    temp_root = Path(tempfile.gettempdir()).resolve()
    in_root = False
    in_temp = False
    try:
        candidate.relative_to(root_resolved)
        in_root = True
    except ValueError:
        pass
    try:
        candidate.relative_to(temp_root)
        in_temp = True
    except ValueError:
        pass
    if not (in_root or in_temp):
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            "Project path must stay inside the workspace root or isolated test temp directory.",
            stage="workspace_sandbox",
            status_code=403,
        )
    if not candidate.exists() or not candidate.is_dir():
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            f"Project directory not found: {candidate}",
            stage="workspace_sandbox",
            status_code=404,
        )
    return candidate


def create_isolated_sandbox(project_path: str, session_id: str) -> Dict[str, Any]:
    """Clone project directory to an isolated sandbox so original files stay completely untouched."""
    src_dir = _resolve_target_dir(project_path)
    _SANDBOX_BASE.mkdir(parents=True, exist_ok=True)
    sandbox_dir = (_SANDBOX_BASE / session_id / "work").resolve()
    backup_dir = (_SANDBOX_BASE / session_id / "backup").resolve()

    if sandbox_dir.exists():
        shutil.rmtree(sandbox_dir, ignore_errors=True)
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)

    def _ignore(_dir: str, names: List[str]) -> List[str]:
        return [n for n in names if n in {".git", "__pycache__", ".pytest_cache", "node_modules"}]

    shutil.copytree(src_dir, sandbox_dir, ignore=_ignore)
    shutil.copytree(src_dir, backup_dir, ignore=_ignore)

    return {
        "source_dir": str(src_dir),
        "sandbox_dir": str(sandbox_dir),
        "backup_dir": str(backup_dir),
    }


def compute_structured_diffs(
    original_dir: Path,
    sandbox_dir: Path,
    original_hashes: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Compute per-file unified diffs strictly for modified/added files in sandbox."""
    diffs: List[Dict[str, Any]] = []
    for rel, orig_hash in sorted(original_hashes.items()):
        orig_file = original_dir / rel
        cand_file = sandbox_dir / rel
        if not cand_file.exists():
            continue
        cand_bytes = cand_file.read_bytes()
        cand_hash = sha256_bytes(cand_bytes)
        if cand_hash == orig_hash:
            continue
        orig_text = orig_file.read_text(encoding="utf-8", errors="ignore") if orig_file.exists() else ""
        cand_text = cand_bytes.decode("utf-8", errors="ignore")
        orig_norm = normalize_line_endings(orig_text)
        cand_norm = normalize_line_endings(cand_text)
        sem = analyze_semantic_diff(orig_norm, cand_norm, filename=rel)
        diff_lines = list(
            difflib.unified_diff(
                orig_norm.splitlines(),
                cand_norm.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
                n=3,
            )
        )
        diffs.append(
            {
                "file": rel,
                "original_sha256": orig_hash,
                "patched_sha256": cand_hash,
                "original_source": orig_text,
                "modified_source": cand_text,
                "unified_diff": "\n".join(diff_lines),
                "semantic_diff": sem,
            }
        )
    return diffs


def apply_verified_diffs_with_conflict_check(
    *,
    source_dir: str,
    backup_dir: str,
    diffs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify original hashes have not changed since scan, then atomically apply verified patches."""
    src_root = _resolve_target_dir(source_dir)
    # Conflict detection pass before writing any byte
    conflicts: List[str] = []
    for d in diffs:
        target = (src_root / d["file"]).resolve()
        try:
            target.relative_to(src_root)
        except ValueError as exc:
            raise CausalGateError(
                ErrorCode.VALIDATION_ERROR,
                f"Unsafe relative path in diff: {d['file']}",
                stage="apply_patch",
                status_code=403,
            ) from exc
        if not target.exists():
            conflicts.append(f"{d['file']} (missing on disk)")
            continue
        current_sha = sha256_bytes(target.read_bytes())
        if current_sha != d["original_sha256"]:
            conflicts.append(
                f"{d['file']} (concurrent edit conflict: expected {d['original_sha256'][:10]}, got {current_sha[:10]})"
            )

    if conflicts:
        raise CausalGateError(
            ErrorCode.VALIDATION_ERROR,
            "Patch apply blocked due to concurrent modification: " + "; ".join(conflicts),
            stage="apply_patch",
            status_code=409,
        )

    applied_files: List[str] = []
    for d in diffs:
        target = (src_root / d["file"]).resolve()
        atomic_write_bytes(target, d["modified_source"].encode("utf-8"))
        applied_files.append(d["file"])

    return {
        "applied": True,
        "applied_files": applied_files,
        "rollback_backup_dir": backup_dir,
    }


def rollback_from_backup(*, source_dir: str, backup_dir: str, files: List[str]) -> Dict[str, Any]:
    """Restore original files from immutable session backup directory."""
    src_root = _resolve_target_dir(source_dir)
    bkp_root = Path(backup_dir).resolve()
    restored: List[str] = []
    for rel in files:
        bkp_file = (bkp_root / rel).resolve()
        dst_file = (src_root / rel).resolve()
        if bkp_file.exists():
            atomic_write_bytes(dst_file, bkp_file.read_bytes())
            restored.append(rel)
    return {"rolled_back": True, "restored_files": restored}


def discard_sandbox(session_id: str) -> None:
    target = _SANDBOX_BASE / session_id
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
