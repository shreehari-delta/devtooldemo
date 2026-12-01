"""6-Category Dependency Intelligence: Declared, Installed, Runtime-Imported, Transitive, Missing, Conflicts."""

from __future__ import annotations

import importlib.metadata as importlib_meta
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version
except Exception:  # pragma: no cover - fallback if packaging absent
    Requirement = None  # type: ignore
    SpecifierSet = None  # type: ignore
    Version = None  # type: ignore

_IMPORT_TO_DIST = {
    "sklearn": "scikit-learn",
    "cv2": "opencv-python",
    "PIL": "pillow",
    "yaml": "PyYAML",
    "bs4": "beautifulsoup4",
    "multipart": "python-multipart",
    "pydantic_settings": "pydantic-settings",
    "tree_sitter_c": "tree-sitter-c",
    "tree_sitter_cpp": "tree-sitter-cpp",
    "tree_sitter": "tree-sitter",
    "torch_geometric": "torch-geometric",
}


def _normalize_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _parse_requirements_txt(path: Path, rel: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(.*)$", line)
        if m:
            items.append(
                {
                    "name": m.group(1),
                    "norm_name": _normalize_pkg(m.group(1)),
                    "spec": m.group(2).strip(),
                    "source": rel,
                    "line": lineno,
                    "raw": line,
                }
            )
    return items


def _parse_pyproject_toml(path: Path, rel: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    try:
        import tomllib

        data = tomllib.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return items

    proj_deps = (data.get("project") or {}).get("dependencies") or []
    for raw in proj_deps:
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(.*)$", str(raw).strip())
        if m:
            items.append(
                {
                    "name": m.group(1),
                    "norm_name": _normalize_pkg(m.group(1)),
                    "spec": m.group(2).strip(),
                    "source": rel,
                    "line": 1,
                    "raw": str(raw).strip(),
                }
            )
    return items


def _parse_setup_py(path: Path, rel: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    txt = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"install_requires\s*=\s*\[(.*?)\]", txt, re.DOTALL)
    if m:
        for req_m in re.finditer(r"['\"]([^'\"]+)['\"]", m.group(1)):
            raw = req_m.group(1).strip()
            pm = re.match(r"^([A-Za-z0-9_.\-]+)\s*(.*)$", raw)
            if pm:
                items.append(
                    {
                        "name": pm.group(1),
                        "norm_name": _normalize_pkg(pm.group(1)),
                        "spec": pm.group(2).strip(),
                        "source": rel,
                        "line": 1,
                        "raw": raw,
                    }
                )
    return items


def _parse_env_yml(path: Path, rel: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        s = raw.strip()
        m = re.match(r"^-\s+([A-Za-z0-9_.\-]+)\s*(.*)$", s)
        if m and m.group(1).lower() != "pip":
            items.append(
                {
                    "name": m.group(1),
                    "norm_name": _normalize_pkg(m.group(1)),
                    "spec": m.group(2).strip().lstrip("="),
                    "source": rel,
                    "line": lineno,
                    "raw": s,
                }
            )
    return items


def _installed_distributions_map() -> Dict[str, Tuple[str, str, List[str]]]:
    """Map normalized dist name -> (canonical_name, version, direct_requires)."""
    out: Dict[str, Tuple[str, str, List[str]]] = {}
    for dist in importlib_meta.distributions():
        try:
            name = dist.metadata["Name"] or dist.name
            norm = _normalize_pkg(name)
            reqs = dist.requires or []
            out[norm] = (name, dist.version, list(reqs))
        except Exception:
            continue
    return out


def _clean_version_str(ver: str) -> str:
    # Normalize `2.15.0+cpu` -> keep full plus strip local tag when comparing PEP 440
    return ver.split("+", 1)[0]


def analyze_project_dependencies(
    project_dir: Path,
    files: List[Dict[str, Any]],
    imports: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute A.Declared, B.Installed, C.Runtime-Imported, D.Transitive, E.Missing, F.Conflicts."""
    declared: List[Dict[str, Any]] = []
    manifests_inspected: List[str] = []

    for f in files:
        rel = f["path"]
        p = project_dir / rel
        fname = Path(rel).name.lower()
        if fname == "requirements.txt" or (fname.startswith("requirements") and fname.endswith(".txt")):
            manifests_inspected.append(rel)
            declared.extend(_parse_requirements_txt(p, rel))
        elif fname == "pyproject.toml":
            manifests_inspected.append(rel)
            declared.extend(_parse_pyproject_toml(p, rel))
        elif fname == "setup.py":
            manifests_inspected.append(rel)
            declared.extend(_parse_setup_py(p, rel))
        elif fname in {"environment.yml", "environment.yaml"}:
            manifests_inspected.append(rel)
            declared.extend(_parse_env_yml(p, rel))
        elif fname == "package.json":
            manifests_inspected.append(rel)
            try:
                pkg = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
                for sec in ("dependencies", "devDependencies"):
                    for k, v in (pkg.get(sec) or {}).items():
                        declared.append(
                            {
                                "name": k,
                                "norm_name": _normalize_pkg(k),
                                "spec": str(v),
                                "source": rel,
                                "line": 1,
                                "raw": f"{k}: {v}",
                                "ecosystem": "npm",
                            }
                        )
            except Exception:
                pass

    dist_map = _installed_distributions_map()
    stdlib = set(sys.stdlib_module_names) if hasattr(sys, "stdlib_module_names") else set()

    # C. Runtime-imported external packages
    runtime_imported_map: Dict[str, Dict[str, Any]] = {}
    for imp in imports:
        if int(imp.get("level") or 0) > 0:
            continue
        mod = str(imp.get("module") or "")
        if not mod:
            continue
        top = mod.split(".")[0]
        if top in stdlib:
            continue
        # Ignore local project files/packages
        if (
            (project_dir / f"{top}.py").exists()
            or (project_dir / top / "__init__.py").exists()
            or (project_dir / top).is_dir()
        ):
            continue
        dist_guess = _IMPORT_TO_DIST.get(top, top)
        norm = _normalize_pkg(dist_guess)
        entry = runtime_imported_map.setdefault(
            norm,
            {
                "import_name": top,
                "package": dist_guess,
                "norm_name": norm,
                "locations": [],
            },
        )
        entry["locations"].append(f"{imp['file']}:{imp['line']}")

    runtime_imported = list(runtime_imported_map.values())

    # B. Installed versions & D. Transitive dependencies
    all_referenced_norms: Set[str] = {d["norm_name"] for d in declared if d.get("ecosystem") != "npm"} | set(
        runtime_imported_map.keys()
    )

    installed: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []
    transitive_map: Dict[str, Dict[str, Any]] = {}

    for norm in sorted(all_referenced_norms):
        if norm in dist_map:
            cname, ver, reqs = dist_map[norm]
            installed.append(
                {
                    "package": cname,
                    "norm_name": norm,
                    "version": ver,
                    "evidence_source": "importlib.metadata",
                }
            )
            for req_raw in reqs:
                if "extra ==" in req_raw:
                    continue
                t_name = re.split(r"[<>=!~;\[\s]", req_raw.strip(), maxsplit=1)[0]
                t_norm = _normalize_pkg(t_name)
                if t_norm and t_norm not in all_referenced_norms:
                    t_ver = dist_map[t_norm][1] if t_norm in dist_map else None
                    transitive_map.setdefault(
                        t_norm,
                        {
                            "package": t_name,
                            "required_by": cname,
                            "installed_version": t_ver,
                            "spec": req_raw.strip(),
                        },
                    )
        else:
            # Also verify if top-level import resolves (e.g. single-file module in site-packages)
            import_guess = next((r["import_name"] for r in runtime_imported if r["norm_name"] == norm), norm.replace("-", "_"))
            found_spec = importlib.util.find_spec(import_guess)
            if found_spec is not None:
                installed.append(
                    {
                        "package": norm,
                        "norm_name": norm,
                        "version": "unknown (module spec present)",
                        "evidence_source": "importlib.util.find_spec",
                    }
                )
            else:
                src_hint = next(
                    (f"{d['source']}:{d['line']}" for d in declared if d["norm_name"] == norm),
                    next((r["locations"][0] for r in runtime_imported if r["norm_name"] == norm), "unknown"),
                )
                missing.append(
                    {
                        "package": norm,
                        "source": src_hint,
                        "reason": f"Referenced package '{norm}' ({src_hint}) is not installed in runtime environment.",
                    }
                )

    # Check undeclared runtime imports when manifests exist
    declared_norms = {d["norm_name"] for d in declared}
    undeclared_imports = [
        r["package"]
        for r in runtime_imported
        if r["norm_name"] not in declared_norms and len(manifests_inspected) > 0
    ]

    # F. Version conflicts (both contradictory specifiers AND declared specifier vs installed version)
    conflicts: List[Dict[str, Any]] = []
    by_decl: Dict[str, List[Dict[str, Any]]] = {}
    for d in declared:
        if d.get("ecosystem") == "npm":
            continue
        by_decl.setdefault(d["norm_name"], []).append(d)
        spec_str = d["spec"]
        if not spec_str:
            continue

        # 1. Contradictory range in single spec (e.g., ==2.15.0,<2.0.0)
        if "," in spec_str and "==" in spec_str and ("<" in spec_str or ">" in spec_str):
            eq_m = re.search(r"==\s*([0-9]+(?:\.[0-9]+)*)", spec_str)
            lt_m = re.search(r"<\s*([0-9]+(?:\.[0-9]+)*)", spec_str)
            if eq_m and lt_m:
                eq_v = tuple(int(x) for x in eq_m.group(1).split("."))
                lt_v = tuple(int(x) for x in lt_m.group(1).split("."))
                if eq_v >= lt_v:
                    conflicts.append(
                        {
                            "file": d["source"],
                            "line": d["line"],
                            "package": d["name"],
                            "declared_spec": spec_str,
                            "installed_version": dist_map[d["norm_name"]][1] if d["norm_name"] in dist_map else None,
                            "reason": f"Contradictory version constraint in {d['raw']}",
                        }
                    )
                    continue

        # 2. Declared constraint vs actually installed version
        if d["norm_name"] in dist_map and SpecifierSet is not None and Version is not None:
            inst_ver = dist_map[d["norm_name"]][1]
            try:
                spec_obj = SpecifierSet(spec_str)
                if not spec_obj.contains(Version(_clean_version_str(inst_ver)), prereleases=True):
                    conflicts.append(
                        {
                            "file": d["source"],
                            "line": d["line"],
                            "package": d["name"],
                            "declared_spec": spec_str,
                            "installed_version": inst_ver,
                            "reason": f"Version incompatibility: {d['source']}:{d['line']} requires {d['name']}{spec_str}, but installed version is {inst_ver}.",
                        }
                    )
            except Exception:
                pass

    for norm, entries in by_decl.items():
        if len(entries) > 1 and len({e["spec"] for e in entries}) > 1:
            conflicts.append(
                {
                    "file": entries[0]["source"],
                    "line": entries[0]["line"],
                    "package": entries[0]["name"],
                    "declared_spec": "; ".join(e["spec"] for e in entries),
                    "installed_version": dist_map[norm][1] if norm in dist_map else None,
                    "reason": f"Multiple conflicting manifest declarations for '{entries[0]['name']}': {[e['raw'] for e in entries]}",
                }
            )

    return {
        "manifests_inspected": manifests_inspected,
        "declared": declared,
        "installed": installed,
        "runtime_imported": runtime_imported,
        "transitive": list(transitive_map.values())[:25],
        "missing": missing,
        "conflicts": conflicts,
        "undeclared_runtime_imports": sorted(undeclared_imports),
    }
