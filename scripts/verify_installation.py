"""End-to-end verification script for CausalGate installation, models, and test suites."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    print("1. Checking core Python imports...")
    import fastapi, networkx, numpy, pandas, pydantic, sklearn, tokenizers, torch, torch_geometric, tree_sitter, tree_sitter_c, tree_sitter_cpp
    print(f"   PyTorch={torch.__version__}, PyG={torch_geometric.__version__}, FastAPI={fastapi.__version__}")

    print("2. Checking manifest and model registry...")
    from backend.app.core.integrity import verify_all_artifacts
    from backend.app.models.registry import registry

    registry.startup()
    integrity = verify_all_artifacts()
    print(f"   Registered artifacts={integrity['total_registered']}, all_verified={integrity['all_verified']}")
    for m in registry.summary_list():
        print(f"   Model {m['name']}: state={m['state']} status={m['training_status']} params={m['parameter_count']:,}")

    print("3. Running automated backend tests...")
    proc = subprocess.run([sys.executable, "-m", "pytest", "backend/tests", "-v"], check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
