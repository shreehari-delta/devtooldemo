"""Offline-capable demo seeding script: prepares splits, trains 4 models (DEMO), evaluates, calibrates, benchmarks."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed CausalGate demo dataset, models, and results.")
    parser.add_argument("--sample-size", type=int, default=4000)
    parser.add_argument("--max-train", type=int, default=600)
    parser.add_argument("--max-val", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    py = sys.executable
    _run([py, "scripts/prepare_data.py", "--sample-size", str(args.sample_size)])
    _run(
        [
            py,
            "scripts/train.py",
            "--models",
            "bow_mlp",
            "gcn",
            "vulgnn_edge",
            "causalgate",
            "--epochs",
            str(args.epochs),
            "--max-train",
            str(args.max_train),
            "--max-val",
            str(args.max_val),
            "--demo",
        ]
    )
    _run([py, "scripts/evaluate.py", "--max-test", "200", "--robustness-samples", "12"])
    _run([py, "scripts/evaluate_ablations.py", "--epochs", "3", "--max-train", "200", "--max-val", "60"])
    _run([py, "scripts/benchmark.py", "--warmup", "20", "--functions", "200"])
    print("\nDemo seeding completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
