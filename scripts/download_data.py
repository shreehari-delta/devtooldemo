"""Download and cache DiverseVul (and optional Juliet) raw datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.config import settings
from backend.app.pipeline.data_pipeline import load_diversevul_hf


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and cache DiverseVul dataset.")
    parser.add_argument("--sample-size", type=int, default=settings.default_sample_size)
    parser.add_argument("--cache-path", type=str, default=str(settings.data_dir / "raw" / "diversevul_cache.jsonl"))
    args = parser.parse_args()

    print(f"Downloading/loading bstee615/diversevul (target sample={args.sample_size})...")
    rows, source = load_diversevul_hf(sample_size=args.sample_size, cache_path=Path(args.cache_path))
    print(f"Cached {len(rows)} raw records from {source} -> {args.cache_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
