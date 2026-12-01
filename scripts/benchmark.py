"""CPU performance benchmarking script (1-thread vs 4-thread, warm-up 20, 200 functions, INT8)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.models.registry import ModelState, SUPPORTED_MODELS, registry
from backend.app.pipeline.splitting import load_split
from backend.app.services.benchmarking import benchmark_model_cpu
from backend.app.services.presets import load_presets


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark trained models on CPU.")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--functions", type=int, default=200)
    args = parser.parse_args()

    registry.startup()
    recs = load_split("test_seen")[:50]
    sources = [r.cleaned_code for r in recs] if recs else [p["source"] for p in load_presets()]

    for mname in SUPPORTED_MODELS:
        reg = registry.models[mname]
        if reg.state not in (ModelState.READY, ModelState.DEMO):
            print(f"Skipping {mname} (not ready)")
            continue
        print(f"Benchmarking {mname} (warmup={args.warmup}, n={args.functions})...")
        rep = benchmark_model_cpu(
            sources,
            model_name=mname,
            warmup_runs=args.warmup,
            target_functions=args.functions,
            include_int8=True,
        )
        t1 = rep["benchmarks"]["threads_1"]
        t4 = rep["benchmarks"]["threads_4"]
        print(
            f"  -> 1T e2e p50={t1['end_to_end_p50_ms']}ms p95={t1['end_to_end_p95_ms']}ms | "
            f"4T e2e p50={t4['end_to_end_p50_ms']}ms ({t4['throughput_fn_per_sec']} fn/s)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
