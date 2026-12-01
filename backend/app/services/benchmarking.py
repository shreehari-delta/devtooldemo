"""Real CPU performance benchmarking (1-thread vs 4-thread, warm-up, p50/p95, optional INT8)."""

from __future__ import annotations

import copy
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from backend.app.config import settings
from backend.app.core.monitoring import get_system_resources
from backend.app.core.security import atomic_write_json
from backend.app.models.common import count_parameters
from backend.app.models.registry import registry


def _percentile_ms(samples: List[float], pct: float) -> float:
    if not samples:
        return 0.0
    return round(float(np.percentile(np.asarray(samples, dtype=np.float64), pct)), 3)


def benchmark_model_cpu(
    sources: List[str],
    *,
    model_name: str = "causalgate",
    language: str = "c",
    threads_list: tuple[int, ...] = (1, 4),
    warmup_runs: int = 20,
    target_functions: int = 200,
    include_int8: bool = True,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Measure real parsing, graph building, tokenization, and CPU inference latency."""
    reg = registry.get_ready_model(model_name)
    assert reg.model is not None and registry.encoder is not None
    if not sources:
        raise ValueError("Cannot benchmark with empty sources list.")

    # Repeat provided sources deterministically up to target_functions
    eval_sources = [sources[i % len(sources)] for i in range(target_functions)]

    # Pre-measure parsing/graph + tokenization once (independent of torch thread count)
    parse_graph_ms: List[float] = []
    encode_ms: List[float] = []
    encoded_graphs = []
    for src in eval_sources:
        t0 = time.perf_counter_ns()
        cg = registry.graph_builder.build_from_source(src, language)
        t1 = time.perf_counter_ns()
        data = registry.encoder.encode(cg)
        t2 = time.perf_counter_ns()
        parse_graph_ms.append((t1 - t0) / 1_000_000.0)
        encode_ms.append((t2 - t1) / 1_000_000.0)
        encoded_graphs.append(data)

    prev_threads = torch.get_num_threads()
    thread_results: Dict[str, Any] = {}

    model_cpu = copy.deepcopy(reg.model).to("cpu").eval()
    try:
        for n_threads in threads_list:
            torch.set_num_threads(n_threads)
            # Warm-up
            with torch.inference_mode():
                for w in range(warmup_runs):
                    _ = model_cpu(encoded_graphs[w % len(encoded_graphs)])

            model_ms: List[float] = []
            with torch.inference_mode():
                for data in encoded_graphs:
                    ts = time.perf_counter_ns()
                    _ = model_cpu(data)
                    te = time.perf_counter_ns()
                    model_ms.append((te - ts) / 1_000_000.0)

            e2e_ms = [pg + en + md for pg, en, md in zip(parse_graph_ms, encode_ms, model_ms)]
            total_e2e_sec = sum(e2e_ms) / 1000.0
            thread_results[f"threads_{n_threads}"] = {
                "num_threads": n_threads,
                "num_functions": len(eval_sources),
                "warmup_runs": warmup_runs,
                "parse_graph_p50_ms": _percentile_ms(parse_graph_ms, 50),
                "parse_graph_p95_ms": _percentile_ms(parse_graph_ms, 95),
                "tokenize_encode_p50_ms": _percentile_ms(encode_ms, 50),
                "tokenize_encode_p95_ms": _percentile_ms(encode_ms, 95),
                "model_only_p50_ms": _percentile_ms(model_ms, 50),
                "model_only_p95_ms": _percentile_ms(model_ms, 95),
                "end_to_end_p50_ms": _percentile_ms(e2e_ms, 50),
                "end_to_end_p95_ms": _percentile_ms(e2e_ms, 95),
                "throughput_fn_per_sec": round(len(eval_sources) / max(1e-6, total_e2e_sec), 2),
            }

        int8_result: Dict[str, Any] = {"available": False}
        if include_int8:
            try:
                torch.set_num_threads(1)
                q_model = torch.ao.quantization.quantize_dynamic(
                    copy.deepcopy(model_cpu), {torch.nn.Linear}, dtype=torch.qint8
                )
                q_model.eval()
                with torch.inference_mode():
                    for w in range(min(warmup_runs, 10)):
                        _ = q_model(encoded_graphs[w % len(encoded_graphs)])
                q_ms: List[float] = []
                with torch.inference_mode():
                    for data in encoded_graphs:
                        ts = time.perf_counter_ns()
                        _ = q_model(data)
                        te = time.perf_counter_ns()
                        q_ms.append((te - ts) / 1_000_000.0)
                int8_result = {
                    "available": True,
                    "threads": 1,
                    "model_only_p50_ms": _percentile_ms(q_ms, 50),
                    "model_only_p95_ms": _percentile_ms(q_ms, 95),
                }
            except Exception as exc:
                int8_result = {"available": False, "reason": str(exc)}
    finally:
        torch.set_num_threads(prev_threads)

    report = {
        "model_name": model_name,
        "training_status": reg.training_status,
        "parameter_count": count_parameters(model_cpu)["total_parameters"],
        "checkpoint_size_bytes": reg.checkpoint_size_bytes,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "hardware": get_system_resources(),
        "benchmarks": thread_results,
        "dynamic_int8_linear": int8_result,
    }
    bdir = out_dir or (settings.results_dir / "benchmarks")
    bdir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(bdir / f"cpu_benchmark_{model_name}.json", report)
    return report
