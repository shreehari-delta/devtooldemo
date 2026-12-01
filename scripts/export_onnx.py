"""Export trained PyTorch CausalGate and baseline checkpoints to ONNX Runtime format."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from backend.app.models.onnx_runner import ONNXGraphRunner, export_model_to_onnx
from backend.app.models.registry import ModelState, SUPPORTED_MODELS, registry
from backend.app.services.presets import load_presets


def main() -> int:
    parser = argparse.ArgumentParser(description="Export trained models to ONNX and verify parity.")
    parser.add_argument("--models", nargs="+", default=["causalgate", "vulgnn_edge"])
    args = parser.parse_args()

    registry.startup()
    probe_src = load_presets()[0]["source"]
    probe_graph = registry.graph_builder.build_from_source(probe_src, "c")
    assert registry.encoder is not None
    probe_data = registry.encoder.encode(probe_graph)

    for mname in args.models:
        if mname not in SUPPORTED_MODELS:
            continue
        reg = registry.models[mname]
        if reg.state not in (ModelState.READY, ModelState.DEMO) or reg.model is None:
            print(f"Skipping {mname} (not ready)")
            continue
        onnx_path = export_model_to_onnx(reg.model, mname, register_manifest=True)
        runner = ONNXGraphRunner(onnx_path)
        ort_res = runner.predict(probe_data)
        with torch.inference_mode():
            pt_out = reg.model(probe_data)
        pt_prob = float(pt_out["probs"].item())
        diff = abs(pt_prob - ort_res["prob"])
        print(
            f"Exported {mname} -> {onnx_path.name} ({runner.size_mb:.2f} MB) | "
            f"PT={pt_prob:.6f} ORT={ort_res['prob']:.6f} diff={diff:.2e}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
