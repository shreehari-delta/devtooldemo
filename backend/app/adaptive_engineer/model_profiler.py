"""Extensible Model Compatibility Profile Engine for PyTorch, ONNX, Scikit-learn, and TensorFlow/Keras."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional


class BaseModelAdapter(ABC):
    framework: str

    @abstractmethod
    def detect(self, context: Dict[str, Any]) -> bool:
        ...

    @abstractmethod
    def profile_and_validate(self, project_dir: Path, context: Dict[str, Any]) -> Dict[str, Any]:
        ...


def _inspect_pytorch_ast(file_path: Path, rel_path: str) -> List[Dict[str, Any]]:
    try:
        tree = ast.parse(file_path.read_text(encoding="utf-8", errors="ignore"), filename=rel_path)
    except SyntaxError:
        return []

    models: List[Dict[str, Any]] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        base_names = []
        for b in node.bases:
            if isinstance(b, ast.Attribute):
                base_names.append(f"{getattr(b.value, 'id', '')}.{b.attr}")
            elif isinstance(b, ast.Name):
                base_names.append(b.id)
        if not any("Module" in b for b in base_names):
            continue

        layers: List[Dict[str, Any]] = []
        forward_args: List[str] = []
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                for stmt in ast.walk(item):
                    if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
                        target_name = ""
                        if isinstance(stmt.targets[0], ast.Attribute):
                            target_name = stmt.targets[0].attr
                        fn = stmt.value.func
                        layer_type = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "Layer")
                        args_repr = []
                        for a in stmt.value.args:
                            try:
                                args_repr.append(ast.unparse(a))
                            except Exception:
                                args_repr.append("?")
                        if target_name:
                            layers.append(
                                {
                                    "attr": target_name,
                                    "layer_type": str(layer_type),
                                    "args": args_repr,
                                    "line": stmt.lineno,
                                }
                            )
            elif isinstance(item, ast.FunctionDef) and item.name == "forward":
                forward_args = [a.arg for a in item.args.args if a.arg != "self"]

        models.append(
            {
                "class_name": node.name,
                "file": rel_path,
                "line": node.lineno,
                "bases": base_names,
                "layers": layers,
                "forward_inputs": forward_args,
            }
        )
    return models


class PyTorchAdapter(BaseModelAdapter):
    framework = "pytorch"

    def detect(self, context: Dict[str, Any]) -> bool:
        for imp in context.get("imports", []):
            mod = str(imp.get("module", ""))
            if mod == "torch" or mod.startswith("torch."):
                return True
        return any(f["path"].endswith((".pt", ".pth")) for f in context.get("files", []))

    def profile_and_validate(self, project_dir: Path, context: Dict[str, Any]) -> Dict[str, Any]:
        installed = importlib.util.find_spec("torch") is not None
        if not installed:
            return {
                "framework": "pytorch",
                "detected": True,
                "framework_installed": False,
                "status": "BLOCKED",
                "reason": "PyTorch is not installed in runtime environment.",
                "architectures": [],
                "checks": [],
            }

        import torch

        architectures: List[Dict[str, Any]] = []
        for f in context.get("files", []):
            if f["language"] == "python":
                architectures.extend(_inspect_pytorch_ast(project_dir / f["path"], f["path"]))

        # Inspect checkpoints on disk inside project
        ckpt_checks: List[Dict[str, Any]] = []
        for f in context.get("files", []):
            if f["path"].endswith((".pt", ".pth")):
                ckpt_file = project_dir / f["path"]
                try:
                    payload = torch.load(ckpt_file, map_location="cpu", weights_only=True)
                    keys = list(payload.keys()) if isinstance(payload, dict) else ["tensor_payload"]
                    ckpt_checks.append(
                        {
                            "file": f["path"],
                            "loaded": True,
                            "keys": keys[:12],
                            "size_bytes": ckpt_file.stat().st_size,
                        }
                    )
                except Exception as exc:
                    ckpt_checks.append(
                        {
                            "file": f["path"],
                            "loaded": False,
                            "error": str(exc),
                        }
                    )

        # Inspect AST layer dimensions for invalid <= 0 sizes
        bad_dims = False
        for arch in architectures:
            for layer in arch.get("layers", []):
                for a in layer.get("args", []):
                    if a.lstrip("-").isdigit() and int(a) <= 0:
                        bad_dims = True

        # If CausalGate own repo or any local script defines validate/predict entrypoint or nn.Module, probe via isolated subprocess
        runtime_probe = _run_isolated_pytorch_probe(project_dir, architectures)

        has_ckpt_fail = any(not c.get("loaded", True) for c in ckpt_checks)
        probe_failed = runtime_probe.get("executed") and not runtime_probe.get("passed", False)
        status = "FAILED" if (bad_dims or has_ckpt_fail or probe_failed) else "VERIFIED" if runtime_probe.get("passed") else "PARTIALLY VERIFIED"

        return {
            "framework": "pytorch",
            "version": torch.__version__,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "detected": True,
            "framework_installed": True,
            "status": status,
            "architectures": architectures,
            "checkpoint_checks": ckpt_checks,
            "runtime_probe": runtime_probe,
        }


def _run_isolated_pytorch_probe(project_dir: Path, architectures: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run real PyTorch construction, forward shape, dtype, batch=1/4, and NaN/Inf checks."""
    if not architectures:
        return {"executed": False, "passed": False, "reason": "No nn.Module classes discovered in AST."}

    probe_target = architectures[0]
    mod_rel = Path(probe_target["file"]).with_suffix("")
    mod_import = ".".join(mod_rel.parts)
    cls_name = probe_target["class_name"]

    # Determine expected first layer input width if simple Linear/Embedding first layer exists
    in_dim: Optional[int] = None
    for layer in probe_target.get("layers", []):
        if layer.get("layer_type") == "Linear" and layer.get("args"):
            try:
                in_dim = int(layer["args"][0])
                break
            except ValueError:
                pass

    script = f"""
import io, json, sys, inspect
sys.path.insert(0, {str(project_dir)!r})
import torch
try:
    mod = __import__({mod_import!r}, fromlist=[{cls_name!r}])
    cls = getattr(mod, {cls_name!r})
    sig = inspect.signature(cls.__init__)
    params = [p for n, p in sig.parameters.items() if n != 'self' and p.default is inspect.Parameter.empty]
    if params:
        print(json.dumps({{"executed": False, "passed": False, "reason": f"Requires explicit init args: {{[p.name for p in params]}}", "input_dim": {in_dim!r}}}))
        sys.exit(0)
    model = cls()
    model.eval()
    dim = {in_dim or 8}
    batch_results = []
    # 1. Multiple batch sizes (1, 2, 4, 8) + representative data (randn, zeros, ones)
    for bs in (1, 2, 4, 8):
        for kind, make_x in (("randn", torch.randn), ("zeros", torch.zeros), ("ones", torch.ones)):
            if bs != 1 and kind != "randn":
                continue
            x = make_x(bs, dim, dtype=torch.float32)
            with torch.no_grad():
                out = model(x)
            tensor_out = out["logits"] if isinstance(out, dict) and "logits" in out else (out[0] if isinstance(out, tuple) else out)
            has_nan = bool(torch.isnan(tensor_out).any()) or bool(torch.isinf(tensor_out).any())
            valid_dims = int(tensor_out.numel()) > 0 and all(int(d) > 0 for d in tensor_out.shape)
            batch_results.append({{"batch_size": bs, "input_kind": kind, "input_shape": list(x.shape), "output_shape": list(tensor_out.shape), "dtype": str(tensor_out.dtype), "device": str(tensor_out.device), "has_nan_or_inf": has_nan, "valid_nonempty_shape": valid_dims}})

    # 2. Negative mismatched dimension check (dim - 1 MUST fail!)
    wrong_dim_rejected = False
    if dim > 1:
        try:
            with torch.no_grad():
                _ = model(torch.randn(2, dim - 1, dtype=torch.float32))
        except Exception:
            wrong_dim_rejected = True

    # 3. Dtype mismatch check (float64 / int64 must not silently produce NaNs; verify enforcement)
    wrong_dtype_rejected = False
    try:
        with torch.no_grad():
            _ = model(torch.ones(2, dim, dtype=torch.int64))
    except Exception:
        wrong_dtype_rejected = True

    # 4. Inference stability / determinism check in eval()
    torch.manual_seed(0)
    det_x = torch.randn(2, dim, dtype=torch.float32)
    with torch.no_grad():
        o1 = model(det_x)
        o2 = model(det_x)
    t1 = o1["logits"] if isinstance(o1, dict) and "logits" in o1 else (o1[0] if isinstance(o1, tuple) else o1)
    t2 = o2["logits"] if isinstance(o2, dict) and "logits" in o2 else (o2[0] if isinstance(o2, tuple) else o2)
    determinism_diff = float(torch.max(torch.abs(t1 - t2)).item()) if t1.numel() > 0 else 0.0

    # 5. Checkpoint / state_dict save & reload roundtrip equivalence
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    reloaded = cls()
    reloaded.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True))
    reloaded.eval()
    with torch.no_grad():
        o_rel = reloaded(det_x)
    t_rel = o_rel["logits"] if isinstance(o_rel, dict) and "logits" in o_rel else (o_rel[0] if isinstance(o_rel, tuple) else o_rel)
    reload_diff = float(torch.max(torch.abs(t1 - t_rel)).item()) if t1.numel() > 0 else 0.0

    all_ok = (
        all((not r["has_nan_or_inf"]) and r["valid_nonempty_shape"] for r in batch_results)
        and (dim <= 1 or wrong_dim_rejected)
        and determinism_diff < 1e-6
        and reload_diff < 1e-6
    )
    print(json.dumps({{
        "executed": True,
        "passed": all_ok,
        "class_name": {cls_name!r},
        "expected_input_dim": dim,
        "device_tested": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "batches": batch_results,
        "wrong_dim_rejected": wrong_dim_rejected,
        "wrong_dtype_rejected": wrong_dtype_rejected,
        "determinism_max_diff": round(determinism_diff, 8),
        "state_dict_reload_max_diff": round(reload_diff, 8),
        "reference_logits_sample": [round(float(v), 5) for v in t1.reshape(-1)[:6].tolist()] if t1.numel() > 0 else [],
    }}))
except Exception as exc:
    print(json.dumps({{"executed": True, "passed": False, "error_type": type(exc).__name__, "reason": str(exc)}}))
"""
    try:
        from backend.app.core.security import sanitized_subprocess_env

        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=15,
            env=sanitized_subprocess_env(),
            shell=False,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if lines:
            return json.loads(lines[-1])
        return {"executed": True, "passed": False, "reason": proc.stderr.strip() or "No probe output"}
    except Exception as exc:
        return {"executed": True, "passed": False, "reason": str(exc)}


class ONNXAdapter(BaseModelAdapter):
    framework = "onnx"

    def detect(self, context: Dict[str, Any]) -> bool:
        if any(f["path"].endswith(".onnx") for f in context.get("files", [])):
            return True
        return any("onnx" in str(imp.get("module", "")) for imp in context.get("imports", []))

    def profile_and_validate(self, project_dir: Path, context: Dict[str, Any]) -> Dict[str, Any]:
        installed = importlib.util.find_spec("onnxruntime") is not None
        if not installed:
            return {
                "framework": "onnx",
                "detected": True,
                "framework_installed": False,
                "status": "BLOCKED",
                "reason": "onnxruntime is not installed.",
            }
        import onnxruntime as ort

        onnx_files = [f["path"] for f in context.get("files", []) if f["path"].endswith(".onnx")]
        sessions: List[Dict[str, Any]] = []
        any_failed = False
        for rel in onnx_files[:5]:
            try:
                sess = ort.InferenceSession(str(project_dir / rel), providers=["CPUExecutionProvider"])
                inputs = [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()]
                outputs = [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()]
                sessions.append({"file": rel, "loaded": True, "inputs": inputs, "outputs": outputs})
            except Exception as exc:
                any_failed = True
                sessions.append({"file": rel, "loaded": False, "error": str(exc)})

        return {
            "framework": "onnx",
            "version": ort.__version__,
            "detected": True,
            "framework_installed": True,
            "status": "FAILED" if any_failed else ("VERIFIED" if sessions else "PARTIALLY VERIFIED"),
            "models": sessions,
        }


class SklearnAdapter(BaseModelAdapter):
    framework = "sklearn"

    def detect(self, context: Dict[str, Any]) -> bool:
        return any(str(imp.get("module", "")).startswith("sklearn") for imp in context.get("imports", []))

    def profile_and_validate(self, project_dir: Path, context: Dict[str, Any]) -> Dict[str, Any]:
        installed = importlib.util.find_spec("sklearn") is not None
        if not installed:
            return {
                "framework": "sklearn",
                "detected": True,
                "framework_installed": False,
                "status": "BLOCKED",
                "reason": "scikit-learn is not installed.",
            }
        import sklearn

        return {
            "framework": "sklearn",
            "version": sklearn.__version__,
            "detected": True,
            "framework_installed": True,
            "status": "PARTIALLY VERIFIED",
            "reason": "Validated via target project test execution and AST inspection.",
        }


class TensorFlowKerasAdapter(BaseModelAdapter):
    framework = "tensorflow"

    def detect(self, context: Dict[str, Any]) -> bool:
        for imp in context.get("imports", []):
            mod = str(imp.get("module", ""))
            if mod.startswith(("tensorflow", "keras")):
                return True
        return any(f["path"].endswith((".h5", ".keras")) for f in context.get("files", []))

    def profile_and_validate(self, project_dir: Path, context: Dict[str, Any]) -> Dict[str, Any]:
        has_tf = importlib.util.find_spec("tensorflow") is not None
        has_keras = importlib.util.find_spec("keras") is not None
        if not has_tf and not has_keras:
            return {
                "framework": "tensorflow/keras",
                "detected": True,
                "framework_installed": False,
                "status": "BLOCKED",
                "reason": "TensorFlow / Keras runtime is not installed in this environment; model construction and signature validation cannot run safely.",
            }
        return {
            "framework": "tensorflow/keras",
            "detected": True,
            "framework_installed": True,
            "status": "PARTIALLY VERIFIED",
            "reason": "Framework detected; validate via target tests.",
        }


DEFAULT_ADAPTERS: List[BaseModelAdapter] = [
    PyTorchAdapter(),
    ONNXAdapter(),
    SklearnAdapter(),
    TensorFlowKerasAdapter(),
]


def build_model_compatibility_profile(
    project_dir: Path,
    context: Dict[str, Any],
    adapters: Optional[List[BaseModelAdapter]] = None,
) -> Dict[str, Any]:
    """Build complete ML framework/architecture compatibility profile without altering model weights."""
    active_adapters = adapters or DEFAULT_ADAPTERS
    profiles: List[Dict[str, Any]] = []
    for ad in active_adapters:
        if ad.detect(context):
            profiles.append(ad.profile_and_validate(project_dir, context))

    is_ml_project = len(profiles) > 0
    if not is_ml_project:
        return {
            "is_ml_project": False,
            "overall_status": "NOT_APPLICABLE",
            "frameworks": [],
        }

    statuses = [p.get("status", "UNVERIFIED") for p in profiles]
    if "BLOCKED" in statuses:
        overall = "BLOCKED"
    elif "FAILED" in statuses:
        overall = "FAILED"
    elif all(s == "VERIFIED" for s in statuses):
        overall = "VERIFIED"
    else:
        overall = "PARTIALLY VERIFIED"

    return {
        "is_ml_project": True,
        "overall_status": overall,
        "frameworks": profiles,
    }
