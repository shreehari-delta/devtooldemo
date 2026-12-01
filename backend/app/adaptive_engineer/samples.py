"""Built-in fault-injection sample projects covering every validation & regression test scenario."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from backend.app.config import settings

_SAMPLES_DIR = settings.data_dir / "engineer_samples"


SAMPLE_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "py_syntax_and_logic": {
        "id": "py_syntax_and_logic",
        "title": "Python Syntax + ZeroDivision Logic Bug",
        "category": "syntax_and_runtime",
        "description": "Contains a missing colon syntax error in calculator.py and a zero-denominator edge case tested by pytest.",
        "files": {
            "calculator.py": (
                "def safe_divide(a: float, b: float) -> float\n"
                "    return a / b\n"
            ),
            "test_calculator.py": (
                "import pytest\n"
                "from calculator import safe_divide\n\n"
                "def test_divide_regular():\n"
                "    assert safe_divide(10, 2) == 5.0\n\n"
                "def test_divide_by_zero():\n"
                "    with pytest.raises(ValueError):\n"
                "        safe_divide(10, 0)\n"
            ),
        },
    },
    "py_import_and_api": {
        "id": "py_import_and_api",
        "title": "Cross-Module Import Typo & API Arity Mismatch",
        "category": "import_and_api",
        "description": "Imports nonexistent helper symbol and calls summarize() with wrong argument count across two Python modules.",
        "files": {
            "metrics_lib.py": (
                "def compute_score(hits: int, total: int) -> float:\n"
                "    if total <= 0:\n"
                "        return 0.0\n"
                "    return round(hits / total, 4)\n"
            ),
            "reporter.py": (
                "from metrics_lib import compute_scroe\n\n"
                "def build_report(hits: int, total: int) -> dict:\n"
                "    score = compute_score(hits, total, True)\n"
                "    return {'score': score}\n"
            ),
            "test_reporter.py": (
                "from reporter import build_report\n\n"
                "def test_report_basic():\n"
                "    assert build_report(3, 4) == {'score': 0.75}\n"
            ),
        },
    },
    "pytorch_shape_mismatch": {
        "id": "pytorch_shape_mismatch",
        "title": "PyTorch Semantic Feature Truncation Mismatch (8-Feature Contract)",
        "category": "pytorch_tensor_shape",
        "description": "Classifier expects 8 semantic AST/CFG features (nn.Linear(8, 16)); preprocessing accidentally slices FEATURE_KEYS[:6] omitting free_calls and guard_count, while baseline schema tests also run.",
        "files": {
            "requirements.txt": "torch>=2.0.0\n",
            "model_net.py": (
                "import torch\n"
                "import torch.nn as nn\n\n"
                "class RiskNet(nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.fc1 = nn.Linear(8, 16)\n"
                "        self.relu = nn.ReLU()\n"
                "        self.head = nn.Linear(16, 2)\n\n"
                "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
                "        return self.head(self.relu(self.fc1(x)))\n"
            ),
            "preprocess.py": (
                "from typing import Dict, List\n"
                "import torch\n\n"
                "FEATURE_KEYS = (\n"
                "    'ast_depth',\n"
                "    'cfg_depth',\n"
                "    'degree',\n"
                "    'kb_risk',\n"
                "    'pointer_ops',\n"
                "    'alloc_calls',\n"
                "    'free_calls',\n"
                "    'guard_count',\n"
                ")\n\n"
                "def extract_features(records: List[Dict[str, float]]) -> torch.Tensor:\n"
                "    # Bug: slices only first 6 feature definitions, dropping free_calls & guard_count\n"
                "    active_keys = FEATURE_KEYS[:6]\n"
                "    rows = [[float(rec[k]) for k in active_keys] for rec in records]\n"
                "    return torch.tensor(rows, dtype=torch.float32)\n"
            ),
            "test_pipeline.py": (
                "import torch\n"
                "from model_net import RiskNet\n"
                "from preprocess import FEATURE_KEYS, extract_features\n\n"
                "SAMPLE_RECORDS = [\n"
                "    {'ast_depth': 3, 'cfg_depth': 2, 'degree': 4, 'kb_risk': 0.8, 'pointer_ops': 2, 'alloc_calls': 1, 'free_calls': 1, 'guard_count': 2},\n"
                "    {'ast_depth': 2, 'cfg_depth': 1, 'degree': 2, 'kb_risk': 0.1, 'pointer_ops': 0, 'alloc_calls': 0, 'free_calls': 0, 'guard_count': 1},\n"
                "    {'ast_depth': 5, 'cfg_depth': 4, 'degree': 6, 'kb_risk': 0.9, 'pointer_ops': 3, 'alloc_calls': 2, 'free_calls': 1, 'guard_count': 0},\n"
                "]\n\n"
                "def test_feature_contract_schema():\n"
                "    assert len(FEATURE_KEYS) == 8\n"
                "    net = RiskNet()\n"
                "    assert net.fc1.in_features == 8\n\n"
                "def test_forward_end_to_end():\n"
                "    net = RiskNet()\n"
                "    x = extract_features(SAMPLE_RECORDS)\n"
                "    assert x.shape == (3, 8)\n"
                "    # Verify real semantic columns (free_calls & guard_count) rather than constant ones\n"
                "    assert torch.allclose(x[:, 6], torch.tensor([1.0, 0.0, 1.0]))\n"
                "    assert torch.allclose(x[:, 7], torch.tensor([2.0, 1.0, 0.0]))\n"
                "    out = net(x)\n"
                "    assert out.shape == (3, 2)\n"
                "    assert not torch.isnan(out).any()\n"
            ),
        },
    },
    "pytorch_placeholder_ambiguous": {
        "id": "pytorch_placeholder_ambiguous",
        "title": "PyTorch Ambiguous Placeholder Tensor (Refuses Blind Padding)",
        "category": "ambiguous_placeholder",
        "description": "Emits torch.ones((batch_size, 6)) with no domain feature specification for columns 6..7. Demonstrates honest UNVERIFIED refusal rather than fake padding.",
        "files": {
            "requirements.txt": "torch>=2.0.0\n",
            "model_net.py": (
                "import torch\n"
                "import torch.nn as nn\n\n"
                "class RiskNet(nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.fc1 = nn.Linear(8, 16)\n"
                "        self.head = nn.Linear(16, 2)\n\n"
                "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
                "        return self.head(torch.relu(self.fc1(x)))\n"
            ),
            "preprocess.py": (
                "import torch\n\n"
                "def extract_features(batch_size: int = 2) -> torch.Tensor:\n"
                "    return torch.ones((batch_size, 6), dtype=torch.float32)\n"
            ),
            "test_pipeline.py": (
                "from model_net import RiskNet\n"
                "from preprocess import extract_features\n\n"
                "def test_forward():\n"
                "    assert RiskNet()(extract_features(2)).shape == (2, 2)\n"
            ),
        },
    },
    "c_security_memory": {
        "id": "c_security_memory",
        "title": "C Buffer Overflow & Pointer Lifecycle (Native Compiler Check)",
        "category": "c_memory_security",
        "description": "Contains unbounded strcpy (CWE-787) and post-free dereference (CWE-416). Tree-sitter/Pointer/ONNX run cleanly while native compilation reports BLOCKED if gcc/clang is absent.",
        "files": {
            "parser_util.c": (
                "#include <stdlib.h>\n"
                "#include <string.h>\n\n"
                "void handle_token(const char *tok) {\n"
                "    char buf[16];\n"
                "    strcpy(buf, tok);\n"
                "    char *p = (char *)malloc(16);\n"
                "    free(p);\n"
                "    *p = 'x';\n"
                "}\n"
            ),
        },
    },
    "regression_trap": {
        "id": "regression_trap",
        "title": "Regression Detection & Ambiguous Spec Project",
        "category": "regression_detection",
        "description": "Two coupled requirements in normalize_bounds: naive fix for zero-clamping breaks negative preservation test unless both invariants hold.",
        "files": {
            "bounds.py": (
                "def clamp_positive(val: int, limit: int = 100) -> int:\n"
                "    # Bug: allows values > limit\n"
                "    if val < 0:\n"
                "        return 0\n"
                "    return val\n"
            ),
            "test_bounds.py": (
                "from bounds import clamp_positive\n\n"
                "def test_negative_zero():\n"
                "    assert clamp_positive(-5) == 0\n\n"
                "def test_upper_limit():\n"
                "    assert clamp_positive(150, limit=100) == 100\n\n"
                "def test_interior():\n"
                "    assert clamp_positive(42, limit=100) == 42\n"
            ),
        },
    },
    "tf_blocked_framework": {
        "id": "tf_blocked_framework",
        "title": "TensorFlow/Keras Blocked Environment Check",
        "category": "blocked_ml_framework",
        "description": "References tensorflow.keras model; demonstrates honest BLOCKED gate behavior when TensorFlow is not installed locally.",
        "files": {
            "tf_classifier.py": (
                "import tensorflow as tf\n\n"
                "def build_tf_model():\n"
                "    return tf.keras.Sequential([tf.keras.layers.Dense(4, input_shape=(8,))])\n"
            ),
            "test_tf_classifier.py": (
                "from tf_classifier import build_tf_model\n\n"
                "def test_model():\n"
                "    m = build_tf_model()\n"
                "    assert m is not None\n"
            ),
        },
    },
}


def materialize_sample_projects(base_dir: Path | None = None) -> List[Dict[str, Any]]:
    root = (base_dir or _SAMPLES_DIR).resolve()
    root.mkdir(parents=True, exist_ok=True)
    out: List[Dict[str, Any]] = []
    for key, spec in SAMPLE_DEFINITIONS.items():
        pdir = root / key
        pdir.mkdir(parents=True, exist_ok=True)
        for rel, content in spec["files"].items():
            f = pdir / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(content, encoding="utf-8")
        out.append(
            {
                "id": spec["id"],
                "title": spec["title"],
                "category": spec["category"],
                "description": spec["description"],
                "path": str(pdir),
                "files": sorted(spec["files"].keys()),
            }
        )
    return out
