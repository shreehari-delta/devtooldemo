# CausalGate

**Causally-Tested, Edge-Deployable Code Security Intelligence**

> **Research prototype. Triage aid, not a replacement for security review. Expect false positives.**

CausalGate is a complete, CPU-first, open-source C/C++ vulnerability auditing platform that combines Tree-sitter AST + approximate CFG/DFG graph construction, a causal-inspired dual-branch Graph Neural Network (`CausalGate`), validated benign-transformation stress testing, vulnerable-vs-fixed patch comparison (`Patch-Flip`), bounded defensive robustness search (`CFS`), split-conformal risk calibration, and graph-to-line explainability.

## Key Features

- **Genuine Static + Graph Engine**: Tree-sitter C/C++ parser building AST, scoped intraprocedural CFG approximations, reaching-definitions DFG approximations, and call-site edges (`backend/app/pipeline/graph_builder.py`).
- **Four Real PyG / PyTorch Models**: `BoW-MLP` (797,185 params), `GCN` (844,033 params), `VulGNN_Edge` (1,005,736 params), and `CausalGate` (1,060,394 params) with dual `alpha_c` / `alpha_s` attention.
- **Leakage-Free Dataset Pipeline**: `bstee615/diversevul` ingestion, line-preserving comment stripping, SHA-256 deduplication, and project/commit-grouped splits (`train`, `val`, `calibration`, `test_seen`, `test_unseen`).
- **Signature Research Tools**:
  - 8 validated benign source transformations (`rename_local_vars`, `whitespace_reformat`, `insert_benign_comment`, `brace_style`, `unused_local_var`, `unreachable_dead_branch`, `reorder_independent_decls`, `equivalent_condition_rewrite`).
  - Vulnerable-vs-fixed `Patch-Flip` analysis (`P_pair`).
  - Bounded defensive search (`K <= 10`) reporting Benign-Transformation Verdict-Flip Rate and Causal Fidelity Score (`CFS`).
  - Split-conformal risk dial (`alpha` in `{0.01, 0.05, 0.10, 0.20}`).
  - Graph explainability (`Gradient x Input + alpha_c` and PyG `GNNExplainer`) synced to Monaco source lines and Cytoscape nodes.
- **Integrity & Privacy**: `weights/MANIFEST.json` SHA-256 verification on startup; SQLite audit history omits raw source code unless explicitly enabled.

## Installation

### Windows (PowerShell)
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
cd frontend
npm install
cd ..
Copy-Item .env.example .env
```

### Linux / macOS
```bash
python3 -m pip install --upgrade pip
pip install -r requirements.txt
cd frontend && npm install && cd ..
cp .env.example .env
```

## Data Preparation, Training & Evaluation

```bash
# 1. Download & cache DiverseVul (20,000 functions default)
python scripts/download_data.py --sample-size 20000

# 2. Clean, deduplicate, and generate leakage-free splits + train-only BPE tokenizer
python scripts/prepare_data.py --sample-size 20000

# 3. Train models on CPU (demo 5-minute run) or full Colab GPU (scripts/colab_train.sh)
python scripts/train.py --models bow_mlp gcn vulgnn_edge causalgate --epochs 8 --max-train 1600 --max-val 300 --demo

# 4. Evaluate, calibrate, run ablations, and benchmark CPU latency
python scripts/evaluate.py --max-test 250 --robustness-samples 12
python scripts/evaluate_ablations.py --epochs 4 --max-train 200 --max-val 80
python scripts/benchmark.py --warmup 20 --functions 200
```

## Running the Application

Start the FastAPI backend:
```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Start the React + TypeScript frontend (in a second terminal):
```bash
cd frontend
npm run dev
```
Open `http://127.0.0.1:5173`.

## CLI Security Gate

Audit staged Git C/C++ changes or a specific file:
```bash
python -m backend.app.cli audit --staged
python -m backend.app.cli audit --file path/to/file.c --fail-above 0.75
```
See `.pre-commit-config.yaml` and `.github/workflows/causalgate-ci.yml`.

## Local Stdio MCP Server (Claude Code / Cursor / OpenCode)

Run CausalGate's local privacy-first MCP tools (`scan_function`, `get_causal_trace`, `verify_patch`) over stdio with zero network egress:

```bash
python -m backend.app.mcp_server
```

**Claude Code (`~/.claude.json` or `.mcp.json`)**:
```json
{
  "mcpServers": {
    "causalgate": {
      "command": "python",
      "args": ["-m", "backend.app.mcp_server"],
      "cwd": "."
    }
  }
}
```

**Cursor (`.cursor/mcp.json`)**:
```json
{
  "mcpServers": {
    "causalgate": {
      "command": "python",
      "args": ["-m", "backend.app.mcp_server"]
    }
  }
}
```

**OpenCode (`opencode.json`)**:
```json
{
  "mcp": {
    "causalgate": {
      "type": "local",
      "command": ["python", "-m", "backend.app.mcp_server"]
    }
  }
}
```

## Verification & Tests

```bash
python scripts/verify_installation.py
cd frontend && npm run build && npm test
```

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [Model Card](docs/MODEL_CARD.md)
- [Data Card](docs/DATA_CARD.md)
- [API Reference](docs/API.md)
- [Limitations & Disclaimers](docs/LIMITATIONS.md)
- [Experimental Results](RESULTS.md)
- [90-Second Demo Script](DEMO_SCRIPT.md)
