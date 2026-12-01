# CausalGate System Architecture

## 1. End-to-End Data & Inference Flow

```
C/C++ Source (Untrusted Input)
  ├─► Validation & Size Guard (max 64KB, language check)
  ├─► Comment Stripping (1-based line alignment preserved)
  ├─► Static Security KB (regex rules in risky_apis.json -> heuristic hints)
  ├─► Tree-sitter C/C++ Parser (partial-graph error recovery)
  │     ├─► AST Parent-Child Edges (AST_CHILD)
  │     ├─► Scoped Intraprocedural CFG Approximation (CFG_NEXT/TRUE/FALSE/LOOP_BACK/RETURN)
  │     ├─► Reaching-Definitions DFG Approximation (DFG_DEF_USE)
  │     └─► Call-Site Edges (CALL_SITE)
  ├─► Feature Encoder (StarCoder2 / Training-only BPE, 8 tokens/node, 16-d sinusoidal PE, 24-d x_sec)
  └─► PyTorch Geometric Data -> Model Registry (SHA-256 verified checkpoints)
        ├─► BoW-MLP (graph-agnostic token baseline)
        ├─► GCN (3-layer GCNConv + GraphNorm)
        ├─► VulGNN_Edge (5-layer edge-conditioned GeneralConv + PReLU + GraphNorm)
        └─► CausalGate (Dual-branch h_orig vs h_security + alpha_s/alpha_c attention + GeneralConv)
```

## 2. Dual-Branch CausalGate Design

- **Branch 1 (`h_orig`)**: Encodes raw source token embeddings (`node_tokens`) plus AST depth sinusoidal positional encoding. Sensitive to identifier naming and API surface syntax.
- **Branch 2 (`h_security`)**: Encodes structural node-type one-hot, graph degrees, AST/CFG depth, DFG def/use degrees, KB risk scalar, and sink flags (`x_sec`, 24 dims). Contains zero identifier token strings, making it structurally invariant to local variable renaming.
- **Dual Attention**: Computes per-graph normalized `alpha_c` over `h_security` and `alpha_s` over `h_orig`, scales by graph node count `N_g`, fuses `[N_g * alpha_c * h_security, N_g * alpha_s * h_orig]`, and refines via 5 edge-conditioned `GeneralConv` blocks before `global_mean_pool` and linear classification.

## 3. Research & Verification Subsystems

- **Benign Transformation Engine** (`backend/app/services/robustness.py`): 8 semantics-preserving source transformations validated with Tree-sitter (and `gcc`/`clang -fsyntax-only` when installed).
- **Patch-Flip Evaluator** (`backend/app/services/patchflip.py`): Compares vulnerable vs fixed function pairs (`P_pair`) and extracts diff lines.
- **Bounded Robustness Search** (`backend/app/services/redteam.py`): Defensive greedy search (depth <= 10) vs random baseline computing Benign-Transformation Verdict-Flip Rate (`ASR@K`) and Causal Fidelity Score (`CFS`).
- **Split-Conformal Risk Dial** (`backend/app/services/calibration.py`): Finite-sample quantile calibration on a held-out safe calibration split.
- **Graph Explainability** (`backend/app/services/explanation.py`): Gradient × Input + `alpha_c` attribution and PyG `GNNExplainer`, aggregated back to 1-based source line heatmaps.
