# CausalGate Model Card

## Model Overview

CausalGate implements four real PyTorch / PyTorch Geometric architectures for C/C++ function-level vulnerability triage on CPU:

| Model | Parameters | Checkpoint Size | Training Status |
|---|---:|---:|---|
| `causalgate` (Dual-branch `h_orig` + `h_security` + 5-layer `GeneralConv`) | 1,060,394 | 4,263,557 B | `DEMO (5-minute CPU run)` |
| `vulgnn_edge` (5-layer edge-conditioned `GeneralConv`) | 1,005,736 | 4,040,309 B | `DEMO (5-minute CPU run)` |
| `gcn` (3-layer `GCNConv` + `GraphNorm`) | 844,033 | 3,383,326 B | `DEMO (5-minute CPU run)` |
| `bow_mlp` (Graph-agnostic pooled token MLP) | 797,185 | 3,192,329 B | `DEMO (5-minute CPU run)` |

## Intended Use

- Research prototype and triage aid for C/C++ functions (`c`, `cpp`).
- **Not** a replacement for manual security review, formal verification, or fuzzing.

## Training Data & Procedure

- Trained on a balanced CPU subsample (`1,600` train / `300` val functions) drawn from the leakage-free `19,969`-function `bstee615/diversevul` splits (`train` = 12,171, `val` = 1,743, `calibration` = 1,740, `test_seen` = 1,745, `test_unseen` = 2,570).
- `causalgate` trained with AdamW (`lr=1e-3`), cosine scheduler, gradient clipping (`1.0`), class-weighted BCE (`pos_weight` from train only), plus consistency (`55` pairs), vulnerable/fixed ranking (`34` pairs), and intervention losses.

## Measured Evaluation (`1` Seed, CPU Demo Run)

| Model | Seen PR-AUC | Unseen PR-AUC | P_pair | R_robust | CFS |
|---|---:|---:|---:|---:|---:|
| `causalgate` | 0.0883 | 0.2932 | 0.60 | 1.0000 | 0.7500 |
| `vulgnn_edge` | 0.0812 | 0.2096 | 0.60 | 0.9167 | 0.7253 |
| `gcn` | 0.0794 | 0.2768 | 0.60 | 0.9167 | 0.7253 |
| `bow_mlp` | 0.0971 | 0.2556 | 0.40 | 1.0000 | 0.5714 |

## Known Failure Modes & Limitations

- Low precision on imbalanced seen-project test sets during short 5-minute CPU demo training; full GPU multi-seed training (`scripts/colab_train.sh`) is recommended for production research studies.
- Spurious API bias: guarded calls to `strcpy` or `memcpy` can trigger false positives.
- Intraprocedural graph scope only; conformal calibration false-alarm rates shifted slightly under evaluation (`0.088–0.089` vs `0.05` target).
