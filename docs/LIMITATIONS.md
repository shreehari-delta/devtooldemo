# CausalGate Limitations & Scientific Disclaimers

> **Mandatory Warning**: Research prototype. Triage aid, not a replacement for security review. Expect false positives.

1. **Not Causal Proof**: CausalGate uses causal-inspired dual-branch representation learning and intervention testing. It does **not** formally prove causality or absence/presence of vulnerabilities.
2. **Approximate Intraprocedural Analysis**: Tree-sitter CFG and DFG builders approximate single-function control and reaching-definition flows. They do not resolve interprocedural calls, function pointers, complex heap aliasing, macro expansions, or C++ template instantiation.
3. **No Compiler-Verified Equivalence for All Transforms**: While every benign transformation is validated by Tree-sitter (and `gcc`/`clang -fsyntax-only` when installed), full semantic equivalence in C/C++ under arbitrary undefined behavior cannot be guaranteed without formal verification.
4. **Dataset Label Noise**: DiverseVul labels are derived from security-fix commits, which can label untouched functions in the same commit or miss latent vulnerabilities.
5. **Project Distribution Shift & Conformal Assumptions**: Split-conformal false-alarm bounds rely on exchangeability between the safe calibration split and test inputs. Unseen repositories with different coding idioms can violate that assumption; universal false-positive control is not claimed.
6. **Explanation Faithfulness**: Gradient × Input, `alpha_c`, and GNNExplainer scores are post-hoc/architectural model interpretations, not proofs of root cause.
7. **CPU Demo Training Scope**: Checkpoints labeled `DEMO (5-minute CPU run)` are trained on a bounded CPU subset and are not equivalent to multi-seed full-dataset GPU training.
