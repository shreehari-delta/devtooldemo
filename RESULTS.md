# CausalGate Experimental Results

> Generated automatically on `2026-11-29T13:51:44.569057+00:00` from measured JSON artifacts in `results/`.

> **Disclaimer**: Research prototype. Triage aid, not a replacement for security review. Expect false positives.

## Hardware & Environment

- **Device**: `cpu` (`Intel64 Family 6 Model 183 Stepping 1, GenuineIntel`)
- **Logical Cores**: `16`
- **RAM**: `15.71 GB`
- **Seeds Evaluated**: `1`

## Model Comparison (Seen vs Unseen Projects)

| Model | Status | Params | Seen PR-AUC | Seen F1 | Unseen PR-AUC | Unseen F1 | P_pair | R_robust | CFS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `causalgate` | DEMO (5-minute CPU run) | 1,060,394 | 0.0883 | 0.1401 | 0.2932 | 0.163 | 0.6 | 1.0 | 0.75 |
| `vulgnn_edge` | DEMO (5-minute CPU run) | 1,005,736 | 0.0812 | 0.1486 | 0.2096 | 0.1774 | 0.6 | 0.9167 | 0.7253 |
| `gcn` | DEMO (5-minute CPU run) | 844,033 | 0.0794 | 0.1408 | 0.2768 | 0.1803 | 0.6 | 0.9167 | 0.7253 |
| `bow_mlp` | DEMO (5-minute CPU run) | 797,185 | 0.0971 | 0.1746 | 0.2556 | 0.1774 | 0.4 | 1.0 | 0.5714 |

## Calibration & Benchmarks

- **`causalgate` (alpha=0.05)**: threshold=`0.744538`, cal_n=`250`, seen_FAR=`0.0894`, unseen_FAR=`0.0882`
- **`vulgnn_edge` (alpha=0.05)**: threshold=`0.747938`, cal_n=`250`, seen_FAR=`0.0553`, unseen_FAR=`0.0672`
- **`gcn` (alpha=0.05)**: threshold=`0.754278`, cal_n=`250`, seen_FAR=`0.0638`, unseen_FAR=`0.0756`
- **`bow_mlp` (alpha=0.05)**: threshold=`0.822454`, cal_n=`250`, seen_FAR=`0.0468`, unseen_FAR=`0.0252`

## Limitations & Honest Reporting

- Evaluation reflects actual CPU run; multi-seed variance requires running 3+ seeds.
- CFG and DFG are intraprocedural Tree-sitter approximations, not full compiler IR.
- Project distribution shift on unseen repositories can violate split-conformal exchangeability.
