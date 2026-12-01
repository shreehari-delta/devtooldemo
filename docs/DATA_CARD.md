# CausalGate Data Card

## 1. Provenance

- **Primary Dataset**: `bstee615/diversevul` (Hugging Face mirror of DiverseVul real-world C/C++ vulnerability commits).
- **Fallback / Secondary Support**: Local `wagner-group/diversevul` JSONL releases and NIST SARD Juliet C/C++ testcases (`load_juliet_directory`).
- **Sample Processed**: `20,000` raw functions scanned (`data/raw/diversevul_cache.jsonl` caches `30,000` raw functions locally for offline reproducibility).

## 2. Cleaning & Deduplication

- Comments stripped while preserving 1-based line alignment (`backend/app/pipeline/cleaning.py`).
- Juliet `FLAW`/`FIX` annotations extracted separately and stripped from model input.
- Exact SHA-256 deduplication on whitespace-normalized cleaned source (`16` exact duplicates removed).
- Schema/size validation dropped `3` missing-source records and `12` oversized (> 64 KB) functions.
- **Retained Clean Records**: `19,969` functions (`17,484` C, `2,485` C++).
- **Class Distribution**: `1,150` vulnerable (`5.76%`), `18,819` safe (`94.24%`).
- **Project Coverage**: `705` distinct C/C++ repositories (`linux`, `qemu`, `openssl`, `php-src`, `FFmpeg`, etc.).

## 3. Leakage-Free Splitting (`seed=42`)

Splits are grouped by `(project, commit_id)`, with at least 15% of distinct projects held out exclusively for `test_unseen`:

| Split | Total Functions | Positive (Vulnerable) | Purpose |
|---|---:|---:|---|
| `train` | 12,171 | 718 | Model & BPE tokenizer training |
| `val` | 1,743 | 115 | Early stopping & model selection |
| `calibration` | 1,740 | 94 | Dedicated split-conformal calibration |
| `test_seen` | 1,745 | 97 | In-distribution project evaluation |
| `test_unseen` | 2,570 | 126 | Held-out project generalization |

- **Leakage Audit**: `passed = true` (zero SHA-256 hash overlap across splits; zero held-out project overlap in `train`, `val`, `calibration`, or `test_seen`).

## 4. Label Quality & Limitations

DiverseVul labels originate from security-fix commits; some commit-associated safe functions or unpatched functions may carry noisy labels.
