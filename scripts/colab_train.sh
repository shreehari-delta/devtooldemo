#!/usr/bin/env bash
set -euo pipefail

# Optional Google Colab GPU training workflow for full 20,000+ DiverseVul functions
python -m pip install -r requirements.txt
python scripts/download_data.py --sample-size 20000
python scripts/prepare_data.py --sample-size 20000 --allow-hf-tokenizer
python scripts/train.py --models bow_mlp gcn vulgnn_edge causalgate --epochs 20 --batch-size 64
python scripts/evaluate.py --max-test 2000 --robustness-samples 50
python scripts/evaluate_ablations.py --epochs 10 --max-train 4000 --max-val 500
python scripts/benchmark.py --warmup 20 --functions 200
