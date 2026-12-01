"""Preprocess, deduplicate, split leakage-free, and initialize training-only tokenizer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.config import settings
from backend.app.pipeline.data_pipeline import (
    load_diversevul_hf,
    load_juliet_directory,
    save_processed_dataset,
    validate_and_clean_records,
)
from backend.app.pipeline.feature_encoder import CodeTokenizer
from backend.app.pipeline.splitting import save_splits, split_records_leakage_free


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean, deduplicate, and split dataset.")
    parser.add_argument("--sample-size", type=int, default=settings.default_sample_size)
    parser.add_argument("--minhash-dedup", action="store_true", help="Enable MinHash near-dedup")
    parser.add_argument("--juliet-dir", type=str, default=str(settings.data_dir / "raw" / "juliet"))
    parser.add_argument("--allow-hf-tokenizer", action="store_true", help="Try StarCoder2-3B tokenizer download")
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    args = parser.parse_args()

    raw_rows, ds_source = load_diversevul_hf(sample_size=args.sample_size)
    juliet_rows = load_juliet_directory(Path(args.juliet_dir))
    if juliet_rows:
        print(f"Loaded {len(juliet_rows)} additional NIST SARD Juliet records.")
        raw_rows.extend(juliet_rows)

    records, report = validate_and_clean_records(
        raw_rows,
        dataset_source=ds_source,
        max_records=args.sample_size,
        enable_minhash_dedup=args.minhash_dedup,
    )
    records_path, report_path = save_processed_dataset(records, report)
    print(f"Saved {len(records)} cleaned records -> {records_path}")
    print(f"Data quality report -> {report_path}")

    splits, manifest = split_records_leakage_free(
        records,
        dataset_version=f"{ds_source}:n={len(records)}",
        seed=args.seed,
    )
    manifest_path = save_splits(splits, manifest)
    print(f"Saved leakage-free splits -> {manifest_path}")
    print("Split counts:", manifest["split_counts"])
    print("Leakage audit passed:", manifest["leakage_audit"]["passed"])

    # Fit tokenizer strictly on train split only (never val/cal/test)
    train_texts = [r.cleaned_code for r in splits["train"]]
    tok = CodeTokenizer.load_or_create(
        allow_hf_download=args.allow_hf_tokenizer,
        train_corpus=train_texts,
        vocab_size=settings.vocab_size,
    )
    print(f"Tokenizer ready: {tok.source_name} (vocab_size={tok.vocab_size})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
