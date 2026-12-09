"""CLI to download, clean, temporally split LendingClub 2007-2011, and fit ML-Anchor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BORDERLINE_MARGIN, TAU_BASE
from src.data_lendingclub import (
    assign_borderline_stratum,
    download_lendingclub_raw,
    preprocess_lendingclub,
    read_loanstats_csv,
    save_cases_jsonl,
    stratified_sample_cases,
    temporal_split_lendingclub,
)
from src.ml_anchor import fit_ml_anchor_and_text_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LendingClub 2007-2011 dataset and ML-Anchor.")
    parser.add_argument("--raw_dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--min_desc_words", type=int, default=30)
    parser.add_argument("--train_max_year", type=int, default=2010)
    parser.add_argument("--test_min_year", type=int, default=2011)
    parser.add_argument("--pilot_n", type=int, default=250)
    parser.add_argument("--full_test_n", type=int, default=1800)
    parser.add_argument("--ml_backend", type=str, default="auto", choices=["auto", "lightgbm", "hgb"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    csv_path = download_lendingclub_raw(args.raw_dir)
    print(f"[1/5] Raw CSV ready: {csv_path} ({csv_path.stat().st_size / 1e6:.2f} MB)")

    raw_df = read_loanstats_csv(csv_path)
    print(f"[2/5] Loaded raw rows={len(raw_df):,}, cols={len(raw_df.columns)}")

    clean_df = preprocess_lendingclub(raw_df, min_desc_words=args.min_desc_words)
    year_summary = (
        clean_df.groupby("issue_year")["y_true"]
        .agg(["count", "mean"])
        .rename(columns={"mean": "default_rate"})
    )
    print(f"[3/5] Cleaned substantive-text loans={len(clean_df):,} (overall default={clean_df['y_true'].mean():.4f})")
    print(year_summary.to_string())

    train_df, test_df = temporal_split_lendingclub(
        clean_df,
        train_max_year=args.train_max_year,
        test_min_year=args.test_min_year,
    )
    print(
        f"[4/5] Temporal split: train(<= {args.train_max_year})={len(train_df):,} "
        f"(def={train_df['y_true'].mean():.4f}), "
        f"test(>= {args.test_min_year})={len(test_df):,} (def={test_df['y_true'].mean():.4f})"
    )

    artifacts = fit_ml_anchor_and_text_baseline(
        train_df,
        test_df,
        ml_backend=args.ml_backend,
        seed=args.seed,
    )
    print(f"      ML-Anchor ({artifacts.ml_backend_used}) held-out metrics: {artifacts.metrics_ml_test}")
    print(f"      Logistic Scorecard held-out metrics: {artifacts.metrics_logreg_test}")
    print(f"      Text-Only Neutral held-out metrics: {artifacts.metrics_text_test}")

    test_df["p_ml"] = artifacts.p_ml_test
    test_df["p_logreg"] = artifacts.p_logreg_test
    test_df["p_text"] = artifacts.p_text_test
    test_df["hard_soft_conflict"] = np.abs(test_df["p_ml"] - test_df["p_text"])
    test_df["hard_soft_signed"] = test_df["p_text"] - test_df["p_ml"]
    test_df["borderline_stratum"] = assign_borderline_stratum(
        test_df["p_ml"].to_numpy(),
        tau=TAU_BASE,
        margin=BORDERLINE_MARGIN,
    )

    # Sample full held-out evaluation pool first, then draw deterministic 250-loan pilot from it
    full_pool = stratified_sample_cases(test_df, n_samples=args.full_test_n, seed=args.seed)
    pilot_250 = stratified_sample_cases(full_pool, n_samples=args.pilot_n, seed=args.seed + 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pilot_path = args.out_dir / "lendingclub_pilot_250.jsonl"
    pool_path = args.out_dir / "lendingclub_test_pool.jsonl"
    meta_path = args.out_dir / "lendingclub_metadata.json"

    save_cases_jsonl(pilot_250, pilot_path)
    save_cases_jsonl(full_pool, pool_path)

    metadata = {
        "dataset": "LendingClub_2007_2011_LoanStats3a",
        "min_desc_words": args.min_desc_words,
        "train_max_year": args.train_max_year,
        "test_min_year": args.test_min_year,
        "tau_base": TAU_BASE,
        "borderline_margin": BORDERLINE_MARGIN,
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(clean_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "full_pool_rows": int(len(full_pool)),
        "pilot_rows": int(len(pilot_250)),
        "train_default_rate": float(train_df["y_true"].mean()),
        "test_default_rate": float(test_df["y_true"].mean()),
        "full_pool_default_rate": float(full_pool["y_true"].mean()),
        "pilot_default_rate": float(pilot_250["y_true"].mean()),
        "pilot_strata_counts": pilot_250["borderline_stratum"].value_counts().to_dict(),
        "full_pool_strata_counts": full_pool["borderline_stratum"].value_counts().to_dict(),
        "ml_backend_used": artifacts.ml_backend_used,
        "active_numeric_features": artifacts.active_numeric_features,
        "active_categorical_features": artifacts.active_categorical_features,
        "metrics_ml_test": artifacts.metrics_ml_test,
        "metrics_logreg_test": artifacts.metrics_logreg_test,
        "metrics_text_test": artifacts.metrics_text_test,
        "year_breakdown": {
            int(yr): {"count": int(row["count"]), "default_rate": float(row["default_rate"])}
            for yr, row in year_summary.iterrows()
        },
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[5/5] Saved:\n  - {pilot_path}\n  - {pool_path}\n  - {meta_path}")
    print(f"      Pilot strata: {metadata['pilot_strata_counts']} (default_rate={metadata['pilot_default_rate']:.4f})")


if __name__ == "__main__":
    main()
