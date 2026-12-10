"""CLI to construct Dataset 2 (SEC EDGAR 10-K Corporate Credit Deterioration & Distress)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BORDERLINE_MARGIN, TAU_BASE
from src.data_lendingclub import assign_borderline_stratum, save_cases_jsonl, stratified_sample_cases
from src.data_sec_edgar import (
    SEC_HARD_CATEGORICAL_FEATURES,
    SEC_HARD_NUMERIC_FEATURES,
    anonymize_corporate_text,
    apply_leveraged_underwriting_frame,
    attach_distress_labels,
    download_fsds_quarter,
    extract_10k_financials_from_fsds,
    extract_credit_narrative_from_10k_text,
    fetch_10k_primary_document_html,
    fetch_cik_ticker_map,
    fetch_efts_events,
)
from src.ml_anchor import fit_ml_anchor_and_text_baseline


def _fetch_narratives_for_df(
    df: pd.DataFrame,
    html_cache_dir: Path,
    ticker_map: Dict[str, str],
    max_words: int = 420,
    min_words: int = 60,
    label: str = "subset",
) -> pd.DataFrame:
    """Download, extract, and anonymize Item 1A/7 credit excerpts for a dataframe of 10-Ks."""
    rows: List[Dict[str, object]] = []
    n_total = len(df)
    ok_cnt = 0
    for i, rec in enumerate(df.to_dict(orient="records")):
        plain = fetch_10k_primary_document_html(
            cik_str=str(rec["cik_str"]),
            adsh=str(rec["adsh"]),
            instance_hint=rec.get("instance"),
            html_cache_dir=html_cache_dir,
        )
        excerpt = extract_credit_narrative_from_10k_text(plain or "", max_words=max_words)
        anon = anonymize_corporate_text(
            excerpt,
            company_name=str(rec.get("name") or ""),
            ticker=ticker_map.get(str(rec["cik_str"])),
        )
        w_cnt = len(anon.split()) if anon else 0
        if w_cnt >= min_words:
            ok_cnt += 1
            rec["desc_clean"] = anon
            rec["desc_prompt_text"] = anon
            rec["desc_word_count"] = int(w_cnt)
            rows.append(rec)
        if (i + 1) % 50 == 0 or (i + 1) == n_total:
            print(f"      [{label}] fetched {i + 1}/{n_total} 10-Ks | substantive narratives={ok_cnt}")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SEC EDGAR corporate credit deterioration dataset.")
    parser.add_argument("--raw_dir", type=Path, default=ROOT / "data" / "raw" / "sec_edgar")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument(
        "--train_quarters",
        type=str,
        default="2021q1,2022q1,2023q1",
        help="DERA quarters for strictly out-of-time ML-Anchor training.",
    )
    parser.add_argument(
        "--test_quarters",
        type=str,
        default="2024q1,2025q1",
        help="DERA quarters for held-out evaluation (2025q1 is strictly post-cutoff).",
    )
    parser.add_argument("--horizon_days", type=int, default=548, help="Forward distress window (548d = 18 months).")
    parser.add_argument("--end_date", type=str, default="2026-09-30")
    parser.add_argument("--include_item301", action="store_true", help="Include 8-K Item 3.01 in primary y_true.")
    parser.add_argument("--metadata_only", action="store_true", help="Stop after XBRL + labels + ML-Anchor diagnostics.")
    parser.add_argument("--train_text_n", type=int, default=600, help="Train 10-K texts to fetch for Text-Only conflict baseline.")
    parser.add_argument("--test_pool_n", type=int, default=1200, help="Target held-out test firms (fetched with 10-K narratives).")
    parser.add_argument("--pilot_n", type=int, default=250)
    parser.add_argument("--max_words", type=int, default=420)
    parser.add_argument("--min_words", type=int, default=60)
    parser.add_argument("--ml_backend", type=str, default="auto", choices=["auto", "lightgbm", "hgb"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fsds_dir = args.raw_dir / "fsds"
    events_dir = args.raw_dir / "events"
    html_dir = args.raw_dir / "html_text"

    train_qs = [q.strip() for q in args.train_quarters.split(",") if q.strip()]
    test_qs = [q.strip() for q in args.test_quarters.split(",") if q.strip()]
    all_qs = train_qs + test_qs

    print(f"[1/6] Downloading & parsing SEC DERA XBRL quarters: {all_qs}")
    frames: List[pd.DataFrame] = []
    for q in all_qs:
        zp = download_fsds_quarter(q, fsds_dir)
        q_df = extract_10k_financials_from_fsds(zp)
        q_df["source_quarter"] = q
        q_df["is_post_cutoff"] = int(q >= "2024q3")
        print(f"      {q}: {len(q_df):,} non-financial operating 10-Ks (>= $25M assets)")
        frames.append(q_df)

    all_filings = pd.concat(frames, ignore_index=True)
    all_filings = all_filings.sort_values("filed_dt").drop_duplicates(subset=["adsh"]).reset_index(drop=True)

    print(f"[2/6] Querying SEC EFTS structured distress events (2020-01-01 to {args.end_date})")
    events = {
        "item103": fetch_efts_events(
            "item103", "8-K", '"Item 1.03"', 2020, args.end_date, events_dir, required_item="1.03"
        ),
        "item204": fetch_efts_events(
            "item204", "8-K", '"Item 2.04"', 2020, args.end_date, events_dir, required_item="2.04"
        ),
        "item301": fetch_efts_events(
            "item301", "8-K", '"Item 3.01"', 2020, args.end_date, events_dir, required_item="3.01"
        ),
        "going_concern": fetch_efts_events(
            "going_concern",
            "10-K",
            '"substantial doubt about its ability to continue as a going concern"',
            2020,
            args.end_date,
            events_dir,
            required_item=None,
        ),
    }
    for k, v in events.items():
        print(f"      EFTS {k}: {len(v):,} unique filings")

    labeled = attach_distress_labels(
        all_filings,
        events,
        horizon_days=args.horizon_days,
        include_item301_in_target=args.include_item301,
    )
    universe = apply_leveraged_underwriting_frame(labeled)

    summary = (
        universe.groupby("source_quarter")
        .agg(
            n=("adsh", "count"),
            strict_core_rate=("y_strict_core", "mean"),
            broad_301_rate=("y_broad_with_301", "mean"),
            fwd_103=("fwd_item103", "sum"),
            fwd_204=("fwd_item204", "sum"),
            fwd_gc=("fwd_going_concern", "sum"),
            fwd_301=("fwd_item301", "sum"),
        )
    )
    print(f"[3/6] Fresh leveraged/stressed corporate universe: {len(universe):,} 10-Ks")
    print(summary.to_string())

    train_df = universe.loc[universe["source_quarter"].isin(train_qs)].copy().reset_index(drop=True)
    test_df = universe.loc[universe["source_quarter"].isin(test_qs)].copy().reset_index(drop=True)
    print(
        f"[4/6] Temporal split: train({train_qs})={len(train_df):,} "
        f"(strict={train_df['y_strict_core'].mean():.4f}, broad={train_df['y_broad_with_301'].mean():.4f}) | "
        f"test({test_qs})={len(test_df):,} "
        f"(strict={test_df['y_strict_core'].mean():.4f}, broad={test_df['y_broad_with_301'].mean():.4f})"
    )

    # Fit out-of-time tabular ML-Anchor on full leveraged train_df
    art_tab = fit_ml_anchor_and_text_baseline(
        train_df,
        test_df,
        ml_backend=args.ml_backend,
        seed=args.seed,
        numeric_features=SEC_HARD_NUMERIC_FEATURES,
        categorical_features=SEC_HARD_CATEGORICAL_FEATURES,
        fit_text_model=False,
    )
    print(f"      Tabular ML-Anchor ({art_tab.ml_backend_used}) held-out metrics: {art_tab.metrics_ml_test}")
    print(f"      Tabular Logistic Scorecard held-out metrics: {art_tab.metrics_logreg_test}")

    post_mask = test_df["is_post_cutoff"].to_numpy(dtype=int) == 1
    if post_mask.sum() > 20 and len(np.unique(test_df.loc[post_mask, "y_true"])) == 2:
        from src.ml_anchor import evaluate_prob_predictions

        post_metrics = evaluate_prob_predictions(
            test_df.loc[post_mask, "y_true"].to_numpy(int),
            art_tab.p_ml_test[post_mask],
        )
        print(f"      Post-cutoff (2025q1) ML-Anchor metrics: {post_metrics}")

    if args.metadata_only:
        print("[Done --metadata_only] Inspect base rates and AUC above before fetching 10-K narratives.")
        return

    test_df["p_ml"] = art_tab.p_ml_test
    test_df["p_logreg"] = art_tab.p_logreg_test
    test_df["borderline_stratum"] = assign_borderline_stratum(
        test_df["p_ml"].to_numpy(), tau=TAU_BASE, margin=BORDERLINE_MARGIN
    )

    # Fetch 10-K narratives for stratified train sample (for non-circular Text-Only conflict) and held-out test pool
    print("[5/6] Downloading & anonymizing 10-K MD&A + Risk Factors excerpts...")
    train_for_text = stratified_sample_cases(
        train_df, n_samples=min(int(args.train_text_n * 1.15), len(train_df)), seed=args.seed, stratify_cols=("y_true",)
    )
    test_candidates = stratified_sample_cases(
        test_df,
        n_samples=min(int(args.test_pool_n * 1.15), len(test_df)),
        seed=args.seed + 10,
        stratify_cols=("y_true", "is_post_cutoff", "borderline_stratum"),
    )

    ticker_map = fetch_cik_ticker_map(events_dir)
    train_with_txt = _fetch_narratives_for_df(
        train_for_text, html_dir, ticker_map, max_words=args.max_words, min_words=args.min_words, label="train_10k"
    )
    test_with_txt = _fetch_narratives_for_df(
        test_candidates, html_dir, ticker_map, max_words=args.max_words, min_words=args.min_words, label="test_10k"
    )

    # Fit out-of-time Text-Only Neutral baseline strictly on train_with_txt -> score test_with_txt
    art_full = fit_ml_anchor_and_text_baseline(
        train_with_txt,
        test_with_txt,
        ml_backend=args.ml_backend,
        seed=args.seed,
        numeric_features=SEC_HARD_NUMERIC_FEATURES,
        categorical_features=SEC_HARD_CATEGORICAL_FEATURES,
        text_col="desc_clean",
        fit_text_model=True,
    )
    print(f"      Text-Only Neutral (10-K narratives) held-out metrics: {art_full.metrics_text_test}")

    test_with_txt["p_text"] = art_full.p_text_test
    test_with_txt["hard_soft_conflict"] = np.abs(test_with_txt["p_ml"] - test_with_txt["p_text"])
    test_with_txt["hard_soft_signed"] = test_with_txt["p_text"] - test_with_txt["p_ml"]
    test_with_txt["case_id"] = "SEC_" + test_with_txt["adsh"].astype(str)

    # Keep strictly safe anonymized schema (keep cik/adsh/name only in private audit metadata, NOT in prompt text)
    keep_cols = (
        [
            "case_id",
            "adsh",
            "cik_str",
            "source_quarter",
            "filing_year",
            "filing_date",
            "period_date",
            "is_post_cutoff",
            "y_true",
            "y_strict_core",
            "y_broad_with_301",
            "fwd_item103",
            "fwd_item204",
            "fwd_going_concern",
            "fwd_item301",
            "total_assets",
            "desc_clean",
            "desc_prompt_text",
            "desc_word_count",
            "p_ml",
            "p_logreg",
            "p_text",
            "hard_soft_conflict",
            "hard_soft_signed",
            "borderline_stratum",
        ]
        + list(SEC_HARD_NUMERIC_FEATURES)
        + list(SEC_HARD_CATEGORICAL_FEATURES)
    )
    final_test = test_with_txt[keep_cols].reset_index(drop=True)
    full_pool = stratified_sample_cases(
        final_test,
        n_samples=min(args.test_pool_n, len(final_test)),
        seed=args.seed + 20,
        stratify_cols=("y_true", "is_post_cutoff", "borderline_stratum"),
    )
    pilot_250 = stratified_sample_cases(
        full_pool,
        n_samples=min(args.pilot_n, len(full_pool)),
        seed=args.seed + 21,
        stratify_cols=("y_true", "is_post_cutoff", "borderline_stratum"),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = args.out_dir / "sec_edgar_test_pool.jsonl"
    pilot_path = args.out_dir / "sec_edgar_pilot_250.jsonl"
    meta_path = args.out_dir / "sec_edgar_metadata.json"

    save_cases_jsonl(full_pool, pool_path)
    save_cases_jsonl(pilot_250, pilot_path)

    meta = {
        "dataset": "SEC_EDGAR_10K_Corporate_Credit_Deterioration",
        "train_quarters": train_qs,
        "test_quarters": test_qs,
        "horizon_days": args.horizon_days,
        "include_item301_in_target": bool(args.include_item301),
        "universe_rows": int(len(universe)),
        "train_rows": int(len(train_df)),
        "test_rows_total": int(len(test_df)),
        "train_text_rows": int(len(train_with_txt)),
        "full_pool_rows": int(len(full_pool)),
        "pilot_rows": int(len(pilot_250)),
        "full_pool_distress_rate": float(full_pool["y_true"].mean()),
        "pilot_distress_rate": float(pilot_250["y_true"].mean()),
        "full_pool_post_cutoff_share": float(full_pool["is_post_cutoff"].mean()),
        "pilot_post_cutoff_share": float(pilot_250["is_post_cutoff"].mean()),
        "pilot_strata_counts": pilot_250["borderline_stratum"].value_counts().to_dict(),
        "ml_backend_used": art_tab.ml_backend_used,
        "metrics_ml_test_all": art_tab.metrics_ml_test,
        "metrics_logreg_test_all": art_tab.metrics_logreg_test,
        "metrics_text_test_narratives": art_full.metrics_text_test,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[6/6] Saved SEC EDGAR Dataset 2:\n  - {pilot_path}\n  - {pool_path}\n  - {meta_path}")


if __name__ == "__main__":
    main()
