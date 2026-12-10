"""Create exact prefix-nested scale-up splits (pilot_250 pinned at rows 0..249) for zero-waste resume."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_lendingclub import load_cases_jsonl, save_cases_jsonl, stratified_sample_cases


def build_prefix_nested_split(
    pilot_path: Path,
    pool_path: Path,
    out_path: Path,
    target_n: int,
    stratify_cols: tuple[str, ...],
    seed: int = 101,
) -> dict:
    pilot_recs = load_cases_jsonl(pilot_path)
    pool_recs = load_cases_jsonl(pool_path)
    pilot_ids = {r["case_id"] for r in pilot_recs}
    remaining = [r for r in pool_recs if r["case_id"] not in pilot_ids]

    extra_needed = max(0, target_n - len(pilot_recs))
    if extra_needed >= len(remaining):
        extra_df = pd.DataFrame(remaining)
    else:
        extra_df = stratified_sample_cases(
            pd.DataFrame(remaining),
            n_samples=extra_needed,
            seed=seed,
            stratify_cols=stratify_cols,
        )

    combined = pd.concat([pd.DataFrame(pilot_recs), extra_df], ignore_index=True)
    # Guarantee exact prefix invariance with pilot_path
    assert combined["case_id"].iloc[: len(pilot_recs)].tolist() == [r["case_id"] for r in pilot_recs]
    assert combined["case_id"].nunique() == len(combined)

    save_cases_jsonl(combined, out_path)
    return {
        "out_path": str(out_path.name),
        "n_total": int(len(combined)),
        "n_prefix_pilot": int(len(pilot_recs)),
        "default_or_distress_rate": float(combined["y_true"].mean()),
        "strata_counts": combined["borderline_stratum"].value_counts().to_dict(),
    }


def main() -> None:
    proc = ROOT / "data" / "processed"
    lc_stats = build_prefix_nested_split(
        pilot_path=proc / "lendingclub_pilot_250.jsonl",
        pool_path=proc / "lendingclub_test_pool.jsonl",
        out_path=proc / "lendingclub_full_1000.jsonl",
        target_n=1000,
        stratify_cols=("y_true", "borderline_stratum"),
        seed=101,
    )
    sec_stats = build_prefix_nested_split(
        pilot_path=proc / "sec_edgar_pilot_250.jsonl",
        pool_path=proc / "sec_edgar_test_pool.jsonl",
        out_path=proc / "sec_edgar_full_900.jsonl",
        target_n=900,
        stratify_cols=("y_true", "is_post_cutoff", "borderline_stratum"),
        seed=102,
    )
    print("LendingClub 1000:", json.dumps(lc_stats, indent=2))
    print("SEC EDGAR 900:", json.dumps(sec_stats, indent=2))


if __name__ == "__main__":
    main()
