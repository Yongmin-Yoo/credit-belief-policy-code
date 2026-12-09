"""LendingClub 2007-2011 acquisition, cleaning, leakage scrubbing, and splitting."""

from __future__ import annotations

import html
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

from src.config import (
    BORDERLINE_MARGIN,
    HARD_CATEGORICAL_FEATURES,
    HARD_NUMERIC_FEATURES,
    LEAKAGE_COLUMNS,
    LENDINGCLUB_MIRRORS,
    TAU_BASE,
)

BORROWER_ADDED_RE = re.compile(
    r"Borrower\s+added\s+on\s+\d{1,2}/\d{1,2}/\d{2,4}\s*>\s*",
    flags=re.IGNORECASE,
)
HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")


def download_lendingclub_raw(
    raw_dir: Path,
    mirrors: Sequence[str] = LENDINGCLUB_MIRRORS,
    timeout: int = 60,
) -> Path:
    """Download LoanStats3a.csv (or zipped archive) from public mirrors if absent."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / "LoanStats3a.csv"
    if csv_path.exists() and csv_path.stat().st_size > 1_000_000:
        return csv_path

    last_err: Optional[Exception] = None
    for url in mirrors:
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            content = resp.content
            if url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(content)) as zf:
                    csv_members = [
                        m for m in zf.namelist()
                        if m.lower().endswith(".csv") and not m.startswith("__MACOSX")
                    ]
                    if not csv_members:
                        raise RuntimeError(f"No CSV found inside archive from {url}")
                    with zf.open(csv_members[0]) as src_f:
                        csv_path.write_bytes(src_f.read())
            else:
                if len(content) < 1_000_000:
                    raise RuntimeError(f"Unexpectedly small file ({len(content)} bytes) from {url}")
                csv_path.write_bytes(content)
            return csv_path
        except Exception as exc:  # pragma: no cover - network fallback path
            last_err = exc
            continue

    raise RuntimeError(f"Failed to download LoanStats3a.csv from all mirrors: {last_err}")


def read_loanstats_csv(csv_path: Path) -> pd.DataFrame:
    """Read LoanStats3a.csv handling optional introductory banner row."""
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline()
    skiprows = 1 if ("Notes offered by Prospectus" in first_line or first_line.count(",") < 5) else 0
    df = pd.read_csv(csv_path, skiprows=skiprows, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def clean_borrower_description(raw_text: object) -> str:
    """Clean LendingClub desc field by removing platform timestamps and HTML noise."""
    if raw_text is None or (isinstance(raw_text, float) and np.isnan(raw_text)):
        return ""
    text = str(raw_text)
    text = html.unescape(text)
    text = BORROWER_ADDED_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def _parse_emp_length(val: object) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip().lower()
    if s in ("", "n/a", "nan", "none"):
        return np.nan
    if "<" in s:
        return 0.5
    m = re.search(r"(\d+)", s)
    return float(m.group(1)) if m else np.nan


def _parse_percent(val: object) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip().replace("%", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def _parse_term_months(val: object) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    m = re.search(r"(\d+)", str(val))
    return float(m.group(1)) if m else np.nan


def _parse_month_year(series: pd.Series) -> pd.Series:
    """Parse LendingClub month-year strings such as 'Dec-2011' or 'Dec-11'."""
    parsed = pd.to_datetime(series, format="%b-%Y", errors="coerce")
    missing = parsed.isna() & series.notna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(series.loc[missing], format="%b-%y", errors="coerce")
    still_missing = parsed.isna() & series.notna()
    if still_missing.any():
        parsed.loc[still_missing] = pd.to_datetime(series.loc[still_missing], errors="coerce")
    return parsed


def preprocess_lendingclub(
    raw_df: pd.DataFrame,
    min_desc_words: int = 30,
    max_desc_chars: int = 1200,
) -> pd.DataFrame:
    """Filter finalized 2007-2011 loans, scrub leakage columns, and engineer hard/soft fields."""
    df = raw_df.copy()

    if "loan_status" not in df.columns:
        raise ValueError("Missing required column 'loan_status'")

    # Keep strictly finalized non-policy-exception outcomes
    status_norm = df["loan_status"].astype(str).str.strip()
    valid_mask = status_norm.isin(["Fully Paid", "Charged Off"])
    df = df.loc[valid_mask].copy()
    df["y_true"] = (status_norm.loc[valid_mask] == "Charged Off").astype(int)

    # Parse issue date and earliest credit line
    df["issue_dt"] = _parse_month_year(df["issue_d"])
    df = df.loc[df["issue_dt"].notna()].copy()
    df["issue_year"] = df["issue_dt"].dt.year.astype(int)

    if "earliest_cr_line" in df.columns:
        earliest_dt = _parse_month_year(df["earliest_cr_line"])
        credit_hist = (df["issue_dt"] - earliest_dt).dt.days / 365.25
        # Guard against century parsing wrap (e.g., 1968 parsed as 2068)
        credit_hist = credit_hist.where(credit_hist >= 0, credit_hist + 100.0)
        df["credit_history_years"] = credit_hist.clip(lower=0.0, upper=70.0)
    else:
        df["credit_history_years"] = np.nan

    # Engineer clean origination-time hard numeric features
    df["loan_amnt"] = pd.to_numeric(df.get("loan_amnt"), errors="coerce")
    df["term_months"] = df.get("term", pd.Series(index=df.index, dtype=object)).map(_parse_term_months)
    df["annual_inc"] = pd.to_numeric(df.get("annual_inc"), errors="coerce")
    df["dti"] = pd.to_numeric(df.get("dti"), errors="coerce")
    df["emp_length_years"] = df.get("emp_length", pd.Series(index=df.index, dtype=object)).map(_parse_emp_length)

    if "fico_range_low" in df.columns and "fico_range_high" in df.columns:
        f_low = pd.to_numeric(df["fico_range_low"], errors="coerce")
        f_high = pd.to_numeric(df["fico_range_high"], errors="coerce")
        df["fico_mid"] = 0.5 * (f_low + f_high)
    else:
        df["fico_mid"] = np.nan

    for col in ("delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "total_acc"):
        df[col] = pd.to_numeric(df.get(col), errors="coerce")

    df["revol_util_num"] = df.get("revol_util", pd.Series(index=df.index, dtype=object)).map(_parse_percent)

    # Clean origination-time categoricals
    for col in HARD_CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna("UNKNOWN").astype(str).str.strip().replace("", "UNKNOWN")
        else:
            df[col] = "UNKNOWN"

    # Clean borrower soft text
    raw_desc = df["desc"] if "desc" in df.columns else pd.Series("", index=df.index)
    df["desc_clean"] = raw_desc.map(clean_borrower_description)
    df["desc_word_count"] = df["desc_clean"].map(lambda s: len(s.split()) if s else 0)
    df["desc_prompt_text"] = df["desc_clean"].map(
        lambda s: s if len(s) <= max_desc_chars else (s[:max_desc_chars].rsplit(" ", 1)[0] + "...")
    )

    # Keep loans with substantive narratives and non-missing core financials
    core_required = ["loan_amnt", "term_months", "annual_inc", "dti"]
    keep_mask = (df["desc_word_count"] >= min_desc_words) & df[core_required].notna().all(axis=1)
    df = df.loc[keep_mask].copy()

    # Create deterministic case_id (preserving original loan id if present)
    if "id" in df.columns and df["id"].notna().all():
        df["case_id"] = "LC_" + df["id"].astype(str).str.strip()
    else:
        df = df.reset_index(drop=True)
        df["case_id"] = [f"LC_{yr}_{idx:06d}" for idx, yr in enumerate(df["issue_year"])]

    # Retain only safe columns (strictly excluding all platform pricing/post-origination leakage columns)
    keep_cols = (
        ["case_id", "issue_year", "issue_dt", "y_true", "desc_clean", "desc_prompt_text", "desc_word_count"]
        + list(HARD_NUMERIC_FEATURES)
        + list(HARD_CATEGORICAL_FEATURES)
    )
    # Deduplicate while asserting zero leakage columns
    leaked = set(keep_cols).intersection(set(LEAKAGE_COLUMNS))
    if leaked:
        raise AssertionError(f"Leakage columns detected in processed schema: {leaked}")

    # Preserve issue_dt as ISO string for serialization cleanliness
    df["issue_date"] = df["issue_dt"].dt.strftime("%Y-%m-%d")
    final_cols = [c for c in keep_cols if c != "issue_dt"] + ["issue_date"]
    df = df[final_cols].drop_duplicates(subset=["case_id"]).reset_index(drop=True)
    return df


def assign_borderline_stratum(
    p_ml: np.ndarray,
    tau: float = TAU_BASE,
    margin: float = BORDERLINE_MARGIN,
) -> np.ndarray:
    """Ex-ante stratification based strictly on out-of-time ML-Anchor probabilities."""
    p = np.asarray(p_ml, dtype=float)
    strata = np.where(
        p < (tau - margin),
        "clear_approve",
        np.where(p > (tau + margin), "clear_hold", "borderline"),
    )
    return strata


def temporal_split_lendingclub(
    df: pd.DataFrame,
    train_max_year: int = 2010,
    test_min_year: int = 2011,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Strict out-of-time split (default: 2007-2010 train/cal, 2011 held-out test)."""
    train_df = df.loc[df["issue_year"] <= train_max_year].copy().reset_index(drop=True)
    test_df = df.loc[df["issue_year"] >= test_min_year].copy().reset_index(drop=True)
    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError(
            f"Empty temporal split: train={len(train_df)} (<= {train_max_year}), "
            f"test={len(test_df)} (>= {test_min_year})"
        )
    return train_df, test_df


def stratified_sample_cases(
    df: pd.DataFrame,
    n_samples: int,
    seed: int = 42,
    stratify_cols: Sequence[str] = ("y_true", "borderline_stratum"),
) -> pd.DataFrame:
    """Deterministically sample cases preserving natural joint distribution of outcome and stratum."""
    if n_samples >= len(df):
        return df.copy().reset_index(drop=True)

    rng = np.random.default_rng(seed)
    work = df.copy()
    work["_strat_key"] = work[list(stratify_cols)].astype(str).agg("|".join, axis=1)

    counts = work["_strat_key"].value_counts()
    raw_alloc = counts / counts.sum() * n_samples
    alloc = np.floor(raw_alloc).astype(int)

    # Guarantee at least 1 sample per non-empty stratum when feasible
    for key in counts.index:
        if alloc[key] == 0 and counts[key] > 0:
            alloc[key] = 1

    # Adjust total to match n_samples exactly via largest-remainder / trimming
    diff = n_samples - int(alloc.sum())
    if diff > 0:
        remainders = (raw_alloc - np.floor(raw_alloc)).sort_values(ascending=False)
        for key in remainders.index:
            if diff == 0:
                break
            if alloc[key] < counts[key]:
                alloc[key] += 1
                diff -= 1
    elif diff < 0:
        over = alloc.sort_values(ascending=False)
        for key in over.index:
            if diff == 0:
                break
            if alloc[key] > 1:
                alloc[key] -= 1
                diff += 1

    sampled_parts: List[pd.DataFrame] = []
    for key in sorted(counts.index):
        k = int(alloc[key])
        if k <= 0:
            continue
        group = work.loc[work["_strat_key"] == key]
        chosen_idx = rng.choice(group.index.to_numpy(), size=k, replace=False)
        sampled_parts.append(work.loc[chosen_idx])

    out = pd.concat(sampled_parts, axis=0).drop(columns=["_strat_key"])
    # Deterministic shuffle so pilot order mixes strata naturally
    perm = rng.permutation(len(out))
    return out.iloc[perm].reset_index(drop=True)


def save_cases_jsonl(df: pd.DataFrame, out_path: Path) -> None:
    """Export processed case records as clean JSONL without rounding intermediate floats."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for record in df.to_dict(orient="records"):
            clean_rec: Dict[str, object] = {}
            for k, v in record.items():
                if isinstance(v, (np.floating, float)) and np.isnan(v):
                    clean_rec[k] = None
                elif isinstance(v, np.integer):
                    clean_rec[k] = int(v)
                elif isinstance(v, np.floating):
                    clean_rec[k] = float(v)
                else:
                    clean_rec[k] = v
            f.write(json.dumps(clean_rec, ensure_ascii=False) + "\n")


def load_cases_jsonl(path: Path) -> List[Dict[str, object]]:
    """Load case JSONL into a list of dicts."""
    records: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
