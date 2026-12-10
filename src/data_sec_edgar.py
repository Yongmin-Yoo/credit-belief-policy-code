"""SEC EDGAR 10-K corporate credit deterioration dataset builder (100% free public SEC data).

Combines:
1. Official SEC DERA Financial Statement Data Sets (quarterly bulk XBRL sub.txt + num.txt)
   for exact audited origination-time financial ratios with zero survivorship bias.
2. Official SEC EDGAR Full-Text Search (efts.sec.gov) structured metadata for strictly
   objective 18-month forward credit distress events:
   - Form 8-K Item 1.03 (Bankruptcy or Receivership)
   - Form 8-K Item 2.04 (Debt Default / Covenant Acceleration)
   - Subsequent Form 10-K Going-Concern substantial-doubt qualification
   - Form 8-K Item 3.01 (Exchange Delisting / Listing Non-Compliance, tracked separately)
3. Direct SEC Archives 10-K HTML extraction of Item 1A (Risk Factors) and Item 7 (MD&A)
   credit-relevant excerpts with automated company/ticker/year anonymization.
"""

from __future__ import annotations

import html
import json
import re
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import requests

SEC_USER_AGENT = "YongminYoo MacquarieUniversity Research yooyongmin91@gmail.com"
SEC_HEADERS = {
    "User-Agent": SEC_USER_AGENT,
    "Accept-Encoding": "gzip, deflate",
}

FSDS_URL_TEMPLATE = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{quarter}.zip"
EFTS_URL = "https://efts.sec.gov/LATEST/search-index"

# Canonical XBRL tag priority lists (first non-missing annual value wins)
XBRL_TAG_MAP: Dict[str, Tuple[str, ...]] = {
    "total_assets": ("Assets",),
    "total_liabilities": ("Liabilities",),
    "stockholders_equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "current_assets": ("AssetsCurrent",),
    "current_liabilities": ("LiabilitiesCurrent",),
    "cash": (
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ),
    "long_term_debt": (
        "LongTermDebtNoncurrent",
        "LongTermDebt",
        "LongTermDebtAndCapitalLeaseObligations",
    ),
    "short_term_debt": (
        "DebtCurrent",
        "ShortTermBorrowings",
        "LongTermDebtCurrent",
    ),
    "revenues": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "interest_expense": (
        "InterestExpense",
        "InterestExpenseDebt",
        "InterestAndDebtExpense",
    ),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "retained_earnings": ("RetainedEarningsAccumulatedDeficit",),
}

# Balance-sheet tags have qtrs == 0 (instant); flow tags have qtrs == 4 (annual)
INSTANT_METRICS = frozenset({
    "total_assets",
    "total_liabilities",
    "stockholders_equity",
    "current_assets",
    "current_liabilities",
    "cash",
    "long_term_debt",
    "short_term_debt",
    "retained_earnings",
})

SEC_HARD_NUMERIC_FEATURES: Tuple[str, ...] = (
    "log_assets",
    "leverage",
    "debt_to_assets",
    "current_ratio",
    "cash_to_assets",
    "roa",
    "operating_margin",
    "ocf_to_assets",
    "interest_coverage",
    "retained_earnings_to_assets",
)

SEC_HARD_CATEGORICAL_FEATURES: Tuple[str, ...] = ("sic_2digit",)

CREDIT_KEYWORDS = (
    "liquidity", "debt", "credit facility", "covenant", "borrowing", "refinanc",
    "cash flow", "working capital", "maturity", "interest expense", "leverage",
    "default", "capital resources", "operating loss", "going concern", "solvency",
    "indebtedness", "revolving", "senior notes", "term loan", "impairment",
)

LEGAL_SUFFIXES_RE = re.compile(
    r"\b(inc\.?|incorporated|corp\.?|corporation|co\.?|company|ltd\.?|limited|llc|l\.l\.c\.|"
    r"plc|l\.p\.|lp|holdings?|group|international|technologies|therapeutics|pharmaceuticals|"
    r"biosciences|solutions|enterprises|systems|industries|services|resources|energy|financial)\b",
    flags=re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")
DATE_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)"
    r"\s+\d{1,2},?\s+\d{4}\b",
    flags=re.IGNORECASE,
)
SUBSIDIARY_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9&'.-]{1,20}(?:\s+[A-Z][A-Za-z0-9&'.-]{1,20}){0,3}),?\s+(?:Inc\.|LLC|L\.L\.C\.|Corp\.|Corporation|Ltd\.|Limited|PLC|L\.P\.)",
)
HTML_SCRIPT_STYLE_RE = re.compile(r"<(script|style|ix:header)[^>]*>.*?</\1>", flags=re.DOTALL | re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")


def _sec_get(url: str, params: Optional[Dict[str, object]] = None, timeout: int = 45, min_delay: float = 0.14) -> requests.Response:
    """Rate-limited SEC HTTP GET respecting SEC Fair Access (< 8 req/sec)."""
    time.sleep(min_delay)
    for attempt in range(4):
        try:
            resp = requests.get(url, headers=SEC_HEADERS, params=params, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"SEC request failed after retries: {url}")


def download_fsds_quarter(quarter: str, fsds_dir: Path) -> Path:
    """Download and cache one official SEC DERA Financial Statement Data Set zip."""
    fsds_dir.mkdir(parents=True, exist_ok=True)
    zip_path = fsds_dir / f"{quarter}.zip"
    if zip_path.exists() and zip_path.stat().st_size > 5_000_000:
        return zip_path

    url = FSDS_URL_TEMPLATE.format(quarter=quarter)
    resp = _sec_get(url, timeout=120, min_delay=0.2)
    tmp_path = zip_path.with_suffix(".tmp")
    tmp_path.write_bytes(resp.content)
    tmp_path.replace(zip_path)
    return zip_path


def extract_10k_financials_from_fsds(zip_path: Path) -> pd.DataFrame:
    """Parse sub.txt and num.txt from one DERA zip to extract non-financial 10-K ratios."""
    needed_tags: Set[str] = {tag for tags in XBRL_TAG_MAP.values() for tag in tags}

    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("sub.txt") as f_sub:
            sub = pd.read_csv(
                f_sub,
                sep="\t",
                usecols=["adsh", "cik", "name", "sic", "form", "period", "filed", "instance"],
                dtype={"adsh": str, "cik": str, "name": str, "form": str, "period": str, "filed": str, "instance": str},
                low_memory=False,
            )

        sub["form"] = sub["form"].astype(str).str.strip()
        sub = sub.loc[sub["form"] == "10-K"].copy()
        sub["sic_num"] = pd.to_numeric(sub["sic"], errors="coerce")
        # Exclude financial institutions, REITs, insurance, and blank-check SPACs (SIC 6000-6999)
        sub = sub.loc[sub["sic_num"].notna() & ((sub["sic_num"] < 6000) | (sub["sic_num"] >= 7000))].copy()
        sub["cik_str"] = sub["cik"].astype(str).str.strip().str.zfill(10)
        sub["filed_clean"] = sub["filed"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        sub["period_clean"] = sub["period"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        sub["filed_dt"] = pd.to_datetime(sub["filed_clean"], format="%Y%m%d", errors="coerce")
        sub["period_dt"] = pd.to_datetime(sub["period_clean"], format="%Y%m%d", errors="coerce")
        sub = sub.loc[sub["filed_dt"].notna() & sub["period_dt"].notna()].copy()

        valid_adsh = set(sub["adsh"].tolist())
        adsh_period_map = dict(zip(sub["adsh"], sub["period_clean"]))

        # Stream num.txt in chunks to keep RAM footprint tiny (strictly consolidated firm-level facts)
        chunks: List[pd.DataFrame] = []
        with zf.open("num.txt") as f_num:
            header_cols = pd.read_csv(f_num, sep="\t", nrows=0).columns.tolist()
        use_num_cols = [c for c in ["adsh", "tag", "ddate", "qtrs", "uom", "value", "coreg", "segments"] if c in header_cols]
        with zf.open("num.txt") as f_num:
            reader = pd.read_csv(
                f_num,
                sep="\t",
                usecols=use_num_cols,
                dtype={"adsh": str, "tag": str, "ddate": str, "uom": str, "coreg": str, "segments": str},
                chunksize=250_000,
                low_memory=False,
            )
            for ch in reader:
                seg_ok = ch["segments"].isna() if "segments" in ch.columns else True
                mask = (
                    ch["adsh"].isin(valid_adsh)
                    & ch["tag"].isin(needed_tags)
                    & (ch["uom"] == "USD")
                    & ch["coreg"].isna()
                    & seg_ok
                    & ch["qtrs"].isin([0, 4])
                    & ch["value"].notna()
                )
                filtered = ch.loc[mask, ["adsh", "tag", "ddate", "qtrs", "value"]]
                if len(filtered) > 0:
                    chunks.append(filtered)

    if not chunks:
        return pd.DataFrame()

    num = pd.concat(chunks, ignore_index=True)
    # Keep strictly the current fiscal-year-end reporting period (match ddate to sub.period within +-45 days)
    num["period_target"] = num["adsh"].map(adsh_period_map)
    num["ddate_dt"] = pd.to_datetime(num["ddate"], format="%Y%m%d", errors="coerce")
    num["period_dt"] = pd.to_datetime(num["period_target"], format="%Y%m%d", errors="coerce")
    num["day_gap"] = (num["period_dt"] - num["ddate_dt"]).abs().dt.days
    num = num.loc[num["day_gap"].notna() & (num["day_gap"] <= 45)].copy()
    num = num.sort_values(["adsh", "tag", "qtrs", "day_gap"]).drop_duplicates(subset=["adsh", "tag", "qtrs"])

    # Pivot instant (qtrs=0) and flow (qtrs=4) separately
    inst = num.loc[num["qtrs"] == 0].pivot(index="adsh", columns="tag", values="value")
    flow = num.loc[num["qtrs"] == 4].pivot(index="adsh", columns="tag", values="value")

    feat_df = pd.DataFrame(index=sub["adsh"].values)
    for metric, tag_priority in XBRL_TAG_MAP.items():
        src = inst if metric in INSTANT_METRICS else flow
        series = pd.Series(np.nan, index=feat_df.index, dtype=float)
        for tag in tag_priority:
            if tag in src.columns:
                aligned = src[tag].reindex(feat_df.index)
                series = series.fillna(aligned)
        feat_df[metric] = series

    merged = sub.set_index("adsh").join(feat_df, how="left").reset_index()

    # Accounting identity fallback for Liabilities = Assets - StockholdersEquity
    missing_liab = merged["total_liabilities"].isna() & merged["total_assets"].notna() & merged["stockholders_equity"].notna()
    merged.loc[missing_liab, "total_liabilities"] = (
        merged.loc[missing_liab, "total_assets"] - merged.loc[missing_liab, "stockholders_equity"]
    )

    # Filter to operating companies with substantive scale (>= $25M assets) and positive liabilities
    merged = merged.loc[
        merged["total_assets"].notna()
        & (merged["total_assets"] >= 25_000_000.0)
        & merged["total_liabilities"].notna()
        & (merged["total_liabilities"] > 0.0)
    ].copy()

    assets = merged["total_assets"].astype(float)
    merged["log_assets"] = np.log10(assets)
    merged["leverage"] = (merged["total_liabilities"] / assets).clip(0.0, 3.0)

    total_debt = merged["long_term_debt"].fillna(0.0) + merged["short_term_debt"].fillna(0.0)
    has_any_debt_tag = merged["long_term_debt"].notna() | merged["short_term_debt"].notna()
    merged["debt_to_assets"] = np.where(has_any_debt_tag, (total_debt / assets).clip(0.0, 3.0), np.nan)

    merged["current_ratio"] = np.where(
        merged["current_liabilities"].notna() & (merged["current_liabilities"] > 0),
        (merged["current_assets"] / merged["current_liabilities"]).clip(0.0, 20.0),
        np.nan,
    )
    merged["cash_to_assets"] = (merged["cash"] / assets).clip(0.0, 1.0)
    merged["roa"] = (merged["net_income"] / assets).clip(-2.0, 1.0)
    merged["operating_margin"] = np.where(
        merged["revenues"].notna() & (merged["revenues"] > 1_000_000.0),
        (merged["operating_income"] / merged["revenues"]).clip(-5.0, 1.0),
        np.nan,
    )
    merged["ocf_to_assets"] = (merged["operating_cash_flow"] / assets).clip(-2.0, 1.0)
    merged["interest_coverage"] = np.where(
        merged["interest_expense"].notna() & (merged["interest_expense"] > 0),
        (merged["operating_income"] / merged["interest_expense"]).clip(-20.0, 50.0),
        np.nan,
    )
    merged["retained_earnings_to_assets"] = (merged["retained_earnings"] / assets).clip(-5.0, 1.5)
    merged["sic_2digit"] = (merged["sic_num"].astype(int) // 100).astype(str).str.zfill(2)
    merged["filing_year"] = merged["filed_dt"].dt.year.astype(int)
    merged["filing_date"] = merged["filed_dt"].dt.strftime("%Y-%m-%d")
    merged["period_date"] = merged["period_dt"].dt.strftime("%Y-%m-%d")

    return merged.reset_index(drop=True)


def fetch_efts_events(
    event_name: str,
    forms: str,
    query: str,
    start_year: int,
    end_date_iso: str,
    cache_dir: Path,
    required_item: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Query SEC EFTS in half-year chunks to collect all structured distress filings cleanly."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"efts_{event_name}_{start_year}_{end_date_iso}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    end_dt = datetime.strptime(end_date_iso, "%Y-%m-%d")
    windows: List[Tuple[str, str]] = []
    cur = datetime(start_year, 1, 1)
    while cur <= end_dt:
        nxt = min(end_dt, cur + timedelta(days=180))
        windows.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + timedelta(days=1)

    events: List[Dict[str, str]] = []
    seen: Set[Tuple[str, str, str]] = set()
    page_size = 100

    for w_start, w_end in windows:
        offset = 0
        while True:
            params = {
                "forms": forms,
                "q": query,
                "dateRange": "custom",
                "startdt": w_start,
                "enddt": w_end,
                "from": offset,
                "size": page_size,
            }
            resp = _sec_get(EFTS_URL, params=params, timeout=45, min_delay=0.14)
            payload = resp.json()
            hits = payload.get("hits", {}).get("hits", [])
            total_val = int(payload.get("hits", {}).get("total", {}).get("value", 0))
            if not hits:
                break

            for h in hits:
                src = h.get("_source", {})
                items = [str(x).strip() for x in (src.get("items") or [])]
                if required_item is not None and required_item not in items:
                    continue
                file_date = str(src.get("file_date") or "")[:10]
                adsh = str(src.get("adsh") or "")
                for raw_cik in (src.get("ciks") or []):
                    cik10 = str(raw_cik).strip().zfill(10)
                    key = (cik10, file_date, adsh)
                    if key not in seen and file_date:
                        seen.add(key)
                        events.append({"cik": cik10, "file_date": file_date, "adsh": adsh, "event": event_name})

            offset += len(hits)
            if offset >= min(total_val, 9900):
                break

    cache_path.write_text(json.dumps(events, indent=1), encoding="utf-8")
    return events


def attach_distress_labels(
    filings_df: pd.DataFrame,
    events_by_type: Dict[str, List[Dict[str, str]]],
    horizon_days: int = 548,
    prior_lookback_days: int = 365,
    include_item301_in_target: bool = False,
) -> pd.DataFrame:
    """Attach strictly forward-looking 18-month credit deterioration outcomes and prior flags."""
    df = filings_df.copy()

    # Index event dates per CIK
    cik_dates: Dict[str, Dict[str, List[pd.Timestamp]]] = {}
    for ev_name, rows in events_by_type.items():
        mapping: Dict[str, List[pd.Timestamp]] = {}
        for r in rows:
            dt = pd.to_datetime(r["file_date"], errors="coerce")
            if pd.notna(dt):
                mapping.setdefault(r["cik"], []).append(dt)
        cik_dates[ev_name] = mapping

    for ev_name in events_by_type:
        fwd_flags: List[int] = []
        prior_flags: List[int] = []
        mapping = cik_dates[ev_name]
        for cik, fdt in zip(df["cik_str"], df["filed_dt"]):
            dates = mapping.get(cik, [])
            # Going-concern is reported in annual 10-K: require >= 180d gap so we never match the current 10-K itself
            min_fwd_gap = 180 if ev_name == "going_concern" else 1
            has_fwd = any(min_fwd_gap <= (d - fdt).days <= horizon_days for d in dates)
            has_prior = any(-prior_lookback_days <= (d - fdt).days <= 0 for d in dates)
            fwd_flags.append(1 if has_fwd else 0)
            prior_flags.append(1 if has_prior else 0)
        df[f"fwd_{ev_name}"] = fwd_flags
        df[f"prior_{ev_name}"] = prior_flags

    # Core strict credit deterioration composite: Bankruptcy (1.03) OR Debt Default (2.04) OR New Going-Concern
    strict_y = (
        (df.get("fwd_item103", 0) == 1)
        | (df.get("fwd_item204", 0) == 1)
        | (df.get("fwd_going_concern", 0) == 1)
    )
    if include_item301_in_target:
        strict_y = strict_y | (df.get("fwd_item301", 0) == 1)

    df["y_true"] = strict_y.astype(int)
    df["y_strict_core"] = (
        (df.get("fwd_item103", 0) == 1)
        | (df.get("fwd_item204", 0) == 1)
        | (df.get("fwd_going_concern", 0) == 1)
    ).astype(int)
    df["y_broad_with_301"] = (
        (df["y_strict_core"] == 1) | (df.get("fwd_item301", 0) == 1)
    ).astype(int)

    # Exclude firms already in bankruptcy, debt default, going-concern (and prior 3.01 if included) at t_0
    prior_mask = (
        (df.get("prior_item103", 0) == 1)
        | (df.get("prior_item204", 0) == 1)
        | (df.get("prior_going_concern", 0) == 1)
    )
    if include_item301_in_target:
        prior_mask = prior_mask | (df.get("prior_item301", 0) == 1)
    df["has_prior_distress"] = prior_mask.astype(int)
    return df


def apply_leveraged_underwriting_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Filter strictly ex-ante to fresh non-distressed leveraged/stressed corporate borrowers."""
    fresh = df.loc[df["has_prior_distress"] == 0].copy()
    # Commercial credit underwriting focus: elevated leverage OR low coverage OR negative earnings/OCF
    stressed_mask = (
        (fresh["leverage"] >= 0.60)
        | (fresh["interest_coverage"].notna() & (fresh["interest_coverage"] < 2.5))
        | (fresh["roa"].notna() & (fresh["roa"] < 0.0))
        | (fresh["ocf_to_assets"].notna() & (fresh["ocf_to_assets"] < 0.02))
    )
    return fresh.loc[stressed_mask].reset_index(drop=True)


def strip_html_to_text(raw_html: str) -> str:
    """Convert raw SEC 10-K HTML into clean plain text preserving paragraph boundaries."""
    if not raw_html:
        return ""
    cleaned = HTML_SCRIPT_STYLE_RE.sub(" ", raw_html)
    # Preserve block breaks as newlines for paragraph selection
    cleaned = re.sub(r"</(?:p|div|tr|li|h[1-6]|br)\s*>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = cleaned.replace("\xa0", " ")
    lines = [WS_RE.sub(" ", ln).strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def extract_credit_narrative_from_10k_text(
    plain_text: str,
    max_words: int = 420,
) -> str:
    """Extract credit-relevant Item 1A (Risk Factors) & Item 7 (MD&A) paragraphs from 10-K text."""
    if not plain_text:
        return ""

    # Locate substantive Item 1A and Item 7 sections (skip short Table-of-Contents mentions)
    def _find_section(start_pat: str, end_pat: str) -> str:
        starts = [m.start() for m in re.finditer(start_pat, plain_text, flags=re.IGNORECASE)]
        best = ""
        for pos in starts:
            snippet = plain_text[pos : pos + 120_000]
            end_m = re.search(end_pat, snippet[500:], flags=re.IGNORECASE)
            chunk = snippet[: 500 + end_m.start()] if end_m else snippet[:40_000]
            # Substantive body sections are much longer than TOC entries
            if len(chunk) > len(best) and len(chunk) > 800:
                best = chunk
        return best

    sec_1a = _find_section(r"\bItem\s+1A\.?\s+Risk\s+Factors", r"\bItem\s+(?:1B|1C|2)\.?\s+")
    sec_7 = _find_section(
        r"\bItem\s+7\.?\s+Management(?:'|’)?s\s+Discussion\s+and\s+Analysis",
        r"\bItem\s+(?:7A|8)\.?\s+",
    )

    candidate_paras: List[Tuple[int, str, str]] = []
    for label, sec_txt in (("MD&A", sec_7), ("Risk Factors", sec_1a)):
        if not sec_txt:
            continue
        for para in sec_txt.split("\n"):
            p = para.strip()
            words = p.split()
            if len(words) < 25 or len(words) > 400:
                continue
            low = p.lower()
            # Exclude tabular numeric junk lines
            digit_ratio = sum(ch.isdigit() for ch in p) / max(1, len(p))
            if digit_ratio > 0.20:
                continue
            kw_hits = sum(1 for kw in CREDIT_KEYWORDS if kw in low)
            if kw_hits >= 1:
                candidate_paras.append((kw_hits, label, p))

    # Fallback: scan full text for substantive credit paragraphs if Item headers were non-standard
    if not candidate_paras:
        for para in plain_text.split("\n"):
            p = para.strip()
            words = p.split()
            if 30 <= len(words) <= 400:
                digit_ratio = sum(ch.isdigit() for ch in p) / max(1, len(p))
                if digit_ratio <= 0.18:
                    kw_hits = sum(1 for kw in CREDIT_KEYWORDS if kw in p.lower())
                    if kw_hits >= 2:
                        candidate_paras.append((kw_hits, "Filing Excerpt", p))

    # Select top credit-relevant paragraphs balancing MD&A and Risk Factors up to max_words
    candidate_paras.sort(key=lambda x: (-x[0], -len(x[2])))
    selected: List[str] = []
    seen_prefix: Set[str] = set()
    word_budget = 0
    for _, label, para in candidate_paras:
        pref = para[:80].lower()
        if pref in seen_prefix:
            continue
        words = para.split()
        remaining = max_words - word_budget
        if remaining < 30:
            break
        if len(words) > remaining:
            para = " ".join(words[:remaining]).rstrip(",;:") + "..."
            w_cnt = remaining
        else:
            w_cnt = len(words)
        seen_prefix.add(pref)
        selected.append(f"[{label}] {para}")
        word_budget += w_cnt
        if word_budget >= int(max_words * 0.90):
            break

    return " ".join(selected).strip()


def fetch_cik_ticker_map(cache_dir: Path) -> Dict[str, str]:
    """Download SEC company_tickers.json to map CIK10 -> ticker for stronger anonymization."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "company_tickers.json"
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        try:
            resp = _sec_get("https://www.sec.gov/files/company_tickers.json", timeout=30, min_delay=0.14)
            raw = resp.json()
            cache_path.write_text(json.dumps(raw), encoding="utf-8")
        except Exception:
            return {}
    mapping: Dict[str, str] = {}
    for entry in raw.values():
        cik10 = str(entry.get("cik_str", "")).strip().zfill(10)
        tick = str(entry.get("ticker", "")).strip().upper()
        if cik10 and tick:
            mapping[cik10] = tick
    return mapping


def anonymize_corporate_text(
    text: str,
    company_name: str,
    ticker: Optional[str] = None,
) -> str:
    """Scrub company identifiers, acronyms, subsidiary names, tickers, and calendar dates/years."""
    out = text or ""
    if not out:
        return ""

    # 1. Scrub exact company name, stripped stem, and initialism acronym (e.g., American Axle & Manufacturing -> AAM)
    raw_name = (company_name or "").strip()
    variants: List[str] = []
    if raw_name:
        variants.append(raw_name)
        stem = LEGAL_SUFFIXES_RE.sub("", raw_name)
        stem = re.sub(r"[,./()-]+", " ", stem)
        stem = WS_RE.sub(" ", stem).strip()
        if len(stem) >= 3:
            variants.append(stem)
        parts = [p for p in stem.split() if p not in ("&", "and", "of", "the", "AND", "OF", "THE")]
        if len(parts) >= 2 and len(" ".join(parts[:2])) >= 6:
            variants.append(" ".join(parts[:2]))
        if parts and len(parts[0]) >= 5 and parts[0].lower() not in (
            "american", "united", "national", "global", "first", "pacific", "atlantic", "general", "standard", "advanced"
        ):
            variants.append(parts[0])
        if len(parts) >= 2:
            acronym = "".join(p[0].upper() for p in parts[:4] if p and p[0].isalpha())
            if 2 <= len(acronym) <= 5 and acronym not in ("US", "USA", "SEC", "CEO", "CFO", "EBITDA", "GAAP", "LIBOR", "SOFR", "TERM", "LOAN"):
                out = re.sub(rf"\b{re.escape(acronym)}(?:'s|’s)?\b", "[COMPANY]", out)

    for v in sorted(set(variants), key=len, reverse=True):
        if len(v) >= 3:
            out = re.sub(re.escape(v), "[COMPANY]", out, flags=re.IGNORECASE)

    # 2. Scrub ticker symbol if provided
    if ticker and len(ticker.strip()) >= 2:
        out = re.sub(rf"\b{re.escape(ticker.strip())}\b", "[TICKER]", out)

    # 3. Scrub residual named legal entities/subsidiaries ("XYZ, Inc.", "ABC Operating LLC")
    out = SUBSIDIARY_ENTITY_RE.sub("[COMPANY]", out)

    # 4. Scrub explicit calendar dates FIRST, then standalone 4-digit calendar years
    out = DATE_RE.sub("[FISCAL_DATE]", out)
    out = YEAR_RE.sub("[YEAR]", out)
    out = re.sub(r"(\[COMPANY\]\s*){2,}", "[COMPANY] ", out)
    return WS_RE.sub(" ", out).strip()


def fetch_10k_primary_document_html(
    cik_str: str,
    adsh: str,
    instance_hint: Optional[str],
    html_cache_dir: Path,
) -> Optional[str]:
    """Download primary 10-K HTML document from SEC Archives using filing index JSON."""
    html_cache_dir.mkdir(parents=True, exist_ok=True)
    cached_txt = html_cache_dir / f"{adsh}.txt"
    if cached_txt.exists():
        return cached_txt.read_text(encoding="utf-8", errors="replace")

    cik_int = str(int(cik_str))
    adsh_nodash = adsh.replace("-", "")
    base_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{adsh_nodash}"

    # Resolve primary HTML document from SEC Archives index.json
    candidates: List[str] = []
    if instance_hint:
        # DERA instance often looks like 'abc-20241231_htm.xml'; primary HTML is 'abc-20241231.htm'
        h = str(instance_hint).strip()
        if h.endswith("_htm.xml"):
            candidates.append(h[:-8] + ".htm")
        elif h.endswith(".htm") or h.endswith(".html"):
            candidates.append(h)

    doc_name: Optional[str] = None
    for cand in candidates:
        try:
            resp = _sec_get(f"{base_url}/{cand}", timeout=45, min_delay=0.14)
            if len(resp.text) > 10_000:
                plain = strip_html_to_text(resp.text)
                cached_txt.write_text(plain, encoding="utf-8")
                return plain
        except Exception:
            continue

    # Fallback: query filing directory index.json to pick largest .htm 10-K document
    try:
        idx_resp = _sec_get(f"{base_url}/index.json", timeout=30, min_delay=0.14)
        items = idx_resp.json().get("directory", {}).get("item", [])
        htm_files = [
            it for it in items
            if str(it.get("name", "")).lower().endswith((".htm", ".html"))
            and "index" not in str(it.get("name", "")).lower()
            and not str(it.get("name", "")).lower().startswith("r")
        ]
        htm_files.sort(key=lambda it: int(it.get("size") or 0), reverse=True)
        if htm_files:
            doc_name = str(htm_files[0]["name"])
    except Exception:
        return None

    if not doc_name:
        return None

    try:
        resp = _sec_get(f"{base_url}/{doc_name}", timeout=60, min_delay=0.14)
        plain = strip_html_to_text(resp.text)
        cached_txt.write_text(plain, encoding="utf-8")
        return plain
    except Exception:
        return None
