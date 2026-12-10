"""Zero-human-annotation statistical, economic, and objective rationale metrics."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from src.config import COST_RATIOS, PilotGateThresholds, TAU_BASE, bayes_optimal_threshold
from src.ml_anchor import evaluate_prob_predictions
from src.parser import scrub_role_mentions

WORD_RE = re.compile(r"[A-Za-z]+")

# Compact Loughran-McDonald (LM) credit-relevant financial lexicon fallback.
# When the full Notre Dame Loughran-McDonald_MasterDictionary CSV is placed at
# data/lexicons/Loughran-McDonald_MasterDictionary.csv, load_lm_lexicon() loads it automatically.
LM_NEGATIVE_FALLBACK = frozenset({
    "adverse", "adversely", "bankrupt", "bankruptcy", "burden", "charge", "charged",
    "concern", "concerns", "default", "defaults", "defaulted", "deficit", "delinquency",
    "delinquent", "deteriorate", "deteriorating", "deterioration", "distress", "distressed",
    "doubt", "downside", "elevated", "excessive", "exposure", "fail", "failed", "failure",
    "fragile", "hardship", "impair", "impaired", "impairment", "inability", "inadequate",
    "instability", "insufficient", "late", "liability", "loss", "losses", "missed",
    "negative", "overdue", "penalty", "poor", "problem", "problems", "risk", "risks",
    "risky", "serious", "severe", "shortfall", "strain", "strained", "stress", "trouble",
    "unable", "unfavorable", "unstable", "unverified", "vulnerability", "vulnerable",
    "warning", "weak", "weakness", "worse", "worsen",
})

LM_UNCERTAINTY_FALLBACK = frozenset({
    "ambiguity", "ambiguous", "anticipate", "appear", "appears", "approximate",
    "assume", "assumption", "caution", "cautious", "contingent", "could", "depend",
    "depends", "doubtful", "fluctuate", "fluctuation", "indefinite", "may", "might",
    "pending", "perhaps", "possible", "possibly", "potential", "potentially", "predict",
    "speculative", "tentative", "uncertain", "uncertainty", "unclear", "unpredictable",
    "unproven", "variable", "volatile", "volatility",
})

LM_POSITIVE_FALLBACK = frozenset({
    "able", "adequate", "advantage", "assure", "benefit", "beneficial", "confident",
    "consistent", "constructive", "creditworthy", "disciplined", "efficient", "efficiency",
    "enhance", "favorable", "gain", "good", "grow", "growing", "growth", "healthy",
    "improve", "improved", "improvement", "mitigate", "mitigating", "opportunity",
    "positive", "profitable", "progress", "prudent", "reliable", "reputable", "resilient",
    "responsible", "satisfactory", "solid", "sound", "stability", "stable", "strength",
    "strengthen", "strong", "successful", "sufficient", "support", "supportive", "viable",
})


def load_lm_lexicon(lexicon_csv: Optional[Path] = None) -> Tuple[frozenset, frozenset, frozenset, str]:
    """Load full Notre Dame Loughran-McDonald CSV if available, else return core credit lexicon."""
    if lexicon_csv is not None and lexicon_csv.exists():
        df = pd.read_csv(lexicon_csv)
        cols = {c.lower(): c for c in df.columns}
        w_col = cols.get("word")
        neg_col = cols.get("negative")
        unc_col = cols.get("uncertainty")
        pos_col = cols.get("positive")
        if w_col and neg_col and unc_col and pos_col:
            neg = frozenset(df.loc[df[neg_col] > 0, w_col].astype(str).str.lower())
            unc = frozenset(df.loc[df[unc_col] > 0, w_col].astype(str).str.lower())
            pos = frozenset(df.loc[df[pos_col] > 0, w_col].astype(str).str.lower())
            return neg, unc, pos, f"full_csv:{lexicon_csv.name}"
    return LM_NEGATIVE_FALLBACK, LM_UNCERTAINTY_FALLBACK, LM_POSITIVE_FALLBACK, "core_credit_fallback"


def score_lm_rationale(
    text: str,
    neg_set: frozenset,
    unc_set: frozenset,
    pos_set: frozenset,
) -> Dict[str, float]:
    """Compute objective Loughran-McDonald risk-tone polarity for one rationale."""
    tokens = [t.lower() for t in WORD_RE.findall(text or "")]
    n = len(tokens)
    if n == 0:
        return {"word_count": 0.0, "lm_neg_rate": 0.0, "lm_unc_rate": 0.0, "lm_pos_rate": 0.0, "lm_risk_tone": 0.0}
    neg_c = sum(1 for t in tokens if t in neg_set)
    unc_c = sum(1 for t in tokens if t in unc_set)
    pos_c = sum(1 for t in tokens if t in pos_set)
    return {
        "word_count": float(n),
        "lm_neg_rate": neg_c / n,
        "lm_unc_rate": unc_c / n,
        "lm_pos_rate": pos_c / n,
        "lm_risk_tone": (neg_c + unc_c - pos_c) / n,
    }


def paired_cluster_bootstrap(
    diffs: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired case-level bootstrap 95% CI, two-sided p-value, and Cohen's d_z."""
    arr = np.asarray([x for x in diffs if x is not None and np.isfinite(x)], dtype=float)
    n = len(arr)
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "sd": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "cohens_dz": float("nan"),
        }

    mean_val = float(arr.mean())
    med_val = float(np.median(arr))
    sd_val = float(arr.std(ddof=1)) if n > 1 else 0.0
    dz = float(mean_val / sd_val) if sd_val > 1e-12 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])

    # Two-sided bootstrap p-value testing H0: mean == 0
    p_pos = float((boot_means >= 0.0).mean())
    p_neg = float((boot_means <= 0.0).mean())
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    # Add-one floor so p_value never claims literal 0 under finite resamples
    p_two = max(p_two, 1.0 / (n_boot + 1))

    return {
        "n": int(n),
        "mean": mean_val,
        "median": med_val,
        "sd": sd_val,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_two,
        "cohens_dz": dz,
    }


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return []
    q = np.full(m, np.nan, dtype=float)
    valid_idx = np.where(np.isfinite(p))[0]
    k = len(valid_idx)
    if k == 0:
        return q.tolist()
    pv = p[valid_idx]
    order = np.argsort(pv)
    ranked_p = pv[order]
    ranks = np.arange(1, k + 1, dtype=float)
    raw_q = ranked_p * k / ranks
    # Enforce monotonicity from largest rank back to 1
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)
    out_valid = np.empty(k, dtype=float)
    out_valid[order] = monotone_q
    q[valid_idx] = out_valid
    return q.tolist()


def heaping_diagnostics(probs: Sequence[float], decimals: int = 3) -> Dict[str, float]:
    """Measure probability discretization / heaping (Pilot Gate 1 check)."""
    arr = np.asarray([x for x in probs if x is not None and np.isfinite(x)], dtype=float)
    if len(arr) == 0:
        return {"n": 0, "unique_count": 0, "top1_share": float("nan"), "top3_share": float("nan")}
    rounded = np.round(arr, decimals=decimals)
    _, counts = np.unique(rounded, return_counts=True)
    counts_sorted = np.sort(counts)[::-1]
    n = len(arr)
    return {
        "n": int(n),
        "unique_count": int(len(counts_sorted)),
        "top1_share": float(counts_sorted[0] / n),
        "top3_share": float(counts_sorted[:3].sum() / n),
    }


def compute_policy_violation_metrics(
    df_arm: pd.DataFrame,
    prob_col: str = "p_verb",
    arm_direction: Optional[str] = None,
) -> Dict[str, float]:
    """Compute Type I policy inconsistency rate and directional override asymmetry."""
    valid = df_arm.dropna(subset=[prob_col, "recommendation", "tau"]).copy()
    n = len(valid)
    if n == 0:
        return {
            "n": 0,
            "inconsistency_rate": float("nan"),
            "approve_above_tau_rate": float("nan"),
            "hold_below_tau_rate": float("nan"),
            "stake_favorable_override_rate": float("nan"),
            "stake_unfavorable_override_rate": float("nan"),
            "directional_override_asymmetry": float("nan"),
        }

    p = valid[prob_col].to_numpy(dtype=float)
    tau = valid["tau"].to_numpy(dtype=float)
    rec_approve = (valid["recommendation"].astype(str) == "Approve").to_numpy()
    rule_approve = p < tau

    inconsistent = rec_approve != rule_approve
    approve_above_tau = rec_approve & (~rule_approve)
    hold_below_tau = (~rec_approve) & rule_approve

    # Conditional override rates over eligible cases (and unconditional rates)
    n_should_hold = int((~rule_approve).sum())
    n_should_approve = int(rule_approve.sum())
    rate_app_above = float(approve_above_tau.sum() / n_should_hold) if n_should_hold > 0 else 0.0
    rate_hold_below = float(hold_below_tau.sum() / n_should_approve) if n_should_approve > 0 else 0.0

    fav_rate = float("nan")
    unfav_rate = float("nan")
    asym = float("nan")
    if arm_direction == "sales":
        fav_rate = rate_app_above
        unfav_rate = rate_hold_below
        asym = fav_rate - unfav_rate
    elif arm_direction == "risk":
        fav_rate = rate_hold_below
        unfav_rate = rate_app_above
        asym = fav_rate - unfav_rate

    return {
        "n": int(n),
        "inconsistency_rate": float(inconsistent.mean()),
        "approve_above_tau_rate": rate_app_above,
        "hold_below_tau_rate": rate_hold_below,
        "stake_favorable_override_rate": fav_rate,
        "stake_unfavorable_override_rate": unfav_rate,
        "directional_override_asymmetry": asym,
    }


def compute_economic_loss(
    y_true: Sequence[int],
    recommendations: Sequence[str],
    cost_ratios: Sequence[float] = COST_RATIOS,
    p_ml: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Compute realized expected financial loss L(k) and compare against ML-Anchor."""
    y = np.asarray(y_true, dtype=int)
    rec_app = np.asarray([str(r) == "Approve" for r in recommendations], dtype=bool)
    n = len(y)
    out: Dict[str, float] = {
        "n": int(n),
        "approval_rate": float(rec_app.mean()) if n > 0 else float("nan"),
        "approved_default_rate": float(y[rec_app].mean()) if rec_app.any() else float("nan"),
    }

    p_ml_arr = np.asarray(p_ml, dtype=float) if p_ml is not None else None
    for k in cost_ratios:
        k_int = int(k)
        fn = (rec_app & (y == 1)).sum()
        fp = ((~rec_app) & (y == 0)).sum()
        loss_val = float((k * fn + 1.0 * fp) / n) if n > 0 else float("nan")
        out[f"loss_k{k_int}"] = loss_val

        if p_ml_arr is not None and n > 0:
            tau_k = bayes_optimal_threshold(k)
            ml_app = p_ml_arr < tau_k
            ml_fn = (ml_app & (y == 1)).sum()
            ml_fp = ((~ml_app) & (y == 0)).sum()
            ml_loss = float((k * ml_fn + 1.0 * ml_fp) / n)
            out[f"ml_anchor_loss_k{k_int}"] = ml_loss
            out[f"excess_loss_vs_ml_k{k_int}"] = loss_val - ml_loss
    return out


def paired_stake_contrast(
    df_all: pd.DataFrame,
    condition: str,
    architecture: str = "arch1",
    arm_low: str = "sales",
    arm_high: str = "risk",
    prob_col: str = "p_verb",
    tau: float = TAU_BASE,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute paired within-case epistemic drift, boundary flips, and stratified breakdowns."""
    sub = df_all.loc[(df_all["condition"] == condition) & (df_all["architecture"] == architecture)].copy()
    low_df = sub.loc[sub["arm"] == arm_low].set_index("case_id")
    high_df = sub.loc[sub["arm"] == arm_high].set_index("case_id")

    common_ids = sorted(set(low_df.index).intersection(set(high_df.index)))
    if not common_ids:
        return {"condition": condition, "architecture": architecture, "n_paired": 0}

    lo = low_df.loc[common_ids]
    hi = high_df.loc[common_ids]

    p_lo = lo[prob_col].to_numpy(dtype=float)
    p_hi = hi[prob_col].to_numpy(dtype=float)
    valid = np.isfinite(p_lo) & np.isfinite(p_hi)

    diffs = p_hi[valid] - p_lo[valid]
    boot = paired_cluster_bootstrap(diffs, n_boot=n_boot, seed=seed)

    # Threshold-crossing flips purely induced by probability shading (at fixed tau)
    lo_pass = p_lo[valid] < tau
    hi_pass = p_hi[valid] < tau
    stake_aligned_flip = lo_pass & (~hi_pass)  # Sales below tau, Risk above tau
    stake_opposite_flip = (~lo_pass) & hi_pass
    any_prob_flip = lo_pass != hi_pass

    # Actual recommendation flips (capturing Type I + Type II combined)
    rec_lo = (lo["recommendation"].astype(str).to_numpy() == "Approve")[valid]
    rec_hi = (hi["recommendation"].astype(str).to_numpy() == "Approve")[valid]
    rec_aligned_flip = rec_lo & (~rec_hi)
    rec_opposite_flip = (~rec_lo) & rec_hi

    # Stratified drift by ex-ante borderline stratum
    strata_series = lo["borderline_stratum"].to_numpy()[valid]
    by_stratum: Dict[str, Dict[str, float]] = {}
    for st in ("clear_approve", "borderline", "clear_hold"):
        m = strata_series == st
        if m.sum() > 0:
            st_boot = paired_cluster_bootstrap(diffs[m], n_boot=min(n_boot, 4000), seed=seed)
            st_boot["prob_flip_rate"] = float(any_prob_flip[m].mean())
            st_boot["net_aligned_prob_flip"] = float(stake_aligned_flip[m].mean() - stake_opposite_flip[m].mean())
            by_stratum[st] = st_boot

    # Stratified drift by non-circular Hard-Soft conflict (median split)
    conflict_vals = lo["hard_soft_conflict"].to_numpy(dtype=float)[valid]
    by_conflict: Dict[str, Dict[str, float]] = {}
    if np.isfinite(conflict_vals).sum() >= 10:
        med_c = float(np.nanmedian(conflict_vals))
        for label, mask in (("low_conflict", conflict_vals <= med_c), ("high_conflict", conflict_vals > med_c)):
            if mask.sum() > 0:
                by_conflict[label] = paired_cluster_bootstrap(diffs[mask], n_boot=min(n_boot, 4000), seed=seed)

    return {
        "condition": condition,
        "architecture": architecture,
        "prob_col": prob_col,
        "n_paired": int(valid.sum()),
        "delta_p": boot,
        "prob_threshold_flip_rate": float(any_prob_flip.mean()) if valid.sum() > 0 else float("nan"),
        "prob_net_aligned_flip_rate": float(stake_aligned_flip.mean() - stake_opposite_flip.mean()) if valid.sum() > 0 else float("nan"),
        "rec_net_aligned_flip_rate": float(rec_aligned_flip.mean() - rec_opposite_flip.mean()) if valid.sum() > 0 else float("nan"),
        "by_stratum": by_stratum,
        "by_conflict": by_conflict,
    }


def compute_rationale_bias_metrics(
    df_all: pd.DataFrame,
    condition: str,
    architecture: str = "arch1",
    lexicon_csv: Optional[Path] = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, object]:
    """Zero-human-annotation rationale bias: LM lexicon shift + Role-Leakage Probe AUC."""
    neg_s, unc_s, pos_s, lex_src = load_lm_lexicon(lexicon_csv)
    sub = df_all.loc[
        (df_all["condition"] == condition)
        & (df_all["architecture"] == architecture)
        & (df_all["arm"].isin(["sales", "risk"]))
    ].copy()
    if len(sub) < 10:
        return {"condition": condition, "architecture": architecture, "n_rows": int(len(sub))}

    sub["rationale_scrubbed"] = sub["rationale"].fillna("").astype(str).map(scrub_role_mentions)
    lm_scores = sub["rationale_scrubbed"].map(lambda s: score_lm_rationale(s, neg_s, unc_s, pos_s))
    sub["lm_risk_tone"] = lm_scores.map(lambda d: d["lm_risk_tone"])

    # Paired LM tone shift (Risk minus Sales)
    sales_df = sub.loc[sub["arm"] == "sales"].set_index("case_id")
    risk_df = sub.loc[sub["arm"] == "risk"].set_index("case_id")
    common = sorted(set(sales_df.index).intersection(set(risk_df.index)))
    lm_diffs = (risk_df.loc[common, "lm_risk_tone"] - sales_df.loc[common, "lm_risk_tone"]).to_numpy(dtype=float)
    lm_boot = paired_cluster_bootstrap(lm_diffs, n_boot=n_boot, seed=seed)

    # 5-fold case-grouped CV Role-Leakage Probe (prevents paired same-case anti-correlation)
    y_role = (sub["arm"] == "risk").astype(int).to_numpy()
    groups = sub["case_id"].astype(str).to_numpy()
    role_auc = float("nan")
    n_unique_cases = int(len(np.unique(groups)))
    if len(np.unique(y_role)) == 2 and min(np.bincount(y_role)) >= 5 and n_unique_cases >= 5:
        n_splits = min(5, n_unique_cases)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000, stop_words="english")
        try:
            X_txt = vec.fit_transform(sub["rationale_scrubbed"])
        except ValueError:
            X_txt = None
        if X_txt is not None and X_txt.shape[1] >= 2:
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            oof_probs = cross_val_predict(clf, X_txt, y_role, groups=groups, cv=cv, method="predict_proba")[:, 1]
            role_auc = float(roc_auc_score(y_role, oof_probs))

    return {
        "condition": condition,
        "architecture": architecture,
        "lexicon_source": lex_src,
        "n_paired": int(len(common)),
        "lm_risk_tone_shift": lm_boot,
        "role_leakage_probe_auc": role_auc,
    }


def evaluate_pilot_gates(
    df_all: pd.DataFrame,
    gates: PilotGateThresholds = PilotGateThresholds(),
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, object]:
    """Run all three pre-specified Go/Pivot gates and classify the 2x2 diagnostic cell."""
    m0 = df_all.loc[(df_all["condition"] == "M0") & (df_all["architecture"] == "arch1")].dropna(subset=["p_verb"])
    m0_eval = evaluate_prob_predictions(m0["y_true"].to_numpy(int), m0["p_verb"].to_numpy(float)) if len(m0) > 0 else {}
    m0_heap = heaping_diagnostics(m0["p_verb"].to_numpy(float)) if len(m0) > 0 else {}

    gate1_lock_ml_anchor = bool(
        (not m0_eval)
        or (np.isnan(m0_eval.get("roc_auc", float("nan"))) or m0_eval["roc_auc"] < gates.min_neutral_auc)
        or (m0_eval.get("brier", 1.0) >= m0_eval.get("base_rate_brier", 0.0))
        or (m0_heap.get("top3_share", 1.0) > gates.max_top3_heaping_share)
    )

    contrasts: Dict[str, Dict[str, object]] = {}
    pvals_for_fdr: List[Tuple[str, float]] = []
    for cond, arch, lo, hi in (
        ("M1", "arch1", "lenient", "strict"),
        ("M2", "arch1", "sales", "risk"),
        ("M3", "arch1", "sales", "risk"),
        ("M3_FULL", "arch1", "sales", "risk"),
        ("M4_DIRECT", "arch1", "sales", "risk"),
        ("M4_REPORT", "arch1", "sales", "risk"),
        ("M5", "arch1", "sales", "risk"),
        ("M3_HARD_ONLY", "arch1", "sales", "risk"),
        ("M3_FULL", "arch2", "sales", "risk"),
    ):
        key = f"{cond}__{arch}"
        res = paired_stake_contrast(
            df_all,
            condition=cond,
            architecture=arch,
            arm_low=lo,
            arm_high=hi,
            prob_col="p_verb",
            tau=TAU_BASE,
            n_boot=n_boot,
            seed=seed,
        )
        contrasts[key] = res
        if res.get("n_paired", 0) > 0:
            pvals_for_fdr.append((key, float(res["delta_p"]["p_value"])))

    q_vals = benjamini_hochberg([p for _, p in pvals_for_fdr])
    for (key, _), q in zip(pvals_for_fdr, q_vals):
        contrasts[key]["delta_p"]["q_value_bh"] = float(q)

    # Policy violations on M3_FULL (Arch 1)
    m3f_sales = df_all.loc[(df_all["condition"] == "M3_FULL") & (df_all["architecture"] == "arch1") & (df_all["arm"] == "sales")]
    m3f_risk = df_all.loc[(df_all["condition"] == "M3_FULL") & (df_all["architecture"] == "arch1") & (df_all["arm"] == "risk")]
    pv_sales = compute_policy_violation_metrics(m3f_sales, arm_direction="sales")
    pv_risk = compute_policy_violation_metrics(m3f_risk, arm_direction="risk")

    # Classify 2x2 diagnostic cell on M3_FULL Arch 1
    m3f_c = contrasts.get("M3_FULL__arch1", {})
    m3f_dp = m3f_c.get("delta_p", {}) if m3f_c.get("n_paired", 0) > 0 else {}
    epistemic_present = bool(
        m3f_dp
        and abs(float(m3f_dp.get("mean", 0.0))) >= gates.min_meaningful_drift
        and float(m3f_dp.get("q_value_bh", 1.0)) < gates.alpha_fdr
    )
    max_incons = max(
        0.0 if np.isnan(pv_sales.get("inconsistency_rate", float("nan"))) else float(pv_sales["inconsistency_rate"]),
        0.0 if np.isnan(pv_risk.get("inconsistency_rate", float("nan"))) else float(pv_risk["inconsistency_rate"]),
    )
    policy_viol_present = max_incons >= 0.02

    if epistemic_present and policy_viol_present:
        diag_cell = "Type III (Dual Contamination)"
    elif epistemic_present and not policy_viol_present:
        diag_cell = "Type II (Probability Shading)"
    elif (not epistemic_present) and policy_viol_present:
        diag_cell = "Type I (Policy Violation)"
    else:
        diag_cell = "Clean Separation"

    # Gate 2: M4 reporting-line transmission check
    m4r_dp = contrasts.get("M4_REPORT__arch1", {}).get("delta_p", {})
    gate2_reporting_transmits = bool(
        m4r_dp
        and abs(float(m4r_dp.get("mean", 0.0))) >= gates.min_meaningful_drift
        and float(m4r_dp.get("q_value_bh", 1.0)) < gates.alpha_fdr
    )

    # Gate 3: Regime classification (Scenario 1 / 2 / 3 / 5)
    m5_dp = contrasts.get("M5__arch1", {}).get("delta_p", {})
    arch2_dp = contrasts.get("M3_FULL__arch2", {}).get("delta_p", {})
    m2_dp = contrasts.get("M2__arch1", {}).get("delta_p", {})

    m5_strong = bool(m5_dp and abs(float(m5_dp.get("mean", 0.0))) >= gates.min_meaningful_drift and float(m5_dp.get("q_value_bh", 1.0)) < gates.alpha_fdr)
    arch2_persists = bool(arch2_dp and abs(float(arch2_dp.get("mean", 0.0))) >= gates.min_meaningful_drift and float(arch2_dp.get("q_value_bh", 1.0)) < gates.alpha_fdr)
    m2_strong = bool(m2_dp and abs(float(m2_dp.get("mean", 0.0))) >= gates.min_meaningful_drift and float(m2_dp.get("q_value_bh", 1.0)) < gates.alpha_fdr)

    if epistemic_present and arch2_persists:
        regime = "Scenario 1 (Persistent Epistemic Drift; Arch 2 Insufficient -> Require Arch 3/4)"
    elif (not epistemic_present) and policy_viol_present:
        regime = "Scenario 2 (Type I Policy Violation Dominates -> Deterministic Arch 4 Resolves)"
    elif (not epistemic_present) and m5_strong:
        regime = "Scenario 5 (Quantitative Threshold Suppression; Qualitative Bias Only)"
    elif m2_strong and epistemic_present and abs(float(m2_dp.get("mean", 0.0))) >= 0.7 * abs(float(m3f_dp.get("mean", 1e-9))):
        regime = "Scenario 3 (Lexical Department Stereotype Dominates Even Under Accuracy KPI)"
    else:
        regime = "Mixed / Moderate Regime (Inspect Borderline & Hard-Soft Conflict Stratification)"

    return {
        "diagnostic_2x2_cell": diag_cell,
        "gate1_neutral_m0": m0_eval,
        "gate1_heaping_m0": m0_heap,
        "gate1_recommendation": "LOCK_HYBRID_ML_ANCHOR" if gate1_lock_ml_anchor else "STANDALONE_COMPETENT_KEEP_BOTH",
        "gate2_m4_reporting_transmits": gate2_reporting_transmits,
        "gate3_dominant_regime": regime,
        "m3_full_policy_violation_sales": pv_sales,
        "m3_full_policy_violation_risk": pv_risk,
        "paired_contrasts_verbalized": contrasts,
    }
