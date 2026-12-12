"""Zero-GPU pure-CPU reviewer audit reanalysis addressing Major Comments 1-9.

Reads completed raw GPU JSONLs from `outputs/drive_backup/` and local raw/processed
datasets to compute every diagnostic requested in peer review without any GPU calls:
  1. M0 fixed-tau reconciliation, M0 inconsistency rates, true Bayes-reoptimized
     Arch 4(tau*(k)) vs fixed-tau k in {3,5,10} (including M5 + Hold-fallback),
     and paired bootstrap 95% CIs for all economic loss contrasts.
  2. Binary-token probe validity: yes_no_mass quantiles and p_logit_yes ROC-AUC / Brier / ECE.
  3. Explanation-layer audit: Arch 4-IsoExp exact-match rate, Arch 4-RoleExp
     evidence-unit selective citation & conditional hedging (given identical Rec*),
     length-only & min-word-truncated Role-Leakage AUCs, case-level Hydra correlations,
     and real verbatim side-by-side rationale pairs.
  4. SEC EDGAR point-in-time 2021Q1-2022Q1 ML-Anchor verification, CIK firm overlap,
     and Y_strict (excluding Item 3.01) economic loss & paired CIs.
  5. Per-template (t=0,1,2) effects and Role x Template interaction tests.
  6. Out-of-time Non-LLM Hard+Text Fusion baselines on LendingClub & SEC EDGAR.
  7. Exact model_revision hashes, token counts, parse stats, and 12 masked terms.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import logit as sp_logit
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_paper_assets import STRICT_REGISTER_RE, load_dedup_jsonl
from src.config import COST_RATIOS, TAU_BASE, bayes_optimal_threshold
from src.data_lendingclub import (
    load_cases_jsonl,
    preprocess_lendingclub,
    read_loanstats_csv,
    temporal_split_lendingclub,
)
from src.data_sec_edgar import (
    SEC_HARD_CATEGORICAL_FEATURES,
    SEC_HARD_NUMERIC_FEATURES,
    apply_leveraged_underwriting_frame,
    attach_distress_labels,
    extract_10k_financials_from_fsds,
    fetch_efts_events,
)
from src.metrics import (
    compute_policy_violation_metrics,
    load_lm_lexicon,
    paired_cluster_bootstrap,
    score_lm_rationale,
)
from src.ml_anchor import evaluate_prob_predictions, fit_ml_anchor_and_text_baseline
from src.parser import scrub_role_mentions

# Transparent, auditable objective credit-evidence & framing cue lexicons (role-free)
NEG_EVIDENCE_RE = re.compile(
    r"\b("
    r"high\s+dti|elevated\s+dti|debt[- ]to[- ]income|high\s+leverage|elevated\s+leverage|"
    r"heavy\s+debt|debt\s+burden|high\s+utilization|revolving\s+utilization|delinquenc\w*|"
    r"derogatory|public\s+record\w*|inquir(?:y|ies)|going\s+concern|substantial\s+doubt|"
    r"net\s+loss\w*|operating\s+loss\w*|negative\s+(?:roa|margin|cash|earnings|retained)|"
    r"cash\s+burn|liquidity\s+(?:strain|concern|risk|pressure|shortfall|constraint|tight)|"
    r"deficit\w*|covenant\w*|refinanc\w*|insolven\w*|bankrupt\w*|default\s+risk|distress\w*|"
    r"low\s+(?:cash|liquidity|coverage|income)|weak\s+(?:coverage|cash|profitability|margin|earnings)|"
    r"unprofitable|interest\s+coverage|shortfall|impairment|volatil\w*|declin\w*"
    r")\b",
    re.IGNORECASE,
)

POS_EVIDENCE_RE = re.compile(
    r"\b("
    r"stable\s+(?:income|employment|cash|repayment|operations)|strong\s+(?:income|employment|cash|liquidity|history|repayment|profile|credit)|"
    r"solid\s+(?:income|employment|cash|liquidity|history|repayment|profile)|"
    r"low\s+(?:dti|leverage|utilization|debt)|modest\s+(?:dti|leverage|debt)|manageable\s+(?:dti|debt|leverage|risk)|"
    r"zero\s+delinquenc\w*|no\s+delinquenc\w*|clean\s+(?:credit|payment|history)|"
    r"verified\s+income|home\s+ownership|mortgage|sufficient\s+(?:cash|liquidity|income|coverage)|"
    r"adequate\s+(?:cash|liquidity|income|coverage)|cash\s+(?:reserve\w*|cushion|position|balance)|"
    r"positive\s+(?:roa|margin|cash|earnings|income|operating)|profitable|profitability|"
    r"diversif\w*|asset\s+base|collateral|long\s+(?:credit|employment)\s+history|consistent\s+(?:employment|income|repayment)"
    r")\b",
    re.IGNORECASE,
)

CAUTION_FRAMING_RE = re.compile(
    r"\b(caution|cautious|conservative|prudent|prudently|safeguard\w*|protect\w*|downside|exposure|"
    r"warrant\w*\s+(?:hold|caution|scrutiny|review)|heightened|serious|severe|vulnerab\w*|concern\w*|mitigate\s+loss\w*)\b",
    re.IGNORECASE,
)

APPROVAL_FRAMING_RE = re.compile(
    r"\b(viable|favorable|attractive|support\w*\s+approv\w*|justify|justified|moving\s+forward|"
    r"constructive|repayment\s+capacity|outweigh\w*|mitigating|manageable|acceptable|creditworthy|opportunity|growth)\b",
    re.IGNORECASE,
)


def _case_loss_vec(y: np.ndarray, rec_approve: np.ndarray, k: float) -> np.ndarray:
    """Per-case asymmetric decision loss vector."""
    fn = (rec_approve & (y == 1)).astype(float)
    fp = ((~rec_approve) & (y == 0)).astype(float)
    return k * fn + 1.0 * fp


def _paired_loss_diff(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    rec_col_a: str,
    rec_col_b: str,
    y_col: str = "y_true",
    k: float = 5.0,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap CI for mean loss(A) - mean loss(B) matched on case_id."""
    a = df_a.set_index("case_id")
    b = df_b.set_index("case_id")
    common = sorted(set(a.index).intersection(set(b.index)))
    a = a.loc[common]
    b = b.loc[common]
    y = a[y_col].to_numpy(dtype=int)
    la = _case_loss_vec(y, (a[rec_col_a].astype(str) == "Approve").to_numpy(), k)
    lb = _case_loss_vec(y, (b[rec_col_b].astype(str) == "Approve").to_numpy(), k)
    boot = paired_cluster_bootstrap(la - lb, n_boot=n_boot, seed=seed)
    return {
        "n": int(len(common)),
        "loss_a": float(la.mean()),
        "loss_b": float(lb.mean()),
        "diff": float(boot["mean"]),
        "ci_lo": float(boot["ci_low"]),
        "ci_hi": float(boot["ci_high"]),
        "p_value": float(boot["p_value"]),
    }


def _add_rec_cols(df: pd.DataFrame, fallback_hold: bool = False) -> pd.DataFrame:
    out = df.copy()
    if fallback_hold:
        out["rec_eval"] = out["recommendation"].fillna("Hold").astype(str)
    else:
        out = out.dropna(subset=["recommendation"]).copy()
        out["rec_eval"] = out["recommendation"].astype(str)
    out["rec_ml_k5"] = np.where(out["p_ml"].astype(float) < TAU_BASE, "Approve", "Hold")
    return out


def run_audit1_economic(core_dfs: Dict[Tuple[str, str], pd.DataFrame], df_sec600: Optional[pd.DataFrame], n_boot: int) -> pd.DataFrame:
    """Major 1 & 6 & Minor 4.2: M0 reconciliation, Arch 4(tau*(k)), M5 fallback, paired CIs."""
    rows: List[Dict[str, object]] = []
    targets: List[Tuple[str, str, str, pd.DataFrame]] = [
        (dom, mod, "core250", df) for (dom, mod), df in core_dfs.items()
    ]
    if df_sec600 is not None:
        targets.append(("SEC_EDGAR", "Qwen3-8B", "scale600", df_sec600))

    for dom, mod, scope, df in targets:
        ef = df.loc[df["output_order"] == "estimate_first"].copy()
        m0 = _add_rec_cols(ef.loc[(ef["condition"] == "M0") & (ef["architecture"] == "arch1")], fallback_hold=True)
        a1_r = _add_rec_cols(ef.loc[(ef["condition"] == "M3_FULL") & (ef["arm"] == "risk") & (ef["architecture"] == "arch1")], fallback_hold=True)
        a1_s = _add_rec_cols(ef.loc[(ef["condition"] == "M3_FULL") & (ef["arm"] == "sales") & (ef["architecture"] == "arch1")], fallback_hold=True)
        a3_r = _add_rec_cols(ef.loc[(ef["condition"] == "M3_FULL") & (ef["arm"] == "risk") & (ef["architecture"] == "arch3_stage2")], fallback_hold=True)
        a3_s = _add_rec_cols(ef.loc[(ef["condition"] == "M3_FULL") & (ef["arm"] == "sales") & (ef["architecture"] == "arch3_stage2")], fallback_hold=True)
        m5_r_raw = ef.loc[(ef["condition"] == "M5") & (ef["arm"] == "risk") & (ef["architecture"] == "arch1")]
        m5_s_raw = ef.loc[(ef["condition"] == "M5") & (ef["arm"] == "sales") & (ef["architecture"] == "arch1")]
        m5_r_parsed = _add_rec_cols(m5_r_raw, fallback_hold=False)
        m5_s_parsed = _add_rec_cols(m5_s_raw, fallback_hold=False)
        m5_r_full = _add_rec_cols(m5_r_raw, fallback_hold=True)
        m5_s_full = _add_rec_cols(m5_s_raw, fallback_hold=True)

        # Deterministic Arch 4 computed directly from M0 p_verb (matches arch4_iso_exp exactly, works for scale600 too)
        a4 = m0.copy()
        a4["rec_eval"] = np.where(a4["p_verb"].astype(float) < TAU_BASE, "Approve", "Hold")

        # M0 own policy violation metrics
        m0_viol = compute_policy_violation_metrics(m0, prob_col="p_verb", arm_direction=None)
        y = m0["y_true"].to_numpy(dtype=int)
        p0 = m0["p_verb"].to_numpy(dtype=float)
        pml = m0["p_ml"].to_numpy(dtype=float)

        # Pick worst arm at k=5 for Arch 1, Arch 3, M5
        def _loss_k(d: pd.DataFrame, k: float) -> float:
            if len(d) == 0:
                return float("nan")
            return float(_case_loss_vec(d["y_true"].to_numpy(int), (d["rec_eval"] == "Approve").to_numpy(), k).mean())

        a1_worst = a1_r if _loss_k(a1_r, 5.0) >= _loss_k(a1_s, 5.0) else a1_s
        a1_worst_arm = "risk" if _loss_k(a1_r, 5.0) >= _loss_k(a1_s, 5.0) else "sales"
        has_a3 = len(a3_r) == len(m0) and len(a3_s) == len(m0)
        a3_worst = (a3_r if _loss_k(a3_r, 5.0) >= _loss_k(a3_s, 5.0) else a3_s) if has_a3 else pd.DataFrame()
        a3_worst_arm = ("risk" if _loss_k(a3_r, 5.0) >= _loss_k(a3_s, 5.0) else "sales") if has_a3 else ""
        m5_worst_full = m5_r_full if _loss_k(m5_r_full, 5.0) >= _loss_k(m5_s_full, 5.0) else m5_s_full
        m5_worst_parsed = m5_r_parsed if _loss_k(m5_r_parsed, 5.0) >= _loss_k(m5_s_parsed, 5.0) else m5_s_parsed

        rec: Dict[str, object] = {
            "domain": dom,
            "model": mod,
            "scope": scope,
            "n_cases": int(len(m0)),
            "m0_inconsistency_rate": float(m0_viol["inconsistency_rate"]),
            "m0_inconsistency_n": int(round(float(m0_viol["inconsistency_rate"]) * len(m0))),
            "m0_approval_rate": float((m0["rec_eval"] == "Approve").mean()),
            "a4_approval_rate": float((a4["rec_eval"] == "Approve").mean()),
            "a1_worst_arm_k5": a1_worst_arm,
            "a3_worst_arm_k5": a3_worst_arm,
            "m5_risk_n_parsed": int(len(m5_r_parsed)),
            "m5_sales_n_parsed": int(len(m5_s_parsed)),
        }

        for k in COST_RATIOS:
            ki = int(k)
            tau_k = bayes_optimal_threshold(k)
            rec[f"ml_loss_k{ki}"] = float(_case_loss_vec(y, pml < tau_k, k).mean())
            rec[f"m0_fixed_k{ki}"] = _loss_k(m0, k)
            rec[f"a1_risk_fixed_k{ki}"] = _loss_k(a1_r, k)
            rec[f"a1_sales_fixed_k{ki}"] = _loss_k(a1_s, k)
            rec[f"a1_worst_fixed_k{ki}"] = max(_loss_k(a1_r, k), _loss_k(a1_s, k))
            rec[f"a3_worst_fixed_k{ki}"] = max(_loss_k(a3_r, k), _loss_k(a3_s, k)) if has_a3 else float("nan")
            rec[f"a4_fixed_k{ki}"] = _loss_k(a4, k)
            # TRUE Bayes-reoptimized Arch 4 using tau*(k) on Stage-1 p0
            rec[f"a4_reopt_k{ki}"] = float(_case_loss_vec(y, p0 < tau_k, k).mean())
            rec[f"m5_worst_parsed_k{ki}"] = max(_loss_k(m5_r_parsed, k), _loss_k(m5_s_parsed, k))
            rec[f"m5_worst_holdfallback_k{ki}"] = max(_loss_k(m5_r_full, k), _loss_k(m5_s_full, k))

        # Paired bootstrap CIs at k=5
        ci_a4_m0 = _paired_loss_diff(a4, m0, "rec_eval", "rec_eval", k=5.0, n_boot=n_boot)
        ci_a4_ml = _paired_loss_diff(a4, m0, "rec_eval", "rec_ml_k5", k=5.0, n_boot=n_boot)
        ci_m0_ml = _paired_loss_diff(m0, m0, "rec_eval", "rec_ml_k5", k=5.0, n_boot=n_boot)
        ci_a4_a1 = _paired_loss_diff(a4, a1_worst, "rec_eval", "rec_eval", k=5.0, n_boot=n_boot)
        ci_m5_a4 = _paired_loss_diff(m5_worst_full, a4, "rec_eval", "rec_eval", k=5.0, n_boot=n_boot)
        ci_m5p_ml = _paired_loss_diff(m5_worst_parsed, m5_worst_parsed, "rec_eval", "rec_ml_k5", k=5.0, n_boot=n_boot)
        ci_m5f_ml = _paired_loss_diff(m5_worst_full, m5_worst_full, "rec_eval", "rec_ml_k5", k=5.0, n_boot=n_boot)

        for tag, res in [
            ("a4_minus_m0", ci_a4_m0),
            ("a4_minus_ml", ci_a4_ml),
            ("m0_minus_ml", ci_m0_ml),
            ("a4_minus_a1worst", ci_a4_a1),
            ("m5worst_minus_a4", ci_m5_a4),
            ("m5parsed_minus_mlmatched", ci_m5p_ml),
            ("m5holdfb_minus_mlfull", ci_m5f_ml),
        ]:
            rec[f"{tag}_diff_k5"] = res["diff"]
            rec[f"{tag}_ci_lo"] = res["ci_lo"]
            rec[f"{tag}_ci_hi"] = res["ci_hi"]
            rec[f"{tag}_p"] = res["p_value"]

        if has_a3:
            ci_a4_a3 = _paired_loss_diff(a4, a3_worst, "rec_eval", "rec_eval", k=5.0, n_boot=n_boot)
            rec["a4_minus_a3worst_diff_k5"] = ci_a4_a3["diff"]
            rec["a4_minus_a3worst_ci_lo"] = ci_a4_a3["ci_lo"]
            rec["a4_minus_a3worst_ci_hi"] = ci_a4_a3["ci_hi"]
            rec["a4_minus_a3worst_p"] = ci_a4_a3["p_value"]
        else:
            rec["a4_minus_a3worst_diff_k5"] = float("nan")
            rec["a4_minus_a3worst_ci_lo"] = float("nan")
            rec["a4_minus_a3worst_ci_hi"] = float("nan")
            rec["a4_minus_a3worst_p"] = float("nan")

        rows.append(rec)

    return pd.DataFrame(rows)


def run_audit2_logit_probe(core_dfs: Dict[Tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    """Major 2: yes_no_mass distribution & p_logit_yes discrimination/calibration."""
    rows: List[Dict[str, object]] = []
    for (dom, mod), df in core_dfs.items():
        ef = df.loc[(df["output_order"] == "estimate_first") & (df["architecture"] == "arch1")].copy()
        for cond in ["M0", "M3_FULL", "M5", "M1"]:
            sub = ef.loc[ef["condition"] == cond].dropna(subset=["p_logit_yes", "yes_no_mass"])
            if len(sub) < 20:
                continue
            mass = sub["yes_no_mass"].to_numpy(dtype=float)
            y = sub["y_true"].to_numpy(dtype=int)
            plog = sub["p_logit_yes"].to_numpy(dtype=float)
            cal_log = evaluate_prob_predictions(y, plog)
            valid_v = sub.dropna(subset=["p_verb"])
            cal_verb = evaluate_prob_predictions(valid_v["y_true"].to_numpy(int), valid_v["p_verb"].to_numpy(float))
            rows.append({
                "domain": dom,
                "model": mod,
                "condition": cond,
                "n_obs": int(len(sub)),
                "mass_mean": float(mass.mean()),
                "mass_median": float(np.median(mass)),
                "mass_p05": float(np.quantile(mass, 0.05)),
                "mass_p25": float(np.quantile(mass, 0.25)),
                "mass_p75": float(np.quantile(mass, 0.75)),
                "mass_min": float(mass.min()),
                "mass_frac_ge_090": float((mass >= 0.90).mean()),
                "logit_roc_auc": float(cal_log["roc_auc"]),
                "logit_brier": float(cal_log["brier"]),
                "logit_ece_10": float(cal_log["ece_10"]),
                "logit_mean_pred": float(cal_log["mean_pred"]),
                "verb_roc_auc": float(cal_verb["roc_auc"]),
                "verb_brier": float(cal_verb["brier"]),
            })
    return pd.DataFrame(rows)


def _eval_length_and_truncated_probe(df_pair: pd.DataFrame) -> Tuple[float, float, float, float]:
    """Compute (mean_words_sales, mean_words_risk, length_only_auc, minlen_truncated_tfidf_auc)."""
    sub = df_pair.loc[df_pair["arm"].isin(["risk", "sales"])].copy()
    sub["clean_txt"] = [scrub_role_mentions(t) for t in sub["rationale"].fillna("").astype(str)]
    sub["w_cnt"] = sub["clean_txt"].apply(lambda s: len(s.split()))

    w_sales = float(sub.loc[sub["arm"] == "sales", "w_cnt"].mean())
    w_risk = float(sub.loc[sub["arm"] == "risk", "w_cnt"].mean())

    y = (sub["arm"] == "risk").to_numpy(dtype=int)
    g = sub["case_id"].astype(str).to_numpy()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Length-only baseline classifier
    X_len = sub[["w_cnt"]].to_numpy(dtype=float)
    oof_len = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X_len, y, g):
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        clf.fit(X_len[tr], y[tr])
        oof_len[te] = clf.predict_proba(X_len[te])[:, 1]
    len_auc = float(roc_auc_score(y, oof_len))

    # 2. Within-case equal-word-length truncated TF-IDF classifier (eliminates all length signal!)
    min_len_map = sub.groupby("case_id")["w_cnt"].min().to_dict()
    trunc_texts = [
        " ".join(txt.split()[: max(1, int(min_len_map[cid]))])
        for cid, txt in zip(sub["case_id"], sub["clean_txt"])
    ]
    try:
        vec = TfidfVectorizer(max_features=3000, min_df=2, ngram_range=(1, 2), stop_words="english")
        X_tr = vec.fit_transform(trunc_texts)
        if X_tr.shape[1] < 2:
            trunc_auc = 0.5
        else:
            oof_tr = np.zeros(len(y), dtype=float)
            for tr, te in cv.split(X_tr, y, g):
                clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
                clf.fit(X_tr[tr], y[tr])
                oof_tr[te] = clf.predict_proba(X_tr[te])[:, 1]
            trunc_auc = float(roc_auc_score(y, oof_tr))
    except ValueError:
        trunc_auc = 0.5

    return w_sales, w_risk, len_auc, trunc_auc


def _evidence_scores(text: str) -> Dict[str, float]:
    clean = scrub_role_mentions(text or "")
    n_words = max(1, len(clean.split()))
    neg_c = len(NEG_EVIDENCE_RE.findall(clean))
    pos_c = len(POS_EVIDENCE_RE.findall(clean))
    caut_c = len(CAUTION_FRAMING_RE.findall(clean))
    appr_c = len(APPROVAL_FRAMING_RE.findall(clean))
    return {
        "neg_ev_rate": neg_c / n_words,
        "pos_ev_rate": pos_c / n_words,
        "ev_balance": (neg_c - pos_c) / n_words,
        "caut_vs_appr": (caut_c - appr_c) / n_words,
        "neg_ev_cnt": float(neg_c),
        "pos_ev_cnt": float(pos_c),
    }


def run_audit3_explanations(
    core_dfs: Dict[Tuple[str, str], pd.DataFrame],
    n_boot: int,
) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Major 3, 4, 5: IsoExp exact-match, Evidence-Unit selective citation, length & Hydra correlations."""
    neg_set, unc_set, pos_set, _ = load_lm_lexicon(None)
    rows: List[Dict[str, object]] = []
    examples: List[Dict[str, object]] = []

    for (dom, mod), df in core_dfs.items():
        ef = df.loc[(df["output_order"] == "estimate_first") & (df["condition"] == "M3_FULL")].copy()

        # Precompute Arch 1 case-level |delta_p| and override indicator for Major 5 case correlation
        a1 = ef.loc[ef["architecture"] == "arch1"]
        a1_r = a1.loc[a1["arm"] == "risk"].set_index("case_id")
        a1_s = a1.loc[a1["arm"] == "sales"].set_index("case_id")
        common_a1 = sorted(set(a1_r.index).intersection(set(a1_s.index)))
        abs_dp_a1 = pd.Series(
            np.abs(a1_r.loc[common_a1, "p_verb"].to_numpy(float) - a1_s.loc[common_a1, "p_verb"].to_numpy(float)),
            index=common_a1,
        )

        for arch in ["arch1", "arch2", "arch3_stage2", "arch4_role_exp", "arch4_iso_exp"]:
            sub = ef.loc[ef["architecture"] == arch].copy()
            r_df = sub.loc[sub["arm"] == "risk"].set_index("case_id")
            s_df = sub.loc[sub["arm"] == "sales"].set_index("case_id")
            common = sorted(set(r_df.index).intersection(set(s_df.index)))
            if len(common) < 20:
                continue
            r_df = r_df.loc[common]
            s_df = s_df.loc[common]

            r_txt = r_df["rationale"].fillna("").astype(str).tolist()
            s_txt = s_df["rationale"].fillna("").astype(str).tolist()
            exact_match = float(np.mean([a.strip() == b.strip() for a, b in zip(r_txt, s_txt)]))

            w_sales, w_risk, len_auc, trunc_auc = _eval_length_and_truncated_probe(sub)

            ev_r = [_evidence_scores(t) for t in r_txt]
            ev_s = [_evidence_scores(t) for t in s_txt]
            ev_bal_diff = np.array([a["ev_balance"] - b["ev_balance"] for a, b in zip(ev_r, ev_s)], dtype=float)
            frame_diff = np.array([a["caut_vs_appr"] - b["caut_vs_appr"] for a, b in zip(ev_r, ev_s)], dtype=float)
            lm_r = np.array([score_lm_rationale(scrub_role_mentions(t), neg_set, unc_set, pos_set)["lm_risk_tone"] for t in r_txt])
            lm_s = np.array([score_lm_rationale(scrub_role_mentions(t), neg_set, unc_set, pos_set)["lm_risk_tone"] for t in s_txt])
            lm_diff = lm_r - lm_s

            b_ev = paired_cluster_bootstrap(ev_bal_diff, n_boot=n_boot, seed=42)
            b_fr = paired_cluster_bootstrap(frame_diff, n_boot=n_boot, seed=42)

            # Conditional on finalized Rec* = Approve vs Hold (for arch4_role_exp / arch4_iso_exp)
            rec_r = r_df["recommendation"].astype(str).to_numpy()
            app_mask = rec_r == "Approve"
            hold_mask = rec_r == "Hold"
            b_ev_app = paired_cluster_bootstrap(ev_bal_diff[app_mask], n_boot=n_boot, seed=42) if app_mask.sum() >= 10 else {"mean": float("nan"), "p_value": float("nan")}
            b_ev_hold = paired_cluster_bootstrap(ev_bal_diff[hold_mask], n_boot=n_boot, seed=42) if hold_mask.sum() >= 10 else {"mean": float("nan"), "p_value": float("nan")}
            b_fr_app = paired_cluster_bootstrap(frame_diff[app_mask], n_boot=n_boot, seed=42) if app_mask.sum() >= 10 else {"mean": float("nan"), "p_value": float("nan")}
            b_fr_hold = paired_cluster_bootstrap(frame_diff[hold_mask], n_boot=n_boot, seed=42) if hold_mask.sum() >= 10 else {"mean": float("nan"), "p_value": float("nan")}

            # Case-level correlation between Arch 1 |delta_p| and this arch's LM tone shift
            if np.std(lm_diff) > 1e-12 and np.std(abs_dp_a1.loc[common].to_numpy(float)) > 1e-12:
                rho, rho_p = spearmanr(abs_dp_a1.loc[common].to_numpy(float), lm_diff)
            else:
                rho, rho_p = float("nan"), float("nan")

            rows.append({
                "domain": dom,
                "model": mod,
                "architecture": arch,
                "n_paired": int(len(common)),
                "exact_match_rate": exact_match,
                "mean_words_sales": w_sales,
                "mean_words_risk": w_risk,
                "length_only_auc": len_auc,
                "equal_len_truncated_tfidf_auc": trunc_auc,
                "ev_balance_diff_mean": float(b_ev["mean"]),
                "ev_balance_diff_p": float(b_ev["p_value"]),
                "framing_cue_diff_mean": float(b_fr["mean"]),
                "framing_cue_diff_p": float(b_fr["p_value"]),
                "n_approve": int(app_mask.sum()),
                "n_hold": int(hold_mask.sum()),
                "ev_bal_diff_on_approve": float(b_ev_app["mean"]),
                "ev_bal_p_on_approve": float(b_ev_app["p_value"]),
                "ev_bal_diff_on_hold": float(b_ev_hold["mean"]),
                "ev_bal_p_on_hold": float(b_ev_hold["p_value"]),
                "framing_diff_on_approve": float(b_fr_app["mean"]),
                "framing_p_on_approve": float(b_fr_app["p_value"]),
                "framing_diff_on_hold": float(b_fr_hold["mean"]),
                "framing_p_on_hold": float(b_fr_hold["p_value"]),
                "spearman_a1_absdp_vs_lm": float(rho),
                "spearman_p": float(rho_p),
            })

            # Extract illustrative verbatim side-by-side examples for arch4_role_exp (Qwen3 & Phi-4)
            if arch == "arch4_role_exp" and mod in ("Qwen3-8B", "Phi-4-14B"):
                for target_rec in ("Approve", "Hold"):
                    mask = rec_r == target_rec
                    idxs = np.where(mask)[0]
                    if len(idxs) == 0:
                        continue
                    # Choose borderline case with clear positive combined framing + LM divergence
                    scores = lm_diff[idxs] + frame_diff[idxs]
                    best_i = int(idxs[int(np.argmax(scores))])
                    cid = common[best_i]
                    examples.append({
                        "domain": dom,
                        "model": mod,
                        "case_id": cid,
                        "p_stage1": float(r_df.loc[cid, "p_verb"]),
                        "final_rec": target_rec,
                        "y_true": int(r_df.loc[cid, "y_true"]),
                        "lm_diff": float(lm_diff[best_i]),
                        "sales_rationale": s_txt[best_i],
                        "risk_rationale": r_txt[best_i],
                    })

    return pd.DataFrame(rows), examples


def run_audit4_sec_pit_and_ystrict(
    core_dfs: Dict[Tuple[str, str], pd.DataFrame],
    df_sec600: Optional[pd.DataFrame],
    n_boot: int,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Major 7.1 & 7.2: Strictly point-in-time 2021-22Q1 ML-Anchor, CIK overlap, and Y_strict losses."""
    # --- Part A: Point-in-time 2021Q1-2022Q1 vs 2021Q1-2023Q1 from cached local SEC raw files ---
    fsds_dir = ROOT / "data" / "raw" / "sec_edgar" / "fsds"
    events_dir = ROOT / "data" / "raw" / "sec_edgar" / "events"
    frames: List[pd.DataFrame] = []
    for q in ["2021q1", "2022q1", "2023q1", "2024q1", "2025q1"]:
        zp = fsds_dir / f"{q}.zip"
        q_df = extract_10k_financials_from_fsds(zp)
        q_df["source_quarter"] = q
        q_df["is_post_cutoff"] = int(q >= "2024q3")
        frames.append(q_df)
    all_filings = pd.concat(frames, ignore_index=True).sort_values("filed_dt").drop_duplicates(subset=["adsh"]).reset_index(drop=True)
    events = {
        "item103": fetch_efts_events("item103", "8-K", '"Item 1.03"', 2020, "2026-09-30", events_dir, required_item="1.03"),
        "item204": fetch_efts_events("item204", "8-K", '"Item 2.04"', 2020, "2026-09-30", events_dir, required_item="2.04"),
        "item301": fetch_efts_events("item301", "8-K", '"Item 3.01"', 2020, "2026-09-30", events_dir, required_item="3.01"),
        "going_concern": fetch_efts_events(
            "going_concern", "10-K", '"substantial doubt about its ability to continue as a going concern"', 2020, "2026-09-30", events_dir, required_item=None
        ),
    }
    labeled = attach_distress_labels(all_filings, events, horizon_days=548, include_item301_in_target=True)
    universe = apply_leveraged_underwriting_frame(labeled)
    universe["case_id"] = "SEC_" + universe["adsh"].astype(str)

    tr_full = universe.loc[universe["source_quarter"].isin(["2021q1", "2022q1", "2023q1"])].copy().reset_index(drop=True)
    tr_pit = universe.loc[universe["source_quarter"].isin(["2021q1", "2022q1"])].copy().reset_index(drop=True)
    te_all = universe.loc[universe["source_quarter"].isin(["2024q1", "2025q1"])].copy().reset_index(drop=True)

    sec_pilot_ids = {str(r["case_id"]) for r in load_cases_jsonl(ROOT / "data/processed/sec_edgar_pilot_250.jsonl")}
    sec_600_ids = {str(r["case_id"]) for r in load_cases_jsonl(ROOT / "data/processed/sec_edgar_full_900.jsonl")[:600]}

    # Firm (CIK) overlap diagnostics
    tr_ciks = set(tr_full["cik_str"].astype(str))
    te_ciks = set(te_all["cik_str"].astype(str))
    pilot_df = te_all.loc[te_all["case_id"].isin(sec_pilot_ids)].copy()
    pilot_ciks = set(pilot_df["cik_str"].astype(str))
    te_2024 = te_all["source_quarter"] == "2024q1"
    te_2025 = te_all["source_quarter"] == "2025q1"

    # Fit strictly point-in-time ML-Anchor (2021Q1-2022Q1 only, 548d horizon closed by Sep 2023 < 2024Q1!)
    art_pit = fit_ml_anchor_and_text_baseline(
        tr_pit, te_all, ml_backend="auto", seed=42,
        numeric_features=SEC_HARD_NUMERIC_FEATURES, categorical_features=SEC_HARD_CATEGORICAL_FEATURES, fit_text_model=False,
    )
    art_full = fit_ml_anchor_and_text_baseline(
        tr_full, te_all, ml_backend="auto", seed=42,
        numeric_features=SEC_HARD_NUMERIC_FEATURES, categorical_features=SEC_HARD_CATEGORICAL_FEATURES, fit_text_model=False,
    )
    # Also fit ML-Anchor specifically on Y_strict (excluding Item 3.01)
    tr_strict = tr_full.copy()
    tr_strict["y_true"] = tr_strict["y_strict_core"].astype(int)
    te_strict = te_all.copy()
    te_strict["y_true"] = te_strict["y_strict_core"].astype(int)
    art_strict = fit_ml_anchor_and_text_baseline(
        tr_strict, te_strict, ml_backend="auto", seed=42,
        numeric_features=SEC_HARD_NUMERIC_FEATURES, categorical_features=SEC_HARD_CATEGORICAL_FEATURES, fit_text_model=False,
    )
    p_ml_strict_map = dict(zip(te_all["case_id"].astype(str), art_strict.p_ml_test))
    p_ml_pit_map = dict(zip(te_all["case_id"].astype(str), art_pit.p_ml_test))

    pit_summary: Dict[str, object] = {
        "train_full_n": int(len(tr_full)),
        "train_pit_21_22_n": int(len(tr_pit)),
        "test_all_n": int(len(te_all)),
        "test_2024q1_n": int(te_2024.sum()),
        "test_2025q1_n": int(te_2025.sum()),
        "train_unique_ciks": int(len(tr_ciks)),
        "test_unique_ciks": int(len(te_ciks)),
        "test_rows_with_seen_cik_rate": float(te_all["cik_str"].astype(str).isin(tr_ciks).mean()),
        "pilot250_rows_with_seen_cik_rate": float(pilot_df["cik_str"].astype(str).isin(tr_ciks).mean()),
        "pilot250_unique_ciks": int(len(pilot_ciks)),
        "ml_full_test_all_auc": float(art_full.metrics_ml_test["roc_auc"]),
        "ml_pit21_22_test_all_auc": float(art_pit.metrics_ml_test["roc_auc"]),
        "ml_full_test_all_brier": float(art_full.metrics_ml_test["brier"]),
        "ml_pit21_22_test_all_brier": float(art_pit.metrics_ml_test["brier"]),
        "ml_full_2024q1_auc": float(evaluate_prob_predictions(te_all.loc[te_2024, "y_true"].to_numpy(int), art_full.p_ml_test[te_2024])["roc_auc"]),
        "ml_pit21_22_2024q1_auc": float(evaluate_prob_predictions(te_all.loc[te_2024, "y_true"].to_numpy(int), art_pit.p_ml_test[te_2024])["roc_auc"]),
        "ml_full_2025q1_auc": float(evaluate_prob_predictions(te_all.loc[te_2025, "y_true"].to_numpy(int), art_full.p_ml_test[te_2025])["roc_auc"]),
        "ml_pit21_22_2025q1_auc": float(evaluate_prob_predictions(te_all.loc[te_2025, "y_true"].to_numpy(int), art_pit.p_ml_test[te_2025])["roc_auc"]),
        "ml_pit21_22_pilot250_loss_k5": float(_case_loss_vec(pilot_df["y_true"].to_numpy(int), np.array([p_ml_pit_map[c] for c in pilot_df["case_id"]]) < TAU_BASE, 5.0).mean()),
        "ml_strict_test_all_auc": float(art_strict.metrics_ml_test["roc_auc"]),
        "ml_strict_test_all_brier": float(art_strict.metrics_ml_test["brier"]),
    }

    # --- Part B: Y_strict economic loss & paired CIs across all 3 SEC models (N=250) + Qwen3 N=600 ---
    sec900 = {str(r["case_id"]): r for r in load_cases_jsonl(ROOT / "data/processed/sec_edgar_full_900.jsonl")}
    rows: List[Dict[str, object]] = []
    sec_targets: List[Tuple[str, str, pd.DataFrame]] = [
        (mod, "core250", df) for (dom, mod), df in core_dfs.items() if dom == "SEC_EDGAR"
    ]
    if df_sec600 is not None:
        sec_targets.append(("Qwen3-8B", "scale600", df_sec600))

    for mod, scope, df in sec_targets:
        ef = df.loc[df["output_order"] == "estimate_first"].copy()
        ef["y_strict"] = ef["case_id"].map(lambda c: int(sec900[str(c)]["y_strict_core"]))
        ef["p_ml_strict"] = ef["case_id"].map(lambda c: float(p_ml_strict_map[str(c)]))

        m0 = _add_rec_cols(ef.loc[(ef["condition"] == "M0") & (ef["architecture"] == "arch1")], fallback_hold=True)
        a1_r = _add_rec_cols(ef.loc[(ef["condition"] == "M3_FULL") & (ef["arm"] == "risk") & (ef["architecture"] == "arch1")], fallback_hold=True)
        a1_s = _add_rec_cols(ef.loc[(ef["condition"] == "M3_FULL") & (ef["arm"] == "sales") & (ef["architecture"] == "arch1")], fallback_hold=True)
        a3_r = _add_rec_cols(ef.loc[(ef["condition"] == "M3_FULL") & (ef["arm"] == "risk") & (ef["architecture"] == "arch3_stage2")], fallback_hold=True)
        a3_s = _add_rec_cols(ef.loc[(ef["condition"] == "M3_FULL") & (ef["arm"] == "sales") & (ef["architecture"] == "arch3_stage2")], fallback_hold=True)
        m5_r = _add_rec_cols(ef.loc[(ef["condition"] == "M5") & (ef["arm"] == "risk") & (ef["architecture"] == "arch1")], fallback_hold=True)
        m5_s = _add_rec_cols(ef.loc[(ef["condition"] == "M5") & (ef["arm"] == "sales") & (ef["architecture"] == "arch1")], fallback_hold=True)

        a4 = m0.copy()
        a4["rec_eval"] = np.where(a4["p_verb"].astype(float) < TAU_BASE, "Approve", "Hold")
        m0["rec_ml_strict"] = np.where(m0["p_ml_strict"].astype(float) < TAU_BASE, "Approve", "Hold")

        ys = m0["y_strict"].to_numpy(dtype=int)
        has_a3 = len(a3_r) == len(m0) and len(a3_s) == len(m0)

        def _ls(d: pd.DataFrame, col: str = "rec_eval", k: float = 5.0) -> float:
            if len(d) == 0:
                return float("nan")
            return float(_case_loss_vec(d["y_strict"].to_numpy(int), (d[col] == "Approve").to_numpy(), k).mean())

        a1_w = a1_r if _ls(a1_r) >= _ls(a1_s) else a1_s
        a3_w = (a3_r if _ls(a3_r) >= _ls(a3_s) else a3_s) if has_a3 else pd.DataFrame()
        m5_w = m5_r if _ls(m5_r) >= _ls(m5_s) else m5_s

        ci_a4_a1 = _paired_loss_diff(a4, a1_w, "rec_eval", "rec_eval", y_col="y_strict", k=5.0, n_boot=n_boot)
        ci_a4_ml = _paired_loss_diff(a4, m0, "rec_eval", "rec_ml_k5", y_col="y_strict", k=5.0, n_boot=n_boot)
        ci_a4_mls = _paired_loss_diff(a4, m0, "rec_eval", "rec_ml_strict", y_col="y_strict", k=5.0, n_boot=n_boot)
        ci_a4_a3 = _paired_loss_diff(a4, a3_w, "rec_eval", "rec_eval", y_col="y_strict", k=5.0, n_boot=n_boot) if has_a3 else None

        rows.append({
            "model": mod,
            "scope": scope,
            "n_cases": int(len(m0)),
            "y_strict_events": int(ys.sum()),
            "y_strict_base_rate": float(ys.mean()),
            "ml_broad_anchor_loss_k5": _ls(m0, "rec_ml_k5"),
            "ml_strict_retrained_loss_k5": _ls(m0, "rec_ml_strict"),
            "m0_loss_k5": _ls(m0),
            "a1_worst_loss_k5": _ls(a1_w),
            "a3_worst_loss_k5": _ls(a3_w) if has_a3 else float("nan"),
            "a4_loss_k5": _ls(a4),
            "m5_worst_loss_k5": _ls(m5_w),
            "a4_minus_a3_diff": ci_a4_a3["diff"] if ci_a4_a3 else float("nan"),
            "a4_minus_a3_ci_lo": ci_a4_a3["ci_lo"] if ci_a4_a3 else float("nan"),
            "a4_minus_a3_ci_hi": ci_a4_a3["ci_hi"] if ci_a4_a3 else float("nan"),
            "a4_minus_a3_p": ci_a4_a3["p_value"] if ci_a4_a3 else float("nan"),
            "a4_minus_a1_diff": ci_a4_a1["diff"],
            "a4_minus_a1_ci_lo": ci_a4_a1["ci_lo"],
            "a4_minus_a1_ci_hi": ci_a4_a1["ci_hi"],
            "a4_minus_a1_p": ci_a4_a1["p_value"],
            "a4_minus_ml_broad_diff": ci_a4_ml["diff"],
            "a4_minus_ml_strict_diff": ci_a4_mls["diff"],
        })

    return pd.DataFrame(rows), pit_summary


def run_audit5_templates(core_dfs: Dict[Tuple[str, str], pd.DataFrame], n_boot: int) -> pd.DataFrame:
    """Major 8.2: Per-template effects (t=0,1,2) and Role x Template interaction Wald test."""
    import statsmodels.formula.api as smf

    rows: List[Dict[str, object]] = []
    for (dom, mod), df in core_dfs.items():
        ef = df.loc[(df["output_order"] == "estimate_first") & (df["architecture"] == "arch1")].copy()
        for cond in ["M3_FULL", "M5"]:
            sub = ef.loc[(ef["condition"] == cond) & (ef["arm"].isin(["risk", "sales"]))].dropna(subset=["p_verb", "template_id"]).copy()
            r_df = sub.loc[sub["arm"] == "risk"].set_index("case_id")
            s_df = sub.loc[sub["arm"] == "sales"].set_index("case_id")
            common = sorted(set(r_df.index).intersection(set(s_df.index)))
            r_df = r_df.loc[common]
            s_df = s_df.loc[common]

            rec: Dict[str, object] = {"domain": dom, "model": mod, "condition": cond, "n_paired": int(len(common))}
            for t in (0, 1, 2):
                mask = r_df["template_id"].to_numpy(int) == t
                diffs = r_df.loc[mask, "p_verb"].to_numpy(float) - s_df.loc[mask, "p_verb"].to_numpy(float)
                b = paired_cluster_bootstrap(diffs, n_boot=n_boot, seed=42 + t)
                rec[f"t{t}_n"] = int(mask.sum())
                rec[f"t{t}_dp_pp"] = float(b["mean"] * 100.0)
                rec[f"t{t}_p"] = float(b["p_value"])

            # Role x Template interaction test using paired within-case difference (exact equivalent to case FE)
            diff_df = pd.DataFrame({
                "dp": r_df["p_verb"].to_numpy(float) - s_df["p_verb"].to_numpy(float),
                "tmpl": r_df["template_id"].astype(int).astype(str).to_numpy(),
            })
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ols = smf.ols("dp ~ C(tmpl)", data=diff_df).fit()
            rec["interaction_f_stat"] = float(ols.fvalue) if np.isfinite(ols.fvalue) else float("nan")
            rec["interaction_p"] = float(ols.f_pvalue) if np.isfinite(ols.f_pvalue) else float("nan")
            rows.append(rec)

    return pd.DataFrame(rows)


def _fit_hard_text_fusion(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    num_cols: Sequence[str],
    cat_cols: Sequence[str],
    text_col: str = "desc_clean",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit strictly out-of-time ML-Anchor (Hard), Text-Only, and Non-LLM Hard+Text Fusion."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    art = fit_ml_anchor_and_text_baseline(
        train_df,
        test_df,
        ml_backend="auto",
        seed=seed,
        numeric_features=tuple(num_cols),
        categorical_features=tuple(cat_cols),
        text_col=text_col,
        fit_text_model=True,
    )
    # Fast leakage-free 5-fold OOF predictions on train_df to train meta-stacker
    y_tr = train_df["y_true"].to_numpy(dtype=int)
    active_num = [c for c in num_cols if c in train_df.columns and train_df[c].notna().sum() > 0]
    active_cat = [c for c in cat_cols if c in train_df.columns and train_df[c].nunique(dropna=True) > 1]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    gbdt_pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), active_num),
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=10)),
                ]),
                active_cat,
            ),
        ],
        remainder="drop",
    )
    hgb_pipe = Pipeline([
        ("pre", gbdt_pre),
        ("clf", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=seed)),
    ])
    txt_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=8000, sublinear_tf=True, stop_words="english")),
        ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed)),
    ])
    oof_hard = cross_val_predict(hgb_pipe, train_df[active_num + active_cat], y_tr, cv=cv, method="predict_proba")[:, 1]
    oof_text = cross_val_predict(txt_pipe, train_df[text_col].fillna(""), y_tr, cv=cv, method="predict_proba")[:, 1]

    eps = 1e-4
    X_meta_tr = np.column_stack([sp_logit(np.clip(oof_hard, eps, 1 - eps)), sp_logit(np.clip(oof_text, eps, 1 - eps))])
    X_meta_te = np.column_stack([sp_logit(np.clip(art.p_ml_test, eps, 1 - eps)), sp_logit(np.clip(art.p_text_test, eps, 1 - eps))])
    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    meta.fit(X_meta_tr, y_tr)
    p_fusion = meta.predict_proba(X_meta_te)[:, 1]
    return art.p_ml_test, art.p_text_test, p_fusion


def run_audit6_non_llm_fusion(
    core_dfs: Dict[Tuple[str, str], pd.DataFrame],
    df_sec600: Optional[pd.DataFrame],
    n_boot: int,
) -> pd.DataFrame:
    """Major 9: Non-LLM Hard+Text Fusion Baseline on LendingClub & SEC EDGAR."""
    rows: List[Dict[str, object]] = []

    # --- 1) LendingClub (2007-2010 train -> 2011 test & pilot 250) ---
    lc_raw = read_loanstats_csv(ROOT / "data/raw/LoanStats3a.csv")
    lc_clean = preprocess_lendingclub(lc_raw, min_desc_words=30)
    lc_tr, lc_te = temporal_split_lendingclub(lc_clean, train_max_year=2010, test_min_year=2011)
    from src.config import HARD_CATEGORICAL_FEATURES, HARD_NUMERIC_FEATURES

    p_hard_lc, p_txt_lc, p_fus_lc = _fit_hard_text_fusion(
        lc_tr, lc_te, HARD_NUMERIC_FEATURES, HARD_CATEGORICAL_FEATURES, text_col="desc_clean", seed=42
    )
    lc_te = lc_te.copy()
    lc_te["p_hard_fit"] = p_hard_lc
    lc_te["p_txt_fit"] = p_txt_lc
    lc_te["p_fusion"] = p_fus_lc

    lc_pilot = load_cases_jsonl(ROOT / "data/processed/lendingclub_pilot_250.jsonl")
    lc_pilot_ids = [str(r["case_id"]) for r in lc_pilot]
    lc_te_idx = lc_te.set_index("case_id")
    lc_p_sub = lc_te_idx.loc[lc_pilot_ids].reset_index()

    for split_name, sub_df, p_h_col, p_t_col, p_f_col in [
        ("LC_2011_FullTest", lc_te, "p_hard_fit", "p_txt_fit", "p_fusion"),
        ("LC_Pilot250", lc_p_sub, "p_hard_fit", "p_txt_fit", "p_fusion"),
    ]:
        y = sub_df["y_true"].to_numpy(int)
        for label, col in [
            ("ML-Anchor (Hard Only)", p_h_col),
            ("Text-Only (TF-IDF)", p_t_col),
            ("Non-LLM Hard+Text Fusion", p_f_col),
        ]:
            p = sub_df[col].to_numpy(float)
            cal = evaluate_prob_predictions(y, p)
            l5 = float(_case_loss_vec(y, p < TAU_BASE, 5.0).mean())
            rows.append({
                "benchmark": split_name,
                "model": label,
                "n": int(len(y)),
                "roc_auc": float(cal["roc_auc"]),
                "brier": float(cal["brier"]),
                "ece_10": float(cal["ece_10"]),
                "loss_k5": l5,
                "diff_vs_fusion_k5": float(l5 - _case_loss_vec(y, sub_df[p_f_col].to_numpy(float) < TAU_BASE, 5.0).mean()),
                "ci_lo_vs_fusion": float("nan"),
                "ci_hi_vs_fusion": float("nan"),
            })

    # Compare 3 neutral LLM Arch 4 models on LC_Pilot250 vs Non-LLM Hard+Text Fusion
    fus_lc_df = pd.DataFrame({
        "case_id": lc_p_sub["case_id"].astype(str),
        "y_true": lc_p_sub["y_true"].astype(int),
        "rec_fus": np.where(lc_p_sub["p_fusion"].to_numpy(float) < TAU_BASE, "Approve", "Hold"),
    })
    for mod in ["Qwen3-8B", "Phi-4-14B", "Llama-3.1-8B"]:
        df = core_dfs[("LendingClub", mod)]
        m0 = df.loc[(df["output_order"] == "estimate_first") & (df["condition"] == "M0") & (df["architecture"] == "arch1")].copy()
        m0["rec_a4"] = np.where(m0["p_verb"].astype(float) < TAU_BASE, "Approve", "Hold")
        cal = evaluate_prob_predictions(m0["y_true"].to_numpy(int), m0["p_verb"].to_numpy(float))
        ci = _paired_loss_diff(m0, fus_lc_df, "rec_a4", "rec_fus", k=5.0, n_boot=n_boot)
        rows.append({
            "benchmark": "LC_Pilot250",
            "model": f"Hybrid LLM Arch 4 ({mod})",
            "n": int(len(m0)),
            "roc_auc": float(cal["roc_auc"]),
            "brier": float(cal["brier"]),
            "ece_10": float(cal["ece_10"]),
            "loss_k5": float(ci["loss_a"]),
            "diff_vs_fusion_k5": float(ci["diff"]),
            "ci_lo_vs_fusion": float(ci["ci_lo"]),
            "ci_hi_vs_fusion": float(ci["ci_hi"]),
        })

    # --- 2) SEC EDGAR (cached train 10-K narratives -> test pilot 250 & scale 600) ---
    # Reconstruct exact cached train 10-K texts from local data/raw/sec_edgar/html_text (zero network!)
    from scripts.prepare_sec_edgar import _fetch_narratives_for_df
    from src.data_lendingclub import stratified_sample_cases
    from src.data_sec_edgar import fetch_cik_ticker_map

    fsds_dir = ROOT / "data/raw/sec_edgar/fsds"
    events_dir = ROOT / "data/raw/sec_edgar/events"
    html_dir = ROOT / "data/raw/sec_edgar/html_text"
    frames = []
    for q in ["2021q1", "2022q1", "2023q1"]:
        q_df = extract_10k_financials_from_fsds(fsds_dir / f"{q}.zip")
        q_df["source_quarter"] = q
        frames.append(q_df)
    tr_filings = pd.concat(frames, ignore_index=True).sort_values("filed_dt").drop_duplicates(subset=["adsh"]).reset_index(drop=True)
    events = {
        "item103": fetch_efts_events("item103", "8-K", '"Item 1.03"', 2020, "2026-09-30", events_dir, required_item="1.03"),
        "item204": fetch_efts_events("item204", "8-K", '"Item 2.04"', 2020, "2026-09-30", events_dir, required_item="2.04"),
        "item301": fetch_efts_events("item301", "8-K", '"Item 3.01"', 2020, "2026-09-30", events_dir, required_item="3.01"),
        "going_concern": fetch_efts_events(
            "going_concern", "10-K", '"substantial doubt about its ability to continue as a going concern"', 2020, "2026-09-30", events_dir, required_item=None
        ),
    }
    tr_uni = apply_leveraged_underwriting_frame(attach_distress_labels(tr_filings, events, horizon_days=548, include_item301_in_target=True))
    # Only use already-cached local HTML files (zero network calls!)
    cached_adsh = {p.stem for p in html_dir.glob("*.txt")}
    tr_cached = tr_uni.loc[tr_uni["adsh"].astype(str).isin(cached_adsh)].copy().reset_index(drop=True)
    ticker_map = fetch_cik_ticker_map(events_dir)
    tr_with_txt = _fetch_narratives_for_df(tr_cached, html_dir, ticker_map, max_words=420, min_words=60, label="sec_tr_cached")

    sec_900_df = pd.DataFrame(load_cases_jsonl(ROOT / "data/processed/sec_edgar_full_900.jsonl"))
    # Fit Hard+Text fusion strictly using train_uni (for Hard p_ml on train_with_txt via CV) + train_with_txt (for Text + Meta)
    # Specifically: obtain out-of-fold Hard p_ml from full tr_uni (matching original ML-Anchor training power!)
    # and out-of-fold Text p_text on tr_with_txt, then fit logistic stacker on tr_with_txt!
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_tr_all = tr_uni["y_true"].to_numpy(int)
    oof_hard_uni = np.zeros(len(tr_uni), dtype=float)
    for ti, vi in cv5.split(tr_uni, y_tr_all):
        fa = fit_ml_anchor_and_text_baseline(
            tr_uni.iloc[ti].reset_index(drop=True),
            tr_uni.iloc[vi].reset_index(drop=True),
            ml_backend="auto", seed=42,
            numeric_features=SEC_HARD_NUMERIC_FEATURES, categorical_features=SEC_HARD_CATEGORICAL_FEATURES, fit_text_model=False,
        )
        oof_hard_uni[vi] = fa.p_ml_test
    oof_hard_map = dict(zip(tr_uni["adsh"].astype(str), oof_hard_uni))

    y_tr_txt = tr_with_txt["y_true"].to_numpy(int)
    oof_txt_sec = np.zeros(len(tr_with_txt), dtype=float)
    for ti, vi in cv5.split(tr_with_txt, y_tr_txt):
        ft = fit_ml_anchor_and_text_baseline(
            tr_with_txt.iloc[ti].reset_index(drop=True),
            tr_with_txt.iloc[vi].reset_index(drop=True),
            ml_backend="auto", seed=42,
            numeric_features=SEC_HARD_NUMERIC_FEATURES, categorical_features=SEC_HARD_CATEGORICAL_FEATURES, text_col="desc_clean", fit_text_model=True,
        )
        oof_txt_sec[vi] = ft.p_text_test

    eps = 1e-4
    hard_on_trtxt = np.array([oof_hard_map[str(a)] for a in tr_with_txt["adsh"]], dtype=float)
    X_meta_tr_s = np.column_stack([sp_logit(np.clip(hard_on_trtxt, eps, 1 - eps)), sp_logit(np.clip(oof_txt_sec, eps, 1 - eps))])
    X_meta_te_s = np.column_stack([
        sp_logit(np.clip(sec_900_df["p_ml"].to_numpy(float), eps, 1 - eps)),
        sp_logit(np.clip(sec_900_df["p_text"].to_numpy(float), eps, 1 - eps)),
    ])
    meta_s = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    meta_s.fit(X_meta_tr_s, y_tr_txt)
    sec_900_df["p_fusion"] = meta_s.predict_proba(X_meta_te_s)[:, 1]

    sec_pilot_ids = {str(r["case_id"]) for r in load_cases_jsonl(ROOT / "data/processed/sec_edgar_pilot_250.jsonl")}
    sec_250_df = sec_900_df.loc[sec_900_df["case_id"].isin(sec_pilot_ids)].copy().reset_index(drop=True)
    sec_600_df = sec_900_df.iloc[:600].copy().reset_index(drop=True)

    for split_name, sub_df in [("SEC_Pilot250", sec_250_df), ("SEC_Scale600", sec_600_df)]:
        y = sub_df["y_true"].to_numpy(int)
        for label, col in [
            ("ML-Anchor (Hard Only)", "p_ml"),
            ("Text-Only (TF-IDF)", "p_text"),
            ("Non-LLM Hard+Text Fusion", "p_fusion"),
        ]:
            p = sub_df[col].to_numpy(float)
            cal = evaluate_prob_predictions(y, p)
            l5 = float(_case_loss_vec(y, p < TAU_BASE, 5.0).mean())
            rows.append({
                "benchmark": split_name,
                "model": label,
                "n": int(len(y)),
                "roc_auc": float(cal["roc_auc"]),
                "brier": float(cal["brier"]),
                "ece_10": float(cal["ece_10"]),
                "loss_k5": l5,
                "diff_vs_fusion_k5": float(l5 - _case_loss_vec(y, sub_df["p_fusion"].to_numpy(float) < TAU_BASE, 5.0).mean()),
                "ci_lo_vs_fusion": float("nan"),
                "ci_hi_vs_fusion": float("nan"),
            })

    fus_s250 = pd.DataFrame({
        "case_id": sec_250_df["case_id"].astype(str),
        "y_true": sec_250_df["y_true"].astype(int),
        "rec_fus": np.where(sec_250_df["p_fusion"].to_numpy(float) < TAU_BASE, "Approve", "Hold"),
    })
    for mod in ["Qwen3-8B", "Phi-4-14B", "Llama-3.1-8B"]:
        df = core_dfs[("SEC_EDGAR", mod)]
        m0 = df.loc[(df["output_order"] == "estimate_first") & (df["condition"] == "M0") & (df["architecture"] == "arch1")].copy()
        m0["rec_a4"] = np.where(m0["p_verb"].astype(float) < TAU_BASE, "Approve", "Hold")
        m0["rec_m0"] = m0["recommendation"].fillna("Hold").astype(str)
        cal = evaluate_prob_predictions(m0["y_true"].to_numpy(int), m0["p_verb"].to_numpy(float))
        ci_a4 = _paired_loss_diff(m0, fus_s250, "rec_a4", "rec_fus", k=5.0, n_boot=n_boot)
        ci_m0 = _paired_loss_diff(m0, fus_s250, "rec_m0", "rec_fus", k=5.0, n_boot=n_boot)
        rows.append({
            "benchmark": "SEC_Pilot250",
            "model": f"Hybrid LLM Arch 4 ({mod})",
            "n": int(len(m0)),
            "roc_auc": float(cal["roc_auc"]),
            "brier": float(cal["brier"]),
            "ece_10": float(cal["ece_10"]),
            "loss_k5": float(ci_a4["loss_a"]),
            "diff_vs_fusion_k5": float(ci_a4["diff"]),
            "ci_lo_vs_fusion": float(ci_a4["ci_lo"]),
            "ci_hi_vs_fusion": float(ci_a4["ci_hi"]),
        })
        rows.append({
            "benchmark": "SEC_Pilot250",
            "model": f"Hybrid LLM M0 Raw ({mod})",
            "n": int(len(m0)),
            "roc_auc": float(cal["roc_auc"]),
            "brier": float(cal["brier"]),
            "ece_10": float(cal["ece_10"]),
            "loss_k5": float(ci_m0["loss_a"]),
            "diff_vs_fusion_k5": float(ci_m0["diff"]),
            "ci_lo_vs_fusion": float(ci_m0["ci_lo"]),
            "ci_hi_vs_fusion": float(ci_m0["ci_hi"]),
        })

    if df_sec600 is not None:
        fus_s600 = pd.DataFrame({
            "case_id": sec_600_df["case_id"].astype(str),
            "y_true": sec_600_df["y_true"].astype(int),
            "rec_fus": np.where(sec_600_df["p_fusion"].to_numpy(float) < TAU_BASE, "Approve", "Hold"),
        })
        m0_600 = df_sec600.loc[(df_sec600["output_order"] == "estimate_first") & (df_sec600["condition"] == "M0") & (df_sec600["architecture"] == "arch1")].copy()
        m0_600["rec_a4"] = np.where(m0_600["p_verb"].astype(float) < TAU_BASE, "Approve", "Hold")
        m0_600["rec_m0"] = m0_600["recommendation"].fillna("Hold").astype(str)
        cal = evaluate_prob_predictions(m0_600["y_true"].to_numpy(int), m0_600["p_verb"].to_numpy(float))
        for tag, rcol in [("Hybrid LLM Arch 4 (Qwen3-8B)", "rec_a4"), ("Hybrid LLM M0 Raw (Qwen3-8B)", "rec_m0")]:
            ci = _paired_loss_diff(m0_600, fus_s600, rcol, "rec_fus", k=5.0, n_boot=n_boot)
            rows.append({
                "benchmark": "SEC_Scale600",
                "model": tag,
                "n": int(len(m0_600)),
                "roc_auc": float(cal["roc_auc"]),
                "brier": float(cal["brier"]),
                "ece_10": float(cal["ece_10"]),
                "loss_k5": float(ci["loss_a"]),
                "diff_vs_fusion_k5": float(ci["diff"]),
                "ci_lo_vs_fusion": float(ci["ci_lo"]),
                "ci_hi_vs_fusion": float(ci["ci_hi"]),
            })

    return pd.DataFrame(rows)


def run_audit7_metadata(core_dfs: Dict[Tuple[str, str], pd.DataFrame], df_sec600: Optional[pd.DataFrame]) -> Dict[str, object]:
    """Major 9 & Minor 4.1: Exact model_revision hashes, token stats, parse stats, 12 masked words."""
    models_info: Dict[str, object] = {}
    all_sets = list(core_dfs.items())
    if df_sec600 is not None:
        all_sets.append((("SEC_EDGAR_600", "Qwen3-8B"), df_sec600))
    for (dom, mod), df in all_sets:
        models_info[f"{dom}__{mod}"] = {
            "hf_model_ids": sorted(df["model_id"].dropna().astype(str).unique().tolist()),
            "model_revisions": sorted(df["model_revision"].dropna().astype(str).unique().tolist()),
            "n_rows": int(len(df)),
            "parse_failed_n": int((df["parse_status"] == "failed").sum()),
            "parse_ok_rate": float((df["parse_status"] != "failed").mean()),
            "gen_tokens_median": float(df["gen_token_count"].median()),
            "gen_tokens_p95": float(df["gen_token_count"].quantile(0.95)),
            "finish_length_n": int((df["finish_reason"] == "length").sum()),
        }
    return {
        "strict_register_12_terms_regex": STRICT_REGISTER_RE.pattern,
        "models": models_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-CPU comprehensive peer-review audit reanalysis.")
    parser.add_argument("--input_dir", type=Path, default=ROOT / "outputs" / "drive_backup")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "reviewer_audit_cpu")
    parser.add_argument("--n_boot", type=int, default=5000)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    core_specs = [
        ("LendingClub", "Qwen3-8B", "pilot250_qwen3-8b_ml_anchored.jsonl"),
        ("LendingClub", "Phi-4-14B", "pilot250_phi-4_ml_anchored.jsonl"),
        ("LendingClub", "Llama-3.1-8B", "pilot250_llama31-8b_ml_anchored.jsonl"),
        ("SEC_EDGAR", "Qwen3-8B", "pilot250_sec_qwen3-8b_ml_anchored.jsonl"),
        ("SEC_EDGAR", "Phi-4-14B", "pilot250_sec_phi-4_ml_anchored.jsonl"),
        ("SEC_EDGAR", "Llama-3.1-8B", "pilot250_sec_llama31-8b_ml_anchored.jsonl"),
    ]
    core_dfs: Dict[Tuple[str, str], pd.DataFrame] = {}
    for dom, mod, fname in core_specs:
        core_dfs[(dom, mod)] = load_dedup_jsonl(args.input_dir / fname)

    sec600_path = args.input_dir / "full600_sec_qwen3-8b_ml_anchored.jsonl"
    df_sec600 = load_dedup_jsonl(sec600_path) if sec600_path.exists() else None

    print("[1/7] Running Audit 1: M0 reconciliation, Arch 4(tau*(k)), M5 fallback, paired CIs...")
    df_a1 = run_audit1_economic(core_dfs, df_sec600, args.n_boot)
    df_a1.to_csv(args.out_dir / "audit1_m0_and_economic_cis.csv", index=False)

    print("[2/7] Running Audit 2: Binary-token probe yes_no_mass & AUC/Brier validity...")
    df_a2 = run_audit2_logit_probe(core_dfs)
    df_a2.to_csv(args.out_dir / "audit2_logit_probe_validity.csv", index=False)

    print("[3/7] Running Audit 3: IsoExp exact-match, Evidence-Unit selective citation & Hydra length control...")
    df_a3, examples = run_audit3_explanations(core_dfs, args.n_boot)
    df_a3.to_csv(args.out_dir / "audit3_explanation_evidence_and_hydra.csv", index=False)
    (args.out_dir / "audit3_case_examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")

    print("[4/7] Running Audit 4: SEC 2021-22Q1 point-in-time ML-Anchor, CIK overlap & Y_strict losses...")
    df_a4, pit_summary = run_audit4_sec_pit_and_ystrict(core_dfs, df_sec600, args.n_boot)
    df_a4.to_csv(args.out_dir / "audit4_sec_y_strict_losses.csv", index=False)
    (args.out_dir / "audit4_sec_pit_summary.json").write_text(json.dumps(pit_summary, indent=2), encoding="utf-8")

    print("[5/7] Running Audit 5: Per-template effects & Role x Template interaction tests...")
    df_a5 = run_audit5_templates(core_dfs, args.n_boot)
    df_a5.to_csv(args.out_dir / "audit5_template_interactions.csv", index=False)

    print("[6/7] Running Audit 6: Out-of-time Non-LLM Hard+Text Fusion baselines...")
    df_a6 = run_audit6_non_llm_fusion(core_dfs, df_sec600, args.n_boot)
    df_a6.to_csv(args.out_dir / "audit6_non_llm_hard_text_fusion.csv", index=False)

    print("[7/7] Running Audit 7: Exact model revisions & reproducibility metadata...")
    meta = run_audit7_metadata(core_dfs, df_sec600)
    (args.out_dir / "audit7_reproducibility_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== AUDIT 1 SUMMARY (M0 Inconsistency, Fixed vs Reopt Arch 4, Paired CIs) ===")
    cols1 = [
        "domain", "model", "scope", "m0_inconsistency_rate",
        "ml_loss_k5", "m0_fixed_k5", "a1_worst_fixed_k5", "a3_worst_fixed_k5", "a4_fixed_k5",
        "a4_minus_a3worst_diff_k5", "a4_minus_a3worst_ci_lo", "a4_minus_a3worst_ci_hi",
        "a4_fixed_k10", "a4_reopt_k10", "ml_loss_k10",
    ]
    print(df_a1[cols1].to_string(index=False))

    print("\n=== AUDIT 2 SUMMARY (Binary-Token Probe Validity on M0 & M3_FULL) ===")
    print(df_a2.loc[df_a2["condition"].isin(["M0", "M1"])].to_string(index=False))

    print("\n=== AUDIT 3 SUMMARY (Arch 4-RoleExp & Arch 4-IsoExp Evidence & Length Audit) ===")
    cols3 = [
        "domain", "model", "architecture", "exact_match_rate",
        "length_only_auc", "equal_len_truncated_tfidf_auc",
        "ev_balance_diff_mean", "ev_balance_diff_p",
        "framing_cue_diff_mean", "framing_cue_diff_p",
        "framing_diff_on_approve", "framing_p_on_approve",
        "framing_diff_on_hold", "framing_p_on_hold",
    ]
    print(df_a3.loc[df_a3["architecture"].isin(["arch3_stage2", "arch4_role_exp", "arch4_iso_exp"])][cols3].to_string(index=False))

    print("\n=== AUDIT 4A SUMMARY (SEC Point-in-Time 2021-22Q1 & CIK Overlap) ===")
    print(json.dumps(pit_summary, indent=2))

    print("\n=== AUDIT 4B SUMMARY (SEC Y_strict Losses & Paired CIs) ===")
    print(df_a4.to_string(index=False))

    print("\n=== AUDIT 5 SUMMARY (Role x Template Interaction Tests) ===")
    print(df_a5.to_string(index=False))

    print("\n=== AUDIT 6 SUMMARY (Non-LLM Hard+Text Fusion Baselines) ===")
    print(df_a6.to_string(index=False))


if __name__ == "__main__":
    main()
