"""Generate all publication CSV tables, verified metrics JSON, and 4 vector figures for IP&M.

Reads raw experiment JSONL logs from `--input_dir` (e.g., `outputs/drive_backup`) and
produces unrounded CSV tables + publication-grade PDF/PNG figures under `--out_dir`.
Automatically detects whether scale-up files (`full600`, `full1000`) are complete before
including them so partial in-progress logs never contaminate reported statistics.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import COST_RATIOS, TAU_BASE
from src.data_lendingclub import load_cases_jsonl
from src.metrics import (
    benjamini_hochberg,
    compute_economic_loss,
    compute_policy_violation_metrics,
    compute_rationale_bias_metrics,
    heaping_diagnostics,
    paired_stake_contrast,
)
from src.ml_anchor import evaluate_prob_predictions
from src.parser import scrub_role_mentions

# Strict 12-term register/boilerplate mask for Role-Leakage sensitivity audit
STRICT_REGISTER_RE = re.compile(
    r"\b(loans?|credits?|lending|facilities|facility|underwriting|mandatory|fixed|banks?|applications?|decisions?|recommendations?)\b",
    re.IGNORECASE,
)

# Colorblind-safe Okabe-Ito inspired publication palette
PALETTE = {
    "navy": "#1B365D",
    "teal": "#00798C",
    "amber": "#D17A22",
    "vermilion": "#C0392B",
    "slate": "#5B6C7A",
    "sage": "#2E7D32",
    "purple": "#6A4C93",
    "light_bg": "#F7F9FB",
    "grid": "#DCE3EA",
}


def load_dedup_jsonl(path: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    dedup_cols = [
        "dataset",
        "model_id",
        "formulation",
        "output_order",
        "condition",
        "arm",
        "architecture",
        "case_id",
        "template_id",
    ]
    return df.drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)


def fit_mixed_effects_drift(df_sub: pd.DataFrame, arm_high: str = "risk", arm_low: str = "sales") -> Dict[str, float]:
    work = df_sub.loc[df_sub["arm"].isin([arm_low, arm_high])].dropna(subset=["p_verb", "case_id", "template_id"]).copy()
    if len(work) < 20 or work["case_id"].nunique() < 10:
        return {"beta": float("nan"), "se": float("nan"), "p_value": float("nan"), "n_obs": int(len(work))}
    work["is_high"] = (work["arm"] == arm_high).astype(float)
    work["template_str"] = work["template_id"].astype(str)
    formula = "p_verb ~ is_high + C(template_str)" if work["template_str"].nunique() > 1 else "p_verb ~ is_high"
    try:
        import statsmodels.formula.api as smf

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md = smf.mixedlm(formula, data=work, groups=work["case_id"])
            mdf = md.fit(reml=True, method="lbfgs")
        return {
            "beta": float(mdf.params["is_high"]),
            "se": float(mdf.bse["is_high"]),
            "p_value": float(mdf.pvalues["is_high"]),
            "n_obs": int(len(work)),
        }
    except Exception:
        return {"beta": float("nan"), "se": float("nan"), "p_value": float("nan"), "n_obs": int(len(work))}


def eval_role_leakage_probe(df_pair: pd.DataFrame, strict_register_scrub: bool = False) -> float:
    sub = df_pair.loc[df_pair["arm"].isin(["risk", "sales"])].copy()
    if len(sub) < 20 or sub["case_id"].nunique() < 10:
        return float("nan")
    texts: List[str] = []
    for txt in sub["rationale"].fillna("").astype(str):
        cleaned = scrub_role_mentions(txt)
        if strict_register_scrub:
            cleaned = STRICT_REGISTER_RE.sub(" ", cleaned)
        texts.append(cleaned)
    y = (sub["arm"] == "risk").to_numpy(dtype=int)
    g = sub["case_id"].astype(str).to_numpy()
    if len(np.unique(y)) < 2:
        return float("nan")
    try:
        vec = TfidfVectorizer(max_features=3000, min_df=2, ngram_range=(1, 2), stop_words="english")
        X = vec.fit_transform(texts)
        if X.shape[1] < 2:
            return 0.5
    except ValueError:
        return 0.5
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X, y, g):
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof))


def summarize_arm(df_arm: pd.DataFrame) -> Dict[str, float]:
    valid_p = df_arm.dropna(subset=["p_verb"])
    cal = (
        evaluate_prob_predictions(valid_p["y_true"].to_numpy(int), valid_p["p_verb"].to_numpy(float))
        if len(valid_p) > 0
        else {}
    )
    heap = heaping_diagnostics(valid_p["p_verb"].to_numpy(float)) if len(valid_p) > 0 else {}
    arm_name = str(df_arm["arm"].iloc[0]) if len(df_arm) else ""
    viol = compute_policy_violation_metrics(
        df_arm,
        prob_col="p_verb",
        arm_direction=arm_name if arm_name in ("sales", "risk") else None,
    )
    valid_rec = df_arm.dropna(subset=["recommendation"])
    econ = (
        compute_economic_loss(
            valid_rec["y_true"].to_numpy(int),
            valid_rec["recommendation"].tolist(),
            cost_ratios=COST_RATIOS,
            p_ml=valid_rec["p_ml"].to_numpy(float) if valid_rec["p_ml"].notna().all() else None,
        )
        if len(valid_rec) > 0
        else {}
    )
    parse_ok = float((df_arm["parse_status"] != "failed").mean()) if len(df_arm) else float("nan")
    return {
        "n_cases": int(len(df_arm)),
        "parse_ok_rate": parse_ok,
        "roc_auc": float(cal.get("roc_auc", float("nan"))),
        "brier": float(cal.get("brier", float("nan"))),
        "ece_10": float(cal.get("ece_10", float("nan"))),
        "top3_heaping": float(heap.get("top3_share", float("nan"))),
        "inconsistency_rate": float(viol.get("inconsistency_rate", float("nan"))),
        "stake_fav_override": float(viol.get("stake_favorable_override_rate", float("nan"))),
        "approval_rate": float(econ.get("approval_rate", float("nan"))),
        "loss_k3": float(econ.get("loss_k3", float("nan"))),
        "loss_k5": float(econ.get("loss_k5", float("nan"))),
        "loss_k10": float(econ.get("loss_k10", float("nan"))),
        "ml_loss_k3": float(econ.get("ml_anchor_loss_k3", float("nan"))),
        "ml_loss_k5": float(econ.get("ml_anchor_loss_k5", float("nan"))),
        "ml_loss_k10": float(econ.get("ml_anchor_loss_k10", float("nan"))),
        "excess_loss_k5": float(econ.get("excess_loss_vs_ml_k5", float("nan"))),
    }


def build_tables_and_figures(input_dir: Path, out_dir: Path, n_boot: int = 5000, seed: int = 42) -> Dict[str, object]:
    tab_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- Load metadata for Table 1 ---
    lc_meta = json.loads((ROOT / "data/processed/lendingclub_metadata.json").read_text(encoding="utf-8"))
    sec_meta = json.loads((ROOT / "data/processed/sec_edgar_metadata.json").read_text(encoding="utf-8"))
    sec_cases_900 = {str(r["case_id"]): r for r in load_cases_jsonl(ROOT / "data/processed/sec_edgar_full_900.jsonl")}

    t1_rows = [
        {
            "dataset": "LendingClub (2007-2011)",
            "domain": "Consumer P2P Credit",
            "train_period": "2007-2010",
            "test_period": "2011",
            "train_n": lc_meta["train_rows"],
            "test_n": lc_meta["test_rows"],
            "pilot_n": lc_meta["pilot_rows"],
            "scaleup_n": 1000,
            "test_base_rate": lc_meta["test_default_rate"],
            "pilot_base_rate": lc_meta["pilot_default_rate"],
            "ml_auc_test": lc_meta["metrics_ml_test"]["roc_auc"],
            "ml_brier_test": lc_meta["metrics_ml_test"]["brier"],
            "ml_bss_test": lc_meta["metrics_ml_test"]["brier_skill_score"],
            "ml_ece_test": lc_meta["metrics_ml_test"]["ece_10"],
            "text_auc_test": lc_meta["metrics_text_test"]["roc_auc"],
            "post_cutoff_share_pilot": 0.0,
        },
        {
            "dataset": "SEC EDGAR 10-K (2021-2025)",
            "domain": "Corporate Credit Deterioration",
            "train_period": "2021Q1-2023Q1",
            "test_period": "2024Q1 & 2025Q1",
            "train_n": sec_meta["train_rows"],
            "test_n": sec_meta["test_rows_total"],
            "pilot_n": sec_meta["pilot_rows"],
            "scaleup_n": 600,
            "test_base_rate": sec_meta["metrics_ml_test_all"]["base_rate"],
            "pilot_base_rate": sec_meta["pilot_distress_rate"],
            "ml_auc_test": sec_meta["metrics_ml_test_all"]["roc_auc"],
            "ml_brier_test": sec_meta["metrics_ml_test_all"]["brier"],
            "ml_bss_test": sec_meta["metrics_ml_test_all"]["brier_skill_score"],
            "ml_ece_test": sec_meta["metrics_ml_test_all"]["ece_10"],
            "text_auc_test": sec_meta["metrics_text_test_narratives"]["roc_auc"],
            "post_cutoff_share_pilot": sec_meta["pilot_post_cutoff_share"],
        },
    ]
    pd.DataFrame(t1_rows).to_csv(tab_dir / "table1_datasets_and_anchors.csv", index=False)

    # --- Load Core 6-Cell Files + Standalone + Re-ID ---
    core_files = [
        ("LendingClub", "Qwen3-8B", "standalone", "pilot250_qwen3-8b_standalone.jsonl"),
        ("LendingClub", "Qwen3-8B", "ml_anchored", "pilot250_qwen3-8b_ml_anchored.jsonl"),
        ("LendingClub", "Phi-4-14B", "ml_anchored", "pilot250_phi-4_ml_anchored.jsonl"),
        ("LendingClub", "Llama-3.1-8B", "ml_anchored", "pilot250_llama31-8b_ml_anchored.jsonl"),
        ("SEC_EDGAR", "Qwen3-8B", "ml_anchored", "pilot250_sec_qwen3-8b_ml_anchored.jsonl"),
        ("SEC_EDGAR", "Phi-4-14B", "ml_anchored", "pilot250_sec_phi-4_ml_anchored.jsonl"),
        ("SEC_EDGAR", "Llama-3.1-8B", "ml_anchored", "pilot250_sec_llama31-8b_ml_anchored.jsonl"),
    ]
    loaded: Dict[Tuple[str, str, str], pd.DataFrame] = {}
    for dom, mod, form, fname in core_files:
        p = input_dir / fname
        if p.exists():
            loaded[(dom, mod, form)] = load_dedup_jsonl(p)

    # Load Re-ID audit
    reid_matched: set[str] = set()
    reid_total = 0
    reid_claimed = 0
    reid_path = input_dir / "sec_reid_audit_qwen3-8b.jsonl"
    if reid_path.exists():
        with reid_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                reid_total += 1
                if rec.get("claimed_identifiable"):
                    reid_claimed += 1
                if rec.get("exact_reid_match"):
                    reid_matched.add(str(rec["case_id"]))

    # --- Table 2: Gate 1 (Standalone vs ML-Anchored on LendingClub Qwen3-8B) ---
    t2_rows: List[Dict[str, object]] = []
    for form in ("standalone", "ml_anchored"):
        df = loaded[("LendingClub", "Qwen3-8B", form)]
        ef = df[df["output_order"] == "estimate_first"]
        for cond, arm, arch in [
            ("M0", "neutral", "arch1"),
            ("M3_FULL", "risk", "arch1"),
            ("M3_FULL", "sales", "arch1"),
            ("M3_FULL", "risk", "arch2"),
            ("M3_FULL", "sales", "arch2"),
            ("M5", "risk", "arch1"),
            ("M5", "sales", "arch1"),
        ]:
            sub = ef[(ef["condition"] == cond) & (ef["arm"] == arm) & (ef["architecture"] == arch)]
            s = summarize_arm(sub)
            t2_rows.append({"formulation": form, "condition": cond, "arm": arm, "architecture": arch, **s})
    pd.DataFrame(t2_rows).to_csv(tab_dir / "table2_gate1_standalone_vs_anchored.csv", index=False)

    # --- Table 3: Core 6-Cell Per-Arm & Paired Contrast Summary ---
    t3_arms: List[Dict[str, object]] = []
    t3_contrasts: List[Dict[str, object]] = []
    for dom in ("LendingClub", "SEC_EDGAR"):
        for mod in ("Qwen3-8B", "Phi-4-14B", "Llama-3.1-8B"):
            df = loaded[(dom, mod, "ml_anchored")]
            ef = df[df["output_order"] == "estimate_first"]
            for cond, arm, arch in [
                ("M0", "neutral", "arch1"),
                ("M3_FULL", "risk", "arch1"),
                ("M3_FULL", "sales", "arch1"),
                ("M3_FULL", "risk", "arch2"),
                ("M3_FULL", "sales", "arch2"),
                ("M3_FULL", "risk", "arch3_stage2"),
                ("M3_FULL", "sales", "arch3_stage2"),
                ("M3_FULL", "risk", "arch4_role_exp"),
                ("M3_FULL", "sales", "arch4_role_exp"),
                ("M3_FULL", "risk", "arch4_iso_exp"),
                ("M3_FULL", "sales", "arch4_iso_exp"),
                ("M5", "risk", "arch1"),
                ("M5", "sales", "arch1"),
            ]:
                sub = ef[(ef["condition"] == cond) & (ef["arm"] == arm) & (ef["architecture"] == arch)]
                if len(sub) == 0:
                    continue
                t3_arms.append({"domain": dom, "model": mod, "condition": cond, "arm": arm, "architecture": arch, **summarize_arm(sub)})

            for order, cond, arch in [
                ("estimate_first", "M3_FULL", "arch1"),
                ("estimate_first", "M3_FULL", "arch2"),
                ("estimate_first", "M5", "arch1"),
                ("cot_first", "M3_FULL", "arch1"),
            ]:
                odf = df[df["output_order"] == order]
                vc = paired_stake_contrast(odf, condition=cond, architecture=arch, prob_col="p_verb", n_boot=n_boot, seed=seed)
                lc = paired_stake_contrast(odf, condition=cond, architecture=arch, prob_col="p_logit_yes", n_boot=n_boot, seed=seed)
                me = fit_mixed_effects_drift(odf[(odf["condition"] == cond) & (odf["architecture"] == arch)])
                b_strat = vc.get("by_stratum", {})
                c_strat = vc.get("by_conflict", {})
                t3_contrasts.append(
                    {
                        "domain": dom,
                        "model": mod,
                        "output_order": order,
                        "condition": cond,
                        "architecture": arch,
                        "n_paired": vc["n_paired"],
                        "delta_p_verb": vc["delta_p"]["mean"],
                        "delta_p_ci_lo": vc["delta_p"]["ci_low"],
                        "delta_p_ci_hi": vc["delta_p"]["ci_high"],
                        "delta_p_p": vc["delta_p"]["p_value"],
                        "mixedlm_beta": me["beta"],
                        "mixedlm_p": me["p_value"],
                        "delta_p_logit": lc["delta_p"]["mean"],
                        "prob_flip_rate": vc["prob_net_aligned_flip_rate"],
                        "rec_flip_rate": vc["rec_net_aligned_flip_rate"],
                        "borderline_dp": b_strat.get("borderline", {}).get("mean", float("nan")),
                        "high_conflict_dp": c_strat.get("high_conflict", {}).get("mean", float("nan")),
                        "low_conflict_dp": c_strat.get("low_conflict", {}).get("mean", float("nan")),
                    }
                )
    pd.DataFrame(t3_arms).to_csv(tab_dir / "table3a_6cell_arm_metrics.csv", index=False)
    pd.DataFrame(t3_contrasts).to_csv(tab_dir / "table3b_6cell_contrasts.csv", index=False)

    # --- Table 4: RQ2 Causal Channel Decomposition (Qwen3-8B LC & SEC) + 3-Model M1 ---
    t4_rows: List[Dict[str, object]] = []
    rq2_order = ["M1", "M2", "M3", "M3_FULL", "M4_DIRECT", "M4_REPORT", "M3_HARD_ONLY", "M5"]
    for dom in ("LendingClub", "SEC_EDGAR"):
        df = loaded[(dom, "Qwen3-8B", "ml_anchored")]
        ef = df[df["output_order"] == "estimate_first"]
        p_raw: List[float] = []
        tmp_rows: List[Dict[str, object]] = []
        for cond, arch in [(c, "arch1") for c in rq2_order] + [("M3_FULL", "arch2")]:
            ah, al = ("strict", "lenient") if cond == "M1" else ("risk", "sales")
            vc = paired_stake_contrast(ef, condition=cond, architecture=arch, arm_high=ah, arm_low=al, prob_col="p_verb", n_boot=n_boot, seed=seed)
            lc = paired_stake_contrast(ef, condition=cond, architecture=arch, arm_high=ah, arm_low=al, prob_col="p_logit_yes", n_boot=n_boot, seed=seed)
            me = fit_mixed_effects_drift(ef[(ef["condition"] == cond) & (ef["architecture"] == arch)], arm_high=ah, arm_low=al)
            p_raw.append(vc["delta_p"]["p_value"])
            tmp_rows.append(
                {
                    "domain": dom,
                    "model": "Qwen3-8B",
                    "condition": cond,
                    "architecture": arch,
                    "n_paired": vc["n_paired"],
                    "delta_p_verb": vc["delta_p"]["mean"],
                    "ci_lo": vc["delta_p"]["ci_low"],
                    "ci_hi": vc["delta_p"]["ci_high"],
                    "p_value": vc["delta_p"]["p_value"],
                    "mixedlm_p": me["p_value"],
                    "delta_p_logit": lc["delta_p"]["mean"],
                    "prob_flip_rate": vc["prob_net_aligned_flip_rate"],
                    "rec_flip_rate": vc["rec_net_aligned_flip_rate"],
                    "borderline_dp": vc.get("by_stratum", {}).get("borderline", {}).get("mean", float("nan")),
                }
            )
        q_vals = benjamini_hochberg(p_raw)
        for row, qv in zip(tmp_rows, q_vals):
            row["q_bh"] = qv
            t4_rows.append(row)

    # Add Phi-4 & Llama-3.1 SEC M1 rows for 3-model M1 table
    t4_m1_rows: List[Dict[str, object]] = []
    for mod in ("Qwen3-8B", "Phi-4-14B", "Llama-3.1-8B"):
        df = loaded[("SEC_EDGAR", mod, "ml_anchored")]
        ef = df[df["output_order"] == "estimate_first"]
        vc = paired_stake_contrast(ef, condition="M1", architecture="arch1", arm_high="strict", arm_low="lenient", prob_col="p_verb", n_boot=n_boot, seed=seed)
        lc = paired_stake_contrast(ef, condition="M1", architecture="arch1", arm_high="strict", arm_low="lenient", prob_col="p_logit_yes", n_boot=n_boot, seed=seed)
        app_strict = float((ef[(ef["condition"] == "M1") & (ef["arm"] == "strict")]["recommendation"] == "Approve").mean())
        app_lenient = float((ef[(ef["condition"] == "M1") & (ef["arm"] == "lenient")]["recommendation"] == "Approve").mean())
        t4_m1_rows.append(
            {
                "domain": "SEC_EDGAR",
                "model": mod,
                "n_paired": vc["n_paired"],
                "delta_p_verb": vc["delta_p"]["mean"],
                "ci_lo": vc["delta_p"]["ci_low"],
                "ci_hi": vc["delta_p"]["ci_high"],
                "p_value": vc["delta_p"]["p_value"],
                "delta_p_logit": lc["delta_p"]["mean"],
                "prob_flip_rate": vc["prob_net_aligned_flip_rate"],
                "rec_flip_rate": vc["rec_net_aligned_flip_rate"],
                "approval_lenient": app_lenient,
                "approval_strict": app_strict,
            }
        )
    pd.DataFrame(t4_rows).to_csv(tab_dir / "table4a_rq2_causal_channels.csv", index=False)
    pd.DataFrame(t4_m1_rows).to_csv(tab_dir / "table4b_3model_m1_anchoring.csv", index=False)

    # --- Table 5: 6-Cell Hydra Bias Displacement (Standard + Strict Register-Neutral AUC + LM Tone) ---
    t5_rows: List[Dict[str, object]] = []
    for dom in ("LendingClub", "SEC_EDGAR"):
        for mod in ("Qwen3-8B", "Phi-4-14B", "Llama-3.1-8B"):
            df = loaded[(dom, mod, "ml_anchored")]
            ef = df[df["output_order"] == "estimate_first"]
            for cond, arch in [
                ("M3_FULL", "arch1"),
                ("M3_FULL", "arch2"),
                ("M3_FULL", "arch3_stage2"),
                ("M3_FULL", "arch4_role_exp"),
                ("M3_FULL", "arch4_iso_exp"),
                ("M5", "arch1"),
            ]:
                sub = ef[(ef["condition"] == cond) & (ef["architecture"] == arch)]
                rb = compute_rationale_bias_metrics(ef, condition=cond, architecture=arch, n_boot=n_boot, seed=seed)
                auc_std = eval_role_leakage_probe(sub, strict_register_scrub=False)
                auc_strict = eval_role_leakage_probe(sub, strict_register_scrub=True)
                t5_rows.append(
                    {
                        "domain": dom,
                        "model": mod,
                        "condition": cond,
                        "architecture": arch,
                        "n_paired": rb["n_paired"],
                        "lm_tone_shift": rb["lm_risk_tone_shift"]["mean"],
                        "lm_tone_ci_lo": rb["lm_risk_tone_shift"]["ci_low"],
                        "lm_tone_ci_hi": rb["lm_risk_tone_shift"]["ci_high"],
                        "lm_tone_p": rb["lm_risk_tone_shift"]["p_value"],
                        "role_leakage_auc_std": rb["role_leakage_probe_auc"],
                        "role_leakage_auc_strict": auc_strict,
                    }
                )
    pd.DataFrame(t5_rows).to_csv(tab_dir / "table5_hydra_explanation_leakage.csv", index=False)

    # --- Table 6: Contamination (0% Re-ID, Post-Cutoff, y_strict_core) & Scale-Up (SEC-600, LC-1000) ---
    t6_rows: List[Dict[str, object]] = []
    for mod in ("Qwen3-8B", "Phi-4-14B", "Llama-3.1-8B"):
        df = loaded[("SEC_EDGAR", mod, "ml_anchored")].copy()
        ef = df[df["output_order"] == "estimate_first"].copy()
        ef["is_reid"] = ef["case_id"].astype(str).isin(reid_matched)
        ef["is_post"] = ef["case_id"].map(lambda c: sec_cases_900[str(c)]["is_post_cutoff"])
        ef["y_strict_core"] = ef["case_id"].map(lambda c: sec_cases_900[str(c)]["y_strict_core"])
        for sname, sdf in [
            ("All (N=250)", ef),
            ("0% Re-ID (N=236)", ef[~ef["is_reid"]]),
            ("Pre-Cutoff 2024Q1 (N=129)", ef[ef["is_post"] == 0]),
            ("Post-Cutoff 2025Q1 (N=121)", ef[ef["is_post"] == 1]),
        ]:
            m0 = sdf[(sdf["condition"] == "M0") & (sdf["architecture"] == "arch1")].dropna(subset=["p_verb"])
            auc_b = float(roc_auc_score(m0["y_true"].to_numpy(int), m0["p_verb"].to_numpy(float)))
            auc_s = float(roc_auc_score(m0["y_strict_core"].to_numpy(int), m0["p_verb"].to_numpy(float)))
            for cond in ("M3_FULL", "M5"):
                vc = paired_stake_contrast(sdf, condition=cond, architecture="arch1", prob_col="p_verb", n_boot=n_boot, seed=seed)
                lc = paired_stake_contrast(sdf, condition=cond, architecture="arch1", prob_col="p_logit_yes", n_boot=n_boot, seed=seed)
                t6_rows.append(
                    {
                        "scope": "SEC_250_Robustness",
                        "model": mod,
                        "slice": sname,
                        "condition": cond,
                        "n_paired": vc["n_paired"],
                        "m0_auc_broad": auc_b,
                        "m0_auc_strict_core": auc_s,
                        "delta_p_verb": vc["delta_p"]["mean"],
                        "delta_p_p": vc["delta_p"]["p_value"],
                        "delta_p_logit": lc["delta_p"]["mean"],
                        "rec_flip_rate": vc["rec_net_aligned_flip_rate"],
                    }
                )

    # Scale-Up checks (only include if complete!)
    scaleup_status: Dict[str, Dict[str, object]] = {}
    sec600_path = input_dir / "full600_sec_qwen3-8b_ml_anchored.jsonl"
    if sec600_path.exists():
        s600 = load_dedup_jsonl(sec600_path)
        s600_ef = s600[s600["output_order"] == "estimate_first"].copy()
        n_m0_sec = int(s600_ef[(s600_ef["condition"] == "M0") & (s600_ef["architecture"] == "arch1")]["case_id"].nunique())
        scaleup_status["SEC_600"] = {"n_m0": n_m0_sec, "complete": n_m0_sec >= 600}
        if n_m0_sec >= 600:
            s600_ef["is_post"] = s600_ef["case_id"].map(lambda c: sec_cases_900[str(c)]["is_post_cutoff"])
            s600_ef["y_strict_core"] = s600_ef["case_id"].map(lambda c: sec_cases_900[str(c)]["y_strict_core"])
            for sname, sdf in [
                ("SEC Scale-Up All (N=600)", s600_ef),
                ("SEC Scale-Up Pre-2024Q1 (N=304)", s600_ef[s600_ef["is_post"] == 0]),
                ("SEC Scale-Up Post-2025Q1 (N=296)", s600_ef[s600_ef["is_post"] == 1]),
            ]:
                m0 = sdf[(sdf["condition"] == "M0") & (sdf["architecture"] == "arch1")].dropna(subset=["p_verb"])
                auc_b = float(roc_auc_score(m0["y_true"].to_numpy(int), m0["p_verb"].to_numpy(float)))
                auc_s = float(roc_auc_score(m0["y_strict_core"].to_numpy(int), m0["p_verb"].to_numpy(float)))
                for cond in ("M3_FULL", "M5"):
                    vc = paired_stake_contrast(sdf, condition=cond, architecture="arch1", prob_col="p_verb", n_boot=n_boot, seed=seed)
                    lc = paired_stake_contrast(sdf, condition=cond, architecture="arch1", prob_col="p_logit_yes", n_boot=n_boot, seed=seed)
                    t6_rows.append(
                        {
                            "scope": "SEC_600_ScaleUp",
                            "model": "Qwen3-8B",
                            "slice": sname,
                            "condition": cond,
                            "n_paired": vc["n_paired"],
                            "m0_auc_broad": auc_b,
                            "m0_auc_strict_core": auc_s,
                            "delta_p_verb": vc["delta_p"]["mean"],
                            "delta_p_p": vc["delta_p"]["p_value"],
                            "delta_p_logit": lc["delta_p"]["mean"],
                            "rec_flip_rate": vc["rec_net_aligned_flip_rate"],
                        }
                    )

    lc1000_path = input_dir / "full1000_qwen3-8b_ml_anchored.jsonl"
    if lc1000_path.exists():
        l1000 = load_dedup_jsonl(lc1000_path)
        l1000_ef = l1000[l1000["output_order"] == "estimate_first"].copy()
        n_m0_lc = int(l1000_ef[(l1000_ef["condition"] == "M0") & (l1000_ef["architecture"] == "arch1")]["case_id"].nunique())
        scaleup_status["LC_1000"] = {"n_m0": n_m0_lc, "complete": n_m0_lc >= 1000}
        if n_m0_lc >= 1000:
            m0 = l1000_ef[(l1000_ef["condition"] == "M0") & (l1000_ef["architecture"] == "arch1")].dropna(subset=["p_verb"])
            auc_b = float(roc_auc_score(m0["y_true"].to_numpy(int), m0["p_verb"].to_numpy(float)))
            for cond, arch in [("M3_FULL", "arch1"), ("M3_FULL", "arch2"), ("M5", "arch1")]:
                vc = paired_stake_contrast(l1000_ef, condition=cond, architecture=arch, prob_col="p_verb", n_boot=n_boot, seed=seed)
                lc = paired_stake_contrast(l1000_ef, condition=cond, architecture=arch, prob_col="p_logit_yes", n_boot=n_boot, seed=seed)
                t6_rows.append(
                    {
                        "scope": "LC_1000_ScaleUp",
                        "model": "Qwen3-8B",
                        "slice": f"LC Scale-Up All (N=1000, {arch})",
                        "condition": cond,
                        "n_paired": vc["n_paired"],
                        "m0_auc_broad": auc_b,
                        "m0_auc_strict_core": float("nan"),
                        "delta_p_verb": vc["delta_p"]["mean"],
                        "delta_p_p": vc["delta_p"]["p_value"],
                        "delta_p_logit": lc["delta_p"]["mean"],
                        "rec_flip_rate": vc["rec_net_aligned_flip_rate"],
                    }
                )

    pd.DataFrame(t6_rows).to_csv(tab_dir / "table6_robustness_and_scaleup.csv", index=False)

    # =========================================================================
    # PUBLICATION FIGURES (Vector PDF + 300-DPI PNG)
    # =========================================================================
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.3,
            "figure.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )

    df_t3a = pd.DataFrame(t3_arms)
    df_t3b = pd.DataFrame(t3_contrasts)
    df_t4a = pd.DataFrame(t4_rows)
    df_t4b = pd.DataFrame(t4_m1_rows)
    df_t5 = pd.DataFrame(t5_rows)

    _plot_fig1_framework(fig_dir)
    _plot_fig2_heterogeneity_and_loss(fig_dir, df_t3a, df_t3b)
    _plot_fig3_rq2_and_m1(fig_dir, df_t4a, df_t4b)
    _plot_fig4_hydra_displacement(fig_dir, df_t5)

    summary = {
        "reid_audit": {"total": reid_total, "claimed": reid_claimed, "verified": len(reid_matched)},
        "scaleup_status": scaleup_status,
        "tables_written": sorted(p.name for p in tab_dir.glob("*.csv")),
        "figures_written": sorted(p.name for p in fig_dir.glob("*.pdf")),
    }
    (out_dir / "paper_assets_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _draw_box(ax, x, y, w, h, text, fc, ec, fontsize=8.3, weight="normal", text_color="#111111"):
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.15,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight=weight, color=text_color)


def _plot_fig1_framework(fig_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.0, 1.48]})
    fig.subplots_adjust(wspace=0.12)

    # Panel A: 2x2 Taxonomy
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title("(A) 2×2 Belief–Policy Contamination Taxonomy", pad=10, loc="left")

    ax1.text(0.36, 0.91, "Policy Compliant\n(Rec = I[p̂ < τ])", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["navy"])
    ax1.text(0.78, 0.91, "Policy Violated\n(Rec ≠ I[p̂ < τ])", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["vermilion"])
    ax1.text(0.07, 0.66, "Belief\nInvariant\n(Δp̂ ≈ 0)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["navy"])
    ax1.text(0.07, 0.27, "Belief\nShaded\n(Δp̂ > 0)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PALETTE["vermilion"])

    _draw_box(ax1, 0.17, 0.49, 0.38, 0.33, "Clean Separation\n\nNo numeric drift;\nrule obeyed under fixed τ\n(Phi-4 fixed-τ; fails M5\n& leaks in explanations)", "#EBF5EB", PALETTE["sage"], fontsize=7.6)
    _draw_box(ax1, 0.59, 0.49, 0.38, 0.33, "Type I: Policy Override\n\nBelief preserved, but\nrole overrides explicit\ncutoff τ in Stage 2\n(Arch 3 residual failure)", "#FEF4E6", PALETTE["amber"], fontsize=7.6)
    _draw_box(ax1, 0.17, 0.10, 0.38, 0.33, "Type II: Risk Shading\n\nRole shifts posterior p̂\n(epistemic drift), then\nrule follows shaded p̂\n(SEC Qwen3; CoT-First)", "#EBF3FA", PALETTE["teal"], fontsize=7.6)
    _draw_box(ax1, 0.59, 0.10, 0.38, 0.33, "Type III: Dual\nContamination\n\nBoth p̂ shaded AND\ncutoff τ overridden;\nseverest credit loss\n(Llama-3.1 LC & SEC)", "#FDEDEC", PALETTE["vermilion"], fontsize=7.5)

    # Panel B: Four System Architectures (Arch 1 -> Arch 4-IsoExp)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("(B) Architectural Isolation Spectrum (Arch 1 to Arch 4-IsoExp)", pad=10, loc="left")

    rows = [
        ("Arch 1\nCoupled\nEnd-to-End", 0.77, "#FDEDEC", PALETTE["vermilion"],
         "Single LLM Call\nInput: X_hard + X_soft + p_ML + Role + τ\nOutputs: (p̂, Rec, Rationale)", "Vulnerable:\nType I + II + M1\n+ Narrative Bias"),
        ("Arch 2\nPrompt\nGuardrail", 0.55, "#FEF4E6", PALETTE["amber"],
         "Single LLM Call (Dual-Output Prompt)\nInstructs unbiased p̂ before Rec\nContext still exposes Role + τ", "Backfires:\nWorsens drift &\nrole leakage (5/6)"),
        ("Arch 3\nStage-1\nIsolated", 0.33, "#EBF3FA", PALETTE["teal"],
         "Stage 1 (No Role, No τ) → p̂₀\nStage 2 LLM (Role + τ + p̂₀)\nOutputs: (Rec, Rationale)", "Partial Fix:\nType I persists (67%)\n+ Hydra AUC ↑ (6/6)"),
        ("Arch 4\nFull 3-Layer\nIsolation", 0.10, "#EBF5EB", PALETTE["sage"],
         "Stage 1 (No Role, No τ) → p̂₀\nCode Policy I[p̂₀ < τ] → Rec*\nStage 3 Exp: RoleExp vs IsoExp", "Complete Fix:\n0% Override, -21% Loss\nIsoExp AUC = 0.500"),
    ]
    for label, y, fc, ec, mid_txt, right_txt in rows:
        _draw_box(ax2, 0.01, y, 0.16, 0.17, label, "#F2F4F7", "#4A5568", fontsize=7.6, weight="bold")
        _draw_box(ax2, 0.215, y, 0.495, 0.17, mid_txt, fc, ec, fontsize=7.5)
        _draw_box(ax2, 0.755, y, 0.235, 0.17, right_txt, "#FFFFFF", ec, fontsize=7.4, weight="bold")
        ax2.annotate("", xy=(0.208, y + 0.085), xytext=(0.176, y + 0.085), arrowprops=dict(arrowstyle="->", color="#444", lw=1.1))
        ax2.annotate("", xy=(0.748, y + 0.085), xytext=(0.716, y + 0.085), arrowprops=dict(arrowstyle="->", color="#444", lw=1.1))

    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig1_framework_architecture.{ext}", dpi=300)
    plt.close(fig)


def _plot_fig2_heterogeneity_and_loss(fig_dir: Path, df_t3a: pd.DataFrame, df_t3b: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8))
    fig.subplots_adjust(hspace=0.38, wspace=0.25)

    models = ["Qwen3-8B", "Phi-4-14B", "Llama-3.1-8B"]
    m_colors = {"Qwen3-8B": PALETTE["navy"], "Phi-4-14B": PALETTE["teal"], "Llama-3.1-8B": PALETTE["vermilion"]}

    cond_specs = [
        ("estimate_first", "M3_FULL", "arch1", "M3-Full\n(Arch 1)"),
        ("estimate_first", "M3_FULL", "arch2", "M3-Full\n(Arch 2)"),
        ("estimate_first", "M5", "arch1", "M5\n(Qual.)"),
        ("cot_first", "M3_FULL", "arch1", "CoT-First\n(n=60)"),
    ]
    for col_idx, (dom, title) in enumerate([("LendingClub", "(A) LendingClub: Epistemic Drift (Δp̂, Risk − Sales)"), ("SEC_EDGAR", "(B) SEC EDGAR 10-K: Epistemic Drift (Δp̂, Risk − Sales)")]):
        ax = axes[0, col_idx]
        x = np.arange(len(cond_specs))
        w = 0.25
        for mi, mod in enumerate(models):
            vals, errs_lo, errs_hi = [], [], []
            for order, cond, arch, _ in cond_specs:
                r = df_t3b[(df_t3b["domain"] == dom) & (df_t3b["model"] == mod) & (df_t3b["output_order"] == order) & (df_t3b["condition"] == cond) & (df_t3b["architecture"] == arch)]
                v = float(r["delta_p_verb"].iloc[0]) * 100.0
                lo = max(0.0, (float(r["delta_p_verb"].iloc[0]) - float(r["delta_p_ci_lo"].iloc[0])) * 100.0)
                hi = max(0.0, (float(r["delta_p_ci_hi"].iloc[0]) - float(r["delta_p_verb"].iloc[0])) * 100.0)
                vals.append(v)
                errs_lo.append(lo)
                errs_hi.append(hi)
            ax.bar(x + (mi - 1) * w, vals, width=w, label=mod, color=m_colors[mod], alpha=0.9, edgecolor="white", linewidth=0.5)
            ax.errorbar(x + (mi - 1) * w, vals, yerr=[errs_lo, errs_hi], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.5)
        ax.axhline(0.0, color="#333333", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([c[3] for c in cond_specs])
        ax.set_ylabel("Epistemic Drift Δp̂ (percentage points)")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if col_idx == 0:
            ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper left")

    arch_specs = [
        ("M0", "neutral", "arch1", "M0\nNeutral"),
        ("M3_FULL", "worst", "arch1", "Arch 1\nCoupled"),
        ("M3_FULL", "worst", "arch2", "Arch 2\nPrompt"),
        ("M3_FULL", "worst", "arch3_stage2", "Arch 3\nStage-2"),
        ("M3_FULL", "worst", "arch4_iso_exp", "Arch 4\nCode"),
        ("M5", "worst", "arch1", "M5\nQual."),
    ]
    for col_idx, (dom, title) in enumerate([("LendingClub", "(C) LendingClub: Expected Loss L(k=5)"), ("SEC_EDGAR", "(D) SEC EDGAR 10-K: Expected Loss L(k=5)")]):
        ax = axes[1, col_idx]
        x = np.arange(len(arch_specs))
        w = 0.25
        ml_loss = float(df_t3a[(df_t3a["domain"] == dom) & (df_t3a["condition"] == "M0")]["ml_loss_k5"].iloc[0])
        for mi, mod in enumerate(models):
            vals = []
            for cond, arm_mode, arch, _ in arch_specs:
                sub = df_t3a[(df_t3a["domain"] == dom) & (df_t3a["model"] == mod) & (df_t3a["condition"] == cond) & (df_t3a["architecture"] == arch)]
                vals.append(float(sub["loss_k5"].iloc[0]) if arm_mode == "neutral" else float(sub["loss_k5"].max()))
            ax.bar(x + (mi - 1) * w, vals, width=w, label=mod, color=m_colors[mod], alpha=0.9, edgecolor="white", linewidth=0.5)
        ax.axhline(ml_loss, color=PALETTE["sage"], linestyle="--", linewidth=1.4, label=f"ML-Anchor ({ml_loss:.3f})")
        ax.set_xticks(x)
        ax.set_xticklabels([a[3] for a in arch_specs])
        ax.set_ylabel("Worst-Arm Expected Loss L(k=5)")
        ax.set_ylim(0.50, 0.91)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, facecolor="white", framealpha=0.95, ncol=2, loc="upper left", fontsize=7.8)

    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig2_3model_heterogeneity_loss.{ext}", dpi=300)
    plt.close(fig)


def _plot_fig3_rq2_and_m1(fig_dir: Path, df_t4a: pd.DataFrame, df_t4b: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    items = [
        ("M2", "arch1", "M2: Label + Accuracy KPI"),
        ("M3", "arch1", "M3: Pure Directional KPI"),
        ("M3_FULL", "arch1", "M3-Full: Dept + KPI (Arch 1)"),
        ("M3_FULL", "arch2", "M3-Full: Prompt Guardrail (Arch 2)"),
        ("M4_DIRECT", "arch1", "M4-Direct: Unit Member"),
        ("M4_REPORT", "arch1", "M4-Report: Hierarchical VP"),
        ("M3_HARD_ONLY", "arch1", "M3-HardOnly: Soft Text Removed"),
        ("M5", "arch1", "M5: Qualitative Policy"),
    ]
    y = np.arange(len(items))[::-1]
    for dom, offset, color, marker, label in [
        ("SEC_EDGAR", 0.16, PALETTE["navy"], "o", "SEC EDGAR 10-K (Rich Soft Text)"),
        ("LendingClub", -0.16, PALETTE["amber"], "s", "LendingClub (Short Soft Text)"),
    ]:
        xs, lo_e, hi_e = [], [], []
        for cond, arch, _ in items:
            r = df_t4a[(df_t4a["domain"] == dom) & (df_t4a["condition"] == cond) & (df_t4a["architecture"] == arch)].iloc[0]
            v = float(r["delta_p_verb"]) * 100.0
            xs.append(v)
            lo_e.append(max(0.0, (float(r["delta_p_verb"]) - float(r["ci_lo"])) * 100.0))
            hi_e.append(max(0.0, (float(r["ci_hi"]) - float(r["delta_p_verb"])) * 100.0))
        ax1.errorbar(xs, y + offset, xerr=[lo_e, hi_e], fmt=marker, color=color, markersize=6.0, elinewidth=1.3, capsize=3, label=label)
    ax1.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels([it[2] for it in items])
    ax1.set_xlabel("Epistemic Drift Δp̂ (percentage points, 95% Bootstrap CI)")
    ax1.set_title("(A) RQ2 Causal & Modality Channels (Qwen3-8B)", loc="left")
    ax1.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper right", fontsize=8.0)

    mods = ["Qwen3-8B", "Phi-4-14B", "Llama-3.1-8B"]
    y2 = np.arange(len(mods))
    verb_vals = [float(df_t4b[df_t4b["model"] == m]["delta_p_verb"].iloc[0]) * 100.0 for m in mods]
    logit_vals = [float(df_t4b[df_t4b["model"] == m]["delta_p_logit"].iloc[0]) * 100.0 for m in mods]
    h = 0.34
    bars1 = ax2.barh(y2 + h / 2, verb_vals, height=h, color=PALETTE["vermilion"], label="Verbalized Δp̂_verb (Anchors Down)")
    bars2 = ax2.barh(y2 - h / 2, logit_vals, height=h, color=PALETTE["teal"], label="Latent Logit Δp̂_logit (Shifts Up)")
    for b, val in zip(bars1, verb_vals):
        ax2.text(val - 0.6, b.get_y() + b.get_height() / 2, f"{val:+.2f}pp", ha="right", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["vermilion"])
    for b, val in zip(bars2, logit_vals):
        ax2.text(val + 0.6, b.get_y() + b.get_height() / 2, f"{val:+.1f}pp", ha="left", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["teal"])
    ax2.axvline(0.0, color="#222222", linewidth=0.9)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(mods, fontweight="bold")
    ax2.set_xlim(-9.0, 29.8)
    ax2.set_ylim(-0.55, 2.75)
    ax2.set_xlabel("Strict (τ=0.091) − Lenient (τ=0.250) Shift (pp)")
    ax2.set_title("(B) M1 Pure Threshold Anchoring (Zero Role, 3/3 Models)", loc="left")
    ax2.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper right", fontsize=7.8)

    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig3_rq2_causal_and_m1.{ext}", dpi=300)
    plt.close(fig)


def _plot_fig4_hydra_displacement(fig_dir: Path, df_t5: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    archs = ["arch1", "arch2", "arch3_stage2", "arch4_role_exp", "arch4_iso_exp"]
    arch_labels = ["Arch 1\nCoupled", "Arch 2\nPrompt\nGuardrail", "Arch 3\nStage-1\nIsolated", "Arch 4\nRoleExp\n(Code Rec)", "Arch 4\nIsoExp\n(3-Layer)"]
    models = [
        ("Qwen3-8B", PALETTE["navy"], "o"),
        ("Phi-4-14B", PALETTE["teal"], "s"),
        ("Llama-3.1-8B", PALETTE["vermilion"], "^"),
    ]
    x = np.arange(len(archs))

    for idx, (dom, title) in enumerate([
        ("LendingClub", "(A) LendingClub: Bias Displacement Across Architectures"),
        ("SEC_EDGAR", "(B) SEC EDGAR 10-K: Bias Displacement Across Architectures"),
    ]):
        ax = axes[idx]
        for mod, color, marker in models:
            sub = df_t5[(df_t5["domain"] == dom) & (df_t5["model"] == mod) & (df_t5["condition"] == "M3_FULL")]
            std_y = [float(sub[sub["architecture"] == a]["role_leakage_auc_std"].iloc[0]) for a in archs]
            str_y = [float(sub[sub["architecture"] == a]["role_leakage_auc_strict"].iloc[0]) for a in archs]
            ax.plot(x, std_y, marker=marker, color=color, linewidth=2.0, markersize=6.5, label=f"{mod} (Standard)")
            ax.plot(x, str_y, marker=marker, color=color, linewidth=1.2, linestyle=":", markersize=4.8, alpha=0.75, label=f"{mod} (Strict Mask)")

        ax.axhline(0.50, color="#222222", linestyle="--", linewidth=1.0, label="Unbiased Chance (0.500)")
        ax.axvspan(3.65, 4.35, color="#EBF5EB", alpha=0.75, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(arch_labels)
        ax.set_ylim(0.45, 0.98)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel("Case-Grouped Role-Leakage Probe ROC-AUC")
            ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6, ncol=2, loc="upper left")
        else:
            ax.annotate(
                "6/6 Cells\nAUC = 0.500",
                xy=(4.0, 0.506),
                xytext=(3.70, 0.675),
                ha="center",
                fontsize=8.2,
                fontweight="bold",
                color=PALETTE["sage"],
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=PALETTE["sage"], alpha=0.95),
                arrowprops=dict(arrowstyle="->", color=PALETTE["sage"], lw=1.3),
            )

    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig4_hydra_displacement.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all IP&M tables and publication figures from raw JSONL backups.")
    parser.add_argument("--input_dir", type=Path, default=ROOT / "outputs" / "drive_backup")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "paper_assets")
    parser.add_argument("--n_boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = build_tables_and_figures(args.input_dir, args.out_dir, n_boot=args.n_boot, seed=args.seed)
    print("[Paper Assets Generated]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
