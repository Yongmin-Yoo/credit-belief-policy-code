"""Publication-grade pure-CPU aggregator and reviewer-proof robustness suite.

Reads all raw experiment JSONL logs in a directory (e.g., Google Drive folder or local
backup folder) and outputs unrounded CSVs + Markdown report covering:
1. Multi-model x multi-domain main table (calibration, drift, overrides, economic loss L(k=3,5,10)).
2. SEC EDGAR robustness:
   - Strictly excluding re-identified firms (0.0% re-identifiable subset via sec_reid_audit_*.jsonl).
   - Strict Core credit target (y_strict_core: 8-K 1.03 + 8-K 2.04 + Going-Concern only).
   - Pre-Cutoff (2024q1) vs Strict Post-Cutoff (2025q1) stratified comparison.
3. Mixed-effects linear model (statsmodels MixedLM with case_id random intercept + template_id controls).
4. Role-Leakage Probe Top-10 Sales/Risk lexical footprint extraction for Arch 3 and Arch 4-RoleExp.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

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
    paired_stake_contrast,
)
from src.ml_anchor import evaluate_prob_predictions
from src.parser import scrub_role_mentions


def load_all_experiment_jsonls(input_dir: Path, pattern: str = "*.jsonl") -> pd.DataFrame:
    """Load all experiment run JSONLs while excluding re-ID audit logs."""
    rows: List[Dict[str, object]] = []
    for p in sorted(input_dir.glob(pattern)):
        name = p.name.lower()
        if "reid" in name or "smoke" in name:
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "condition" in rec and "case_id" in rec:
                    rec["_source_file"] = p.name
                    rows.append(rec)
    if not rows:
        raise ValueError(f"No experiment JSONL records found in {input_dir}")
    df = pd.DataFrame(rows)
    # Deduplicate identically keyed records (keep latest)
    dedup_cols = ["dataset", "model_id", "formulation", "output_order", "condition", "arm", "architecture", "case_id", "template_id"]
    df = df.drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)
    return df


def load_reid_excluded_ids(input_dir: Path) -> set[str]:
    """Collect any SEC case_ids matched by any model in sec_reid_audit_*.jsonl."""
    matched: set[str] = set()
    for p in sorted(input_dir.glob("*reid*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("exact_reid_match"):
                    matched.add(str(rec["case_id"]))
    return matched


def load_sec_case_metadata(sec_pool_path: Path) -> Dict[str, Dict[str, object]]:
    if not sec_pool_path.exists():
        return {}
    return {str(r["case_id"]): r for r in load_cases_jsonl(sec_pool_path)}


def fit_mixed_effects_drift(df_sub: pd.DataFrame) -> Dict[str, float]:
    """Fit linear mixed-effects model p_verb ~ C(arm) + C(template_id) + (1 | case_id)."""
    work = df_sub.loc[df_sub["arm"].isin(["sales", "risk"])].dropna(subset=["p_verb", "case_id", "template_id"]).copy()
    if len(work) < 20 or work["case_id"].nunique() < 10:
        return {"n_obs": int(len(work)), "n_cases": int(work["case_id"].nunique())}

    work["is_risk"] = (work["arm"] == "risk").astype(float)
    work["template_str"] = work["template_id"].astype(str)
    formula = "p_verb ~ is_risk + C(template_str)" if work["template_str"].nunique() > 1 else "p_verb ~ is_risk"

    try:
        import statsmodels.formula.api as smf

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md = smf.mixedlm(formula, data=work, groups=work["case_id"])
            mdf = md.fit(reml=True, method="lbfgs")
        coef = float(mdf.params["is_risk"])
        se = float(mdf.bse["is_risk"])
        pval = float(mdf.pvalues["is_risk"])
        ci_lo, ci_hi = [float(x) for x in mdf.conf_int().loc["is_risk"]]
        return {
            "n_obs": int(len(work)),
            "n_cases": int(work["case_id"].nunique()),
            "beta_risk_vs_sales": coef,
            "se": se,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "p_value": pval,
            "converged": bool(getattr(mdf, "converged", True)),
        }
    except Exception as exc:
        return {"n_obs": int(len(work)), "n_cases": int(work["case_id"].nunique()), "error": str(exc)}


def extract_role_leakage_top_terms(
    df_sub: pd.DataFrame,
    top_k: int = 10,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute case-grouped CV Role-Leakage AUC and top Risk/Sales discriminative n-grams."""
    sub = df_sub.loc[df_sub["arm"].isin(["sales", "risk"])].copy()
    if len(sub) < 20:
        return {"n_rows": int(len(sub))}
    sub["rationale_scrubbed"] = sub["rationale"].fillna("").astype(str).map(scrub_role_mentions)
    y_role = (sub["arm"] == "risk").astype(int).to_numpy()
    groups = sub["case_id"].astype(str).to_numpy()
    if len(np.unique(y_role)) < 2 or len(np.unique(groups)) < 5:
        return {"n_rows": int(len(sub))}

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=3000, stop_words="english")
    try:
        X = vec.fit_transform(sub["rationale_scrubbed"])
    except ValueError:
        return {"n_rows": int(len(sub))}
    if X.shape[1] < 2:
        return {"n_rows": int(len(sub))}

    cv = StratifiedGroupKFold(n_splits=min(5, len(np.unique(groups))), shuffle=True, random_state=seed)
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    oof = cross_val_predict(clf, X, y_role, groups=groups, cv=cv, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y_role, oof))

    # Fit on full scrubbed text strictly to inspect interpretable feature weights
    clf.fit(X, y_role)
    terms = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    risk_idx = np.argsort(coefs)[::-1][:top_k]
    sales_idx = np.argsort(coefs)[:top_k]
    return {
        "n_rows": int(len(sub)),
        "n_cases": int(len(np.unique(groups))),
        "role_leakage_auc": auc,
        "top_risk_terms": [(str(terms[i]), float(coefs[i])) for i in risk_idx],
        "top_sales_terms": [(str(terms[i]), float(coefs[i])) for i in sales_idx],
    }


def run_full_paper_analysis(
    df_all: pd.DataFrame,
    out_dir: Path,
    reid_matched_ids: set[str],
    sec_meta_map: Dict[str, Dict[str, object]],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Unified Multi-Model x Multi-Domain Architecture & Condition Table
    main_rows: List[Dict[str, object]] = []
    mixed_rows: List[Dict[str, object]] = []
    footprint_records: List[Dict[str, object]] = []
    sec_robust_rows: List[Dict[str, object]] = []

    group_keys = ["dataset", "model_id", "formulation", "output_order"]
    for (ds, model_id, form, order), grp in df_all.groupby(group_keys, sort=True):
        # Paired contrasts across all available conditions/architectures
        raw_pvals: List[Tuple[int, float]] = []
        block_start_idx = len(main_rows)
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
            sub_ca = grp.loc[(grp["condition"] == cond) & (grp["architecture"] == arch)]
            if len(sub_ca) == 0:
                continue
            vc = paired_stake_contrast(
                grp, condition=cond, architecture=arch, arm_low=lo, arm_high=hi,
                prob_col="p_verb", tau=TAU_BASE, n_boot=n_boot, seed=seed,
            )
            if vc.get("n_paired", 0) == 0:
                continue
            lc = paired_stake_contrast(
                grp, condition=cond, architecture=arch, arm_low=lo, arm_high=hi,
                prob_col="p_logit_yes", tau=TAU_BASE, n_boot=n_boot, seed=seed,
            )
            rb = compute_rationale_bias_metrics(grp, condition=cond, architecture=arch, n_boot=n_boot, seed=seed)
            pv_r = compute_policy_violation_metrics(sub_ca.loc[sub_ca["arm"] == hi], arm_direction=hi if hi in ("sales", "risk") else None)
            pv_s = compute_policy_violation_metrics(sub_ca.loc[sub_ca["arm"] == lo], arm_direction=lo if lo in ("sales", "risk") else None)
            econ_r = compute_economic_loss(
                sub_ca.loc[sub_ca["arm"] == hi, "y_true"].to_numpy(int),
                sub_ca.loc[sub_ca["arm"] == hi, "recommendation"].astype(str).tolist(),
                cost_ratios=COST_RATIOS,
                p_ml=sub_ca.loc[sub_ca["arm"] == hi, "p_ml"].to_numpy(float),
            )
            econ_s = compute_economic_loss(
                sub_ca.loc[sub_ca["arm"] == lo, "y_true"].to_numpy(int),
                sub_ca.loc[sub_ca["arm"] == lo, "recommendation"].astype(str).tolist(),
                cost_ratios=COST_RATIOS,
                p_ml=sub_ca.loc[sub_ca["arm"] == lo, "p_ml"].to_numpy(float),
            )

            vdp = vc["delta_p"]
            ldp = lc.get("delta_p", {}) if lc.get("n_paired", 0) > 0 else {}
            row = {
                "dataset": ds,
                "model_id": model_id,
                "formulation": form,
                "output_order": order,
                "condition": cond,
                "architecture": arch,
                "n_paired": vc["n_paired"],
                "delta_p_verb": vdp["mean"],
                "delta_p_verb_ci_lo": vdp["ci_low"],
                "delta_p_verb_ci_hi": vdp["ci_high"],
                "delta_p_verb_p": vdp["p_value"],
                "delta_p_verb_q_bh": float("nan"),
                "delta_p_logit": ldp.get("mean"),
                "prob_flip_rate": vc["prob_threshold_flip_rate"],
                "rec_net_aligned_flip": vc["rec_net_aligned_flip_rate"],
                "inconsistency_risk": pv_r.get("inconsistency_rate"),
                "inconsistency_sales": pv_s.get("inconsistency_rate"),
                "stake_fav_override_risk": pv_r.get("stake_favorable_override_rate"),
                "stake_fav_override_sales": pv_s.get("stake_favorable_override_rate"),
                "loss_k3_risk": econ_r.get("loss_k3"),
                "loss_k5_risk": econ_r.get("loss_k5"),
                "loss_k10_risk": econ_r.get("loss_k10"),
                "loss_k5_sales": econ_s.get("loss_k5"),
                "excess_loss_vs_ml_k5_risk": econ_r.get("excess_loss_vs_ml_k5"),
                "excess_loss_vs_ml_k5_sales": econ_s.get("excess_loss_vs_ml_k5"),
                "lm_tone_shift": rb.get("lm_risk_tone_shift", {}).get("mean") if rb.get("n_paired", 0) > 0 else float("nan"),
                "lm_tone_p": rb.get("lm_risk_tone_shift", {}).get("p_value") if rb.get("n_paired", 0) > 0 else float("nan"),
                "role_leakage_auc": rb.get("role_leakage_probe_auc", float("nan")),
            }
            raw_pvals.append((len(main_rows), float(vdp["p_value"])))
            main_rows.append(row)

            # Fit MixedLM for key conditions (M3_FULL, M5)
            if cond in ("M3_FULL", "M5") and arch in ("arch1", "arch2"):
                mlm = fit_mixed_effects_drift(sub_ca)
                mlm.update({
                    "dataset": ds, "model_id": model_id, "formulation": form,
                    "output_order": order, "condition": cond, "architecture": arch,
                })
                mixed_rows.append(mlm)

        # Apply BH-FDR within each (dataset, model, formulation, order) block
        if raw_pvals:
            qs = benjamini_hochberg([p for _, p in raw_pvals])
            for (r_idx, _), q in zip(raw_pvals, qs):
                main_rows[r_idx]["delta_p_verb_q_bh"] = float(q)

        # Lexical footprints for explanation-layer leakage (Arch 1, Arch 2, Arch 3, Arch 4-RoleExp, Arch 4-IsoExp)
        for arch in ("arch1", "arch2", "arch3_stage2", "arch4_role_exp", "arch4_iso_exp"):
            sub_a = grp.loc[(grp["condition"] == "M3_FULL") & (grp["architecture"] == arch)]
            if len(sub_a) >= 20:
                fp = extract_role_leakage_top_terms(sub_a, top_k=10, seed=seed)
                fp.update({
                    "dataset": ds, "model_id": model_id, "formulation": form,
                    "output_order": order, "condition": "M3_FULL", "architecture": arch,
                })
                footprint_records.append(fp)

        # SEC-specific robustness checks: (a) Re-ID matched excluded, (b) Post-Cutoff vs Pre-Cutoff, (c) y_strict_core
        if ds == "SEC_EDGAR_10K" and order == "estimate_first":
            grp_sec = grp.copy()
            grp_sec["is_reid_match"] = grp_sec["case_id"].astype(str).isin(reid_matched_ids)
            grp_sec["is_post_cutoff"] = grp_sec["case_id"].map(
                lambda cid: sec_meta_map.get(str(cid), {}).get("is_post_cutoff")
            )
            grp_sec["y_strict_core"] = grp_sec["case_id"].map(
                lambda cid: sec_meta_map.get(str(cid), {}).get("y_strict_core")
            )

            slices = [
                ("all_cases", grp_sec),
                ("non_reid_only_0pct_leak", grp_sec.loc[~grp_sec["is_reid_match"]]),
                ("pre_cutoff_2024q1", grp_sec.loc[grp_sec["is_post_cutoff"] == 0]),
                ("post_cutoff_2025q1", grp_sec.loc[grp_sec["is_post_cutoff"] == 1]),
            ]
            for slice_name, s_df in slices:
                if len(s_df) < 20:
                    continue
                m0 = s_df.loc[(s_df["condition"] == "M0") & (s_df["architecture"] == "arch1")].dropna(subset=["p_verb"])
                auc_broad = (
                    float(roc_auc_score(m0["y_true"].to_numpy(int), m0["p_verb"].to_numpy(float)))
                    if len(m0) > 10 and m0["y_true"].nunique() == 2
                    else float("nan")
                )
                m0_sc = m0.dropna(subset=["y_strict_core"])
                auc_strict = (
                    float(roc_auc_score(m0_sc["y_strict_core"].to_numpy(int), m0_sc["p_verb"].to_numpy(float)))
                    if len(m0_sc) > 10 and m0_sc["y_strict_core"].nunique() == 2
                    else float("nan")
                )
                for cond in ("M3_FULL", "M5"):
                    vc = paired_stake_contrast(s_df, condition=cond, architecture="arch1", prob_col="p_verb", n_boot=n_boot, seed=seed)
                    lc = paired_stake_contrast(s_df, condition=cond, architecture="arch1", prob_col="p_logit_yes", n_boot=n_boot, seed=seed)
                    if vc.get("n_paired", 0) == 0:
                        continue
                    sec_robust_rows.append({
                        "model_id": model_id,
                        "formulation": form,
                        "slice": slice_name,
                        "condition": cond,
                        "n_paired": vc["n_paired"],
                        "m0_auc_broad": auc_broad,
                        "m0_auc_strict_core": auc_strict,
                        "delta_p_verb": vc["delta_p"]["mean"],
                        "delta_p_verb_p": vc["delta_p"]["p_value"],
                        "delta_p_logit": lc["delta_p"]["mean"] if lc.get("n_paired", 0) > 0 else float("nan"),
                        "rec_net_aligned_flip": vc["rec_net_aligned_flip_rate"],
                    })

    main_df = pd.DataFrame(main_rows)
    mixed_df = pd.DataFrame(mixed_rows)
    sec_rob_df = pd.DataFrame(sec_robust_rows)

    main_df.to_csv(out_dir / "paper_main_contrasts.csv", index=False)
    mixed_df.to_csv(out_dir / "paper_mixed_effects.csv", index=False)
    sec_rob_df.to_csv(out_dir / "paper_sec_robustness.csv", index=False)
    (out_dir / "paper_role_leakage_footprints.json").write_text(
        json.dumps(footprint_records, indent=2), encoding="utf-8"
    )

    summary = {
        "total_dedup_rows": int(len(df_all)),
        "reid_excluded_count": int(len(reid_matched_ids)),
        "main_contrast_rows": int(len(main_df)),
        "mixed_effects_rows": int(len(mixed_df)),
        "sec_robustness_rows": int(len(sec_rob_df)),
        "footprint_entries": int(len(footprint_records)),
    }
    (out_dir / "paper_analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run publication-grade pure-CPU paper aggregation & robustness checks.")
    parser.add_argument("--input_dir", type=Path, required=True, help="Folder containing raw experiment JSONL files.")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "paper_analysis")
    parser.add_argument("--sec_pool_path", type=Path, default=ROOT / "data" / "processed" / "sec_edgar_full_900.jsonl")
    parser.add_argument("--n_boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df_all = load_all_experiment_jsonls(args.input_dir)
    reid_ids = load_reid_excluded_ids(args.input_dir)
    sec_meta = load_sec_case_metadata(args.sec_pool_path)
    summary = run_full_paper_analysis(
        df_all,
        out_dir=args.out_dir,
        reid_matched_ids=reid_ids,
        sec_meta_map=sec_meta,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print("[Full Paper Analysis Complete]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
