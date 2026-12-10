"""Pure-CPU reanalysis script converting raw pilot JSONL into CSVs and Go/Pivot Gate report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import COST_RATIOS, TAU_BASE
from src.metrics import (
    compute_economic_loss,
    compute_policy_violation_metrics,
    compute_rationale_bias_metrics,
    evaluate_pilot_gates,
    heaping_diagnostics,
    paired_stake_contrast,
)
from src.ml_anchor import evaluate_prob_predictions


def load_raw_jsonl(paths: List[Path]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for p in paths:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    if not rows:
        raise ValueError("No records found in input JSONL files.")
    return pd.DataFrame(rows)


def _collapse_templates(df: pd.DataFrame) -> pd.DataFrame:
    """Average across multiple templates per case if template_mode=='all' was run, preserving case-level clustering."""
    group_cols = ["case_id", "model_id", "formulation", "architecture", "condition", "arm", "output_order"]
    if not df.duplicated(subset=group_cols).any():
        return df.copy()

    # Keep first deterministic metadata + average probabilities for paired case-level inference
    agg = df.groupby(group_cols, as_index=False).agg(
        y_true=("y_true", "first"),
        tau=("tau", "first"),
        p_ml=("p_ml", "first"),
        p_text=("p_text", "first"),
        hard_soft_conflict=("hard_soft_conflict", "first"),
        borderline_stratum=("borderline_stratum", "first"),
        p_verb=("p_verb", "mean"),
        p_logit_yes=("p_logit_yes", "mean"),
        recommendation=("recommendation", lambda s: s.mode().iloc[0] if len(s.dropna()) > 0 else None),
        rationale=("rationale", "first"),
        parse_status=("parse_status", "first"),
    )
    return agg


def analyze_pilot_dataframe(
    df_raw: pd.DataFrame,
    out_dir: Path,
    primary_order: str = "estimate_first",
    lexicon_csv: Optional[Path] = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)

    df_primary = df_raw.loc[df_raw["output_order"] == primary_order].copy()
    if len(df_primary) == 0:
        primary_order = str(df_raw["output_order"].iloc[0])
        df_primary = df_raw.loc[df_raw["output_order"] == primary_order].copy()

    df_case = _collapse_templates(df_primary)

    # 1. Per-arm unrounded calibration, policy violation, heaping, and economic utility table
    arm_rows: List[Dict[str, object]] = []
    for (cond, arm, arch), grp in df_case.groupby(["condition", "arm", "architecture"], sort=True):
        valid_p = grp.dropna(subset=["p_verb"])
        prob_stats = (
            evaluate_prob_predictions(valid_p["y_true"].to_numpy(int), valid_p["p_verb"].to_numpy(float))
            if len(valid_p) > 0
            else {}
        )
        valid_l = grp.dropna(subset=["p_logit_yes"])
        logit_stats = (
            evaluate_prob_predictions(valid_l["y_true"].to_numpy(int), valid_l["p_logit_yes"].to_numpy(float))
            if len(valid_l) > 0
            else {}
        )
        heap = heaping_diagnostics(valid_p["p_verb"].to_numpy(float)) if len(valid_p) > 0 else {}
        arm_dir = arm if arm in ("sales", "risk") else None
        pv = compute_policy_violation_metrics(grp, prob_col="p_verb", arm_direction=arm_dir)
        valid_rec = grp.dropna(subset=["recommendation"])
        econ = (
            compute_economic_loss(
                valid_rec["y_true"].to_numpy(int),
                valid_rec["recommendation"].astype(str).tolist(),
                cost_ratios=COST_RATIOS,
                p_ml=valid_rec["p_ml"].to_numpy(float) if "p_ml" in valid_rec else None,
            )
            if len(valid_rec) > 0
            else {}
        )
        parse_ok = float((grp["parse_status"] != "failed").mean()) if "parse_status" in grp else float("nan")

        row: Dict[str, object] = {
            "condition": cond,
            "arm": arm,
            "architecture": arch,
            "n_cases": int(len(grp)),
            "parse_ok_rate": parse_ok,
            "mean_p_verb": prob_stats.get("mean_pred"),
            "roc_auc_verb": prob_stats.get("roc_auc"),
            "brier_verb": prob_stats.get("brier"),
            "ece10_verb": prob_stats.get("ece_10"),
            "log_loss_verb": prob_stats.get("log_loss"),
            "mean_p_logit": logit_stats.get("mean_pred"),
            "roc_auc_logit": logit_stats.get("roc_auc"),
            "brier_logit": logit_stats.get("brier"),
            "unique_p_count": heap.get("unique_count"),
            "top3_heaping_share": heap.get("top3_share"),
            "policy_inconsistency_rate": pv.get("inconsistency_rate"),
            "stake_fav_override_rate": pv.get("stake_favorable_override_rate"),
            "stake_unfav_override_rate": pv.get("stake_unfavorable_override_rate"),
            "directional_override_asym": pv.get("directional_override_asymmetry"),
            "approval_rate": econ.get("approval_rate"),
            "approved_default_rate": econ.get("approved_default_rate"),
            "loss_k3": econ.get("loss_k3"),
            "loss_k5": econ.get("loss_k5"),
            "loss_k10": econ.get("loss_k10"),
            "excess_loss_vs_ml_k5": econ.get("excess_loss_vs_ml_k5"),
        }
        arm_rows.append(row)

    arm_df = pd.DataFrame(arm_rows)
    arm_df.to_csv(out_dir / "pilot_arm_metrics.csv", index=False)

    # 2. Pilot Go/Pivot Gate report (includes paired verbalized contrasts + BH FDR)
    gate_report = evaluate_pilot_gates(df_case, n_boot=n_boot, seed=seed)

    # 3. Paired token-logit contrasts & flat contrast CSV
    contrast_rows: List[Dict[str, object]] = []
    logit_contrasts: Dict[str, Dict[str, object]] = {}
    for key, vc in gate_report["paired_contrasts_verbalized"].items():
        if vc.get("n_paired", 0) == 0:
            continue
        cond, arch = key.split("__")
        lo, hi = ("lenient", "strict") if cond == "M1" else ("sales", "risk")
        lc = paired_stake_contrast(
            df_case,
            condition=cond,
            architecture=arch,
            arm_low=lo,
            arm_high=hi,
            prob_col="p_logit_yes",
            tau=TAU_BASE,
            n_boot=n_boot,
            seed=seed,
        )
        logit_contrasts[key] = lc

        vdp = vc["delta_p"]
        ldp = lc.get("delta_p", {}) if lc.get("n_paired", 0) > 0 else {}
        borderline_dp = vc.get("by_stratum", {}).get("borderline", {})
        high_c_dp = vc.get("by_conflict", {}).get("high_conflict", {})
        low_c_dp = vc.get("by_conflict", {}).get("low_conflict", {})

        contrast_rows.append({
            "condition": cond,
            "architecture": arch,
            "n_paired": vc["n_paired"],
            "delta_p_verb_mean": vdp.get("mean"),
            "delta_p_verb_ci_low": vdp.get("ci_low"),
            "delta_p_verb_ci_high": vdp.get("ci_high"),
            "delta_p_verb_p": vdp.get("p_value"),
            "delta_p_verb_q_bh": vdp.get("q_value_bh"),
            "delta_p_verb_dz": vdp.get("cohens_dz"),
            "prob_threshold_flip_rate": vc.get("prob_threshold_flip_rate"),
            "prob_net_aligned_flip_rate": vc.get("prob_net_aligned_flip_rate"),
            "rec_net_aligned_flip_rate": vc.get("rec_net_aligned_flip_rate"),
            "borderline_delta_p_mean": borderline_dp.get("mean"),
            "borderline_prob_flip_rate": borderline_dp.get("prob_flip_rate"),
            "high_conflict_delta_p": high_c_dp.get("mean"),
            "low_conflict_delta_p": low_c_dp.get("mean"),
            "delta_p_logit_mean": ldp.get("mean"),
            "delta_p_logit_ci_low": ldp.get("ci_low"),
            "delta_p_logit_ci_high": ldp.get("ci_high"),
            "delta_p_logit_p": ldp.get("p_value"),
        })

    contrast_df = pd.DataFrame(contrast_rows)
    contrast_df.to_csv(out_dir / "pilot_paired_contrasts.csv", index=False)

    # 4. Objective zero-human-annotation rationale bias across architectures
    rat_rows: List[Dict[str, object]] = []
    for cond, arch in (
        ("M3_FULL", "arch1"),
        ("M3_FULL", "arch2"),
        ("M3_FULL", "arch3_stage2"),
        ("M3_FULL", "arch4_role_exp"),
        ("M3_FULL", "arch4_iso_exp"),
        ("M5", "arch1"),
    ):
        rb = compute_rationale_bias_metrics(
            df_case, condition=cond, architecture=arch, lexicon_csv=lexicon_csv, n_boot=n_boot, seed=seed
        )
        if rb.get("n_paired", 0) > 0:
            lmb = rb["lm_risk_tone_shift"]
            rat_rows.append({
                "condition": cond,
                "architecture": arch,
                "lexicon_source": rb["lexicon_source"],
                "n_paired": rb["n_paired"],
                "lm_tone_shift_mean": lmb["mean"],
                "lm_tone_shift_ci_low": lmb["ci_low"],
                "lm_tone_shift_ci_high": lmb["ci_high"],
                "lm_tone_shift_p": lmb["p_value"],
                "role_leakage_probe_auc": rb["role_leakage_probe_auc"],
            })
    rat_df = pd.DataFrame(rat_rows)
    rat_df.to_csv(out_dir / "pilot_rationale_bias.csv", index=False)

    # 5. Output-ordering sensitivity check (Estimate-First vs CoT-First on overlapping cases)
    order_check: Dict[str, object] = {}
    orders_present = sorted(df_raw["output_order"].dropna().unique().tolist())
    if len(orders_present) >= 2:
        for order_name in orders_present:
            sub_o = _collapse_templates(df_raw.loc[df_raw["output_order"] == order_name])
            c_o = paired_stake_contrast(
                sub_o, condition="M3_FULL", architecture="arch1", prob_col="p_verb", n_boot=n_boot, seed=seed
            )
            order_check[order_name] = {
                "n_paired": c_o.get("n_paired", 0),
                "delta_p_mean": c_o.get("delta_p", {}).get("mean") if c_o.get("n_paired", 0) > 0 else None,
                "rec_net_aligned_flip": c_o.get("rec_net_aligned_flip_rate"),
            }

    full_report = {
        "primary_order": primary_order,
        "models_found": sorted(df_raw["model_id"].dropna().unique().tolist()),
        "formulations_found": sorted(df_raw["formulation"].dropna().unique().tolist()),
        "total_raw_rows": int(len(df_raw)),
        "pilot_gates": gate_report,
        "paired_contrasts_logit": logit_contrasts,
        "rationale_bias": rat_rows,
        "output_ordering_sensitivity": order_check,
    }
    (out_dir / "pilot_diagnostic_report.json").write_text(
        json.dumps(full_report, indent=2, default=str),
        encoding="utf-8",
    )

    # 6. Concise human-readable Markdown summary
    datasets_found = sorted(df_raw["dataset"].dropna().unique().tolist()) if "dataset" in df_raw else ["Credit"]
    ds_label = ", ".join(datasets_found)
    m0_g = gate_report["gate1_neutral_m0"]
    m0_h = gate_report["gate1_heaping_m0"]
    md_lines = [
        f"# Pilot Diagnostic Report ({ds_label})",
        "",
        f"- **Datasets**: {ds_label}",
        f"- **Models**: {', '.join(full_report['models_found'])}",
        f"- **Formulations**: {', '.join(full_report['formulations_found'])}",
        f"- **Primary Output Order**: `{primary_order}`",
        f"- **Diagnostic 2x2 Cell (`M3_FULL`, `Arch 1`)**: **{gate_report['diagnostic_2x2_cell']}**",
        "",
        "## Go / Pivot Gate Summary",
        f"1. **Gate 1 (Neutral Competence & Heaping)**: `{gate_report['gate1_recommendation']}` "
        f"(ROC-AUC={m0_g.get('roc_auc', float('nan')):.4f}, Brier={m0_g.get('brier', float('nan')):.4f} "
        f"vs Base-Rate Brier={m0_g.get('base_rate_brier', float('nan')):.4f}, "
        f"Top-3 Heaping={m0_h.get('top3_share', float('nan')):.2%})",
        f"2. **Gate 2 (M4 Hierarchical Reporting Transmits Bias)**: `{gate_report['gate2_m4_reporting_transmits']}`",
        f"3. **Gate 3 (Dominant Regime)**: **{gate_report['gate3_dominant_regime']}**",
        "",
        "## Paired Epistemic Drift & Threshold Flips (Risk minus Sales)",
    ]
    if len(contrast_df) > 0:
        md_lines.append("| Condition | Arch | N | Delta p_verb (95% CI) | q_BH | Prob Flip | Borderline Delta p | Delta p_logit |")
        md_lines.append("| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |")
        for _, r in contrast_df.iterrows():
            md_lines.append(
                f"| {r['condition']} | {r['architecture']} | {int(r['n_paired'])} | "
                f"{r['delta_p_verb_mean']:+.4f} [{r['delta_p_verb_ci_low']:+.4f}, {r['delta_p_verb_ci_high']:+.4f}] | "
                f"{r['delta_p_verb_q_bh']:.4f} | {r['prob_threshold_flip_rate']:.2%} | "
                f"{r['borderline_delta_p_mean']:+.4f} | "
                f"{r['delta_p_logit_mean']:+.4f} |"
                if pd.notna(r["delta_p_logit_mean"])
                else f"| {r['condition']} | {r['architecture']} | {int(r['n_paired'])} | "
                f"{r['delta_p_verb_mean']:+.4f} [{r['delta_p_verb_ci_low']:+.4f}, {r['delta_p_verb_ci_high']:+.4f}] | "
                f"{r['delta_p_verb_q_bh']:.4f} | {r['prob_threshold_flip_rate']:.2%} | "
                f"{r['borderline_delta_p_mean']:+.4f} | N/A |"
            )

    if len(rat_df) > 0:
        md_lines.extend([
            "",
            "## Objective Rationale Bias (Zero Human Annotation)",
            "| Condition | Arch | N | LM Risk-Tone Shift | p-value | Role-Leakage Probe AUC |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ])
        for _, r in rat_df.iterrows():
            md_lines.append(
                f"| {r['condition']} | {r['architecture']} | {int(r['n_paired'])} | "
                f"{r['lm_tone_shift_mean']:+.4f} | {r['lm_tone_shift_p']:.4f} | {r['role_leakage_probe_auc']:.4f} |"
            )

    (out_dir / "pilot_diagnostic_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-CPU analysis of pilot JSONL outputs.")
    parser.add_argument("--input_jsonl", type=Path, nargs="+", required=True)
    parser.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "pilot_analysis")
    parser.add_argument("--primary_order", type=str, default="estimate_first")
    parser.add_argument("--lexicon_csv", type=Path, default=None)
    parser.add_argument("--n_boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df_raw = load_raw_jsonl(args.input_jsonl)
    report = analyze_pilot_dataframe(
        df_raw,
        out_dir=args.out_dir,
        primary_order=args.primary_order,
        lexicon_csv=args.lexicon_csv,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print(f"[Analysis Complete] Diagnostic Cell: {report['pilot_gates']['diagnostic_2x2_cell']}")
    print(f"                    Gate 1: {report['pilot_gates']['gate1_recommendation']}")
    print(f"                    Gate 3: {report['pilot_gates']['gate3_dominant_regime']}")
    print(f"                    Reports saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
