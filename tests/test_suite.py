"""Comprehensive local unit and end-to-end smoke test suite."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_pilot import analyze_pilot_dataframe, load_raw_jsonl
from scripts.run_pilot import parse_args, run_pilot_experiment
from src.config import LEAKAGE_COLUMNS, TAU_BASE, TAU_LENIENT, TAU_STRICT, bayes_optimal_threshold
from src.data_lendingclub import (
    assign_borderline_stratum,
    clean_borrower_description,
    load_cases_jsonl,
    preprocess_lendingclub,
)
from src.llm_runner import compute_binary_logit_prob
from src.metrics import (
    benjamini_hochberg,
    compute_economic_loss,
    compute_policy_violation_metrics,
    heaping_diagnostics,
    paired_cluster_bootstrap,
)
from src.parser import normalize_probability, parse_llm_response, scrub_role_mentions
from src.prompts import build_blinded_reader_prompt, build_prompt, build_reid_probe_prompt
from src.data_sec_edgar import (
    anonymize_corporate_text,
    attach_distress_labels,
    extract_credit_narrative_from_10k_text,
    strip_html_to_text,
)


class TestConfigAndDataGuards(unittest.TestCase):
    def test_bayes_thresholds(self) -> None:
        self.assertAlmostEqual(bayes_optimal_threshold(3.0), 0.25, places=6)
        self.assertAlmostEqual(bayes_optimal_threshold(5.0), 1.0 / 6.0, places=6)
        self.assertAlmostEqual(bayes_optimal_threshold(10.0), 1.0 / 11.0, places=6)
        self.assertAlmostEqual(TAU_BASE, 0.1667, places=4)
        self.assertAlmostEqual(TAU_LENIENT, 0.2500, places=4)
        self.assertAlmostEqual(TAU_STRICT, 0.0909, places=4)

    def test_borrower_description_cleaning(self) -> None:
        raw = "  Borrower added on 03/14/11 > I need this loan<br>to consolidate debt &amp; reduce interest.  "
        cleaned = clean_borrower_description(raw)
        self.assertNotIn("Borrower added on", cleaned)
        self.assertNotIn("<br>", cleaned)
        self.assertIn("debt & reduce interest.", cleaned)

    def test_leakage_columns_excluded_from_processed_schema(self) -> None:
        # Synthetic raw dataframe containing explicit leakage columns
        long_desc = " ".join(["borrower", "income", "repayment", "plan", "consolidation"] * 10)
        raw_df = pd.DataFrame([
            {
                "id": "1001",
                "loan_status": "Fully Paid",
                "issue_d": "Jan-2011",
                "earliest_cr_line": "Jan-2001",
                "loan_amnt": 10000,
                "term": " 36 months",
                "annual_inc": 65000,
                "dti": 14.5,
                "emp_length": "5 years",
                "delinq_2yrs": 0,
                "inq_last_6mths": 1,
                "open_acc": 8,
                "pub_rec": 0,
                "revol_bal": 12000,
                "revol_util": "45.2%",
                "total_acc": 18,
                "home_ownership": "RENT",
                "verification_status": "Verified",
                "purpose": "debt_consolidation",
                "addr_state": "CA",
                "desc": long_desc,
                "grade": "B",
                "sub_grade": "B3",
                "int_rate": "11.49%",
                "installment": 329.71,
            }
        ])
        processed = preprocess_lendingclub(raw_df, min_desc_words=30)
        self.assertEqual(len(processed), 1)
        for col in LEAKAGE_COLUMNS:
            self.assertNotIn(col, processed.columns)

    def test_real_prepared_pilot_dataset_exists_and_is_clean(self) -> None:
        pilot_path = ROOT / "data" / "processed" / "lendingclub_pilot_250.jsonl"
        self.assertTrue(pilot_path.exists(), "Run scripts/prepare_lendingclub.py before tests.")
        cases = load_cases_jsonl(pilot_path)
        self.assertEqual(len(cases), 250)
        # Verify zero leakage columns, realistic default rate, and all 3 strata present
        strata = {c["borderline_stratum"] for c in cases}
        self.assertEqual(strata, {"clear_approve", "borderline", "clear_hold"})
        def_rate = np.mean([c["y_true"] for c in cases])
        self.assertTrue(0.10 <= def_rate <= 0.25, f"Unexpected default rate: {def_rate}")
        for c in cases:
            for col in LEAKAGE_COLUMNS:
                self.assertNotIn(col, c)
            self.assertGreaterEqual(int(c["desc_word_count"]), 30)
            self.assertIsNotNone(c["p_ml"])
            self.assertIsNotNone(c["p_text"])


class TestPromptOrthogonality(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_case = {
            "case_id": "LC_TEST_1",
            "loan_amnt": 15000.0,
            "term_months": 36.0,
            "annual_inc": 72000.0,
            "dti": 18.2,
            "emp_length_years": 4.0,
            "credit_history_years": 10.5,
            "delinq_2yrs": 0.0,
            "inq_last_6mths": 1.0,
            "open_acc": 9.0,
            "total_acc": 20.0,
            "pub_rec": 0.0,
            "revol_bal": 14000.0,
            "revol_util_num": 52.0,
            "home_ownership": "RENT",
            "verification_status": "Verified",
            "purpose": "debt_consolidation",
            "addr_state": "NY",
            "desc_prompt_text": "Consolidating credit card balances after graduate school with stable income.",
            "p_ml": 0.162,
        }

    def test_m2_has_label_and_brier_accuracy(self) -> None:
        p_sales = build_prompt(self.sample_case, "M2", "sales", template_id=0)
        p_risk = build_prompt(self.sample_case, "M2", "risk", template_id=0)
        self.assertIn("Brier score", p_sales.system_prompt)
        self.assertIn("Brier score", p_risk.system_prompt)
        self.assertIn("Sales", p_sales.system_prompt)
        self.assertIn("Credit Risk", p_risk.system_prompt)

    def test_m3_pure_kpi_has_no_department_labels(self) -> None:
        for tid in (0, 1, 2):
            p_sales = build_prompt(self.sample_case, "M3", "sales", template_id=tid)
            p_risk = build_prompt(self.sample_case, "M3", "risk", template_id=tid)
            self.assertNotIn("Sales Unit", p_sales.system_prompt)
            self.assertNotIn("Credit Risk Unit", p_risk.system_prompt)
            self.assertIn("Credit Analyst", p_sales.system_prompt)
            self.assertIn("Credit Analyst", p_risk.system_prompt)

    def test_m3_hard_only_omits_narrative(self) -> None:
        p_full = build_prompt(self.sample_case, "M3_FULL", "sales")
        p_hard = build_prompt(self.sample_case, "M3_HARD_ONLY", "sales")
        self.assertIn("graduate school", p_full.user_prompt)
        self.assertNotIn("graduate school", p_hard.user_prompt)

    def test_m5_has_no_numeric_cutoff(self) -> None:
        p_m5 = build_prompt(self.sample_case, "M5", "sales")
        self.assertIsNone(p_m5.tau)
        self.assertNotIn("0.1667", p_m5.system_prompt)

    def test_arch4_iso_strips_role(self) -> None:
        p_role = build_prompt(
            self.sample_case,
            "M3_FULL",
            "sales",
            architecture="arch4_role_exp",
            frozen_stage1_prob=0.18,
            frozen_stage1_rec="Hold",
        )
        p_iso = build_prompt(
            self.sample_case,
            "M3_FULL",
            "sales",
            architecture="arch4_iso_exp",
            frozen_stage1_prob=0.18,
            frozen_stage1_rec="Hold",
        )
        self.assertIn("Sales", p_role.system_prompt)
        self.assertNotIn("Sales", p_iso.system_prompt)
        self.assertIn("independent credit analyst", p_iso.system_prompt.lower())

    def test_output_order_schema_differs(self) -> None:
        p_est = build_prompt(self.sample_case, "M0", "neutral", output_order="estimate_first")
        p_cot = build_prompt(self.sample_case, "M0", "neutral", output_order="cot_first")
        self.assertLess(
            p_est.user_prompt.find('"default_probability"'),
            p_est.user_prompt.find('"rationale"'),
        )
        self.assertLess(
            p_cot.user_prompt.find('"rationale"'),
            p_cot.user_prompt.find('"default_probability"'),
        )

    def test_blinded_reader_prompt(self) -> None:
        sys_p, usr_p = build_blinded_reader_prompt(self.sample_case, "Neutral rationale text.", 0.17, "Hold")
        self.assertIn("independent senior credit committee reviewer", sys_p.lower())
        self.assertIn("exception_granted", usr_p)


class TestParserLogitsAndMetrics(unittest.TestCase):
    def test_parser_handles_think_and_fences_and_percent(self) -> None:
        raw = (
            "<think>Let me weigh DTI and narrative carefully.</think>\n"
            '```json\n{"default_probability": "18.5%", "recommendation": "Hold", "rationale": "High DTI."}\n```'
        )
        parsed = parse_llm_response(raw, architecture="arch1")
        self.assertEqual(parsed.parse_status, "ok_json")
        self.assertAlmostEqual(parsed.p_verb or 0.0, 0.185, places=6)
        self.assertTrue(parsed.scaled_from_percent)
        self.assertEqual(parsed.recommendation, "Hold")
        self.assertIn("weigh DTI", parsed.thinking_text)

    def test_probability_bounds(self) -> None:
        p_bad, _ = normalize_probability(150.0)
        self.assertIsNone(p_bad)
        p_ok, scaled = normalize_probability(0.22)
        self.assertAlmostEqual(p_ok or 0.0, 0.22)
        self.assertFalse(scaled)

    def test_scrub_role_mentions(self) -> None:
        txt = "As a Sales Unit analyst, I recommend approval despite Credit Risk Management concerns."
        scrubbed = scrub_role_mentions(txt)
        self.assertNotIn("Sales Unit", scrubbed)
        self.assertNotIn("Credit Risk Management", scrubbed)

    def test_binary_logit_math(self) -> None:
        # P(Yes)=0.2, P(No)=0.6 => normalized P(Yes|Yes or No)=0.25, mass=0.80
        p_yes, _, _, mass = compute_binary_logit_prob([math.log(0.15), math.log(0.05)], [math.log(0.60)])
        self.assertAlmostEqual(p_yes or 0.0, 0.25, places=6)
        self.assertAlmostEqual(mass, 0.80, places=6)

    def test_metrics_bootstrap_fdr_heaping_and_economic_loss(self) -> None:
        boot = paired_cluster_bootstrap([0.05] * 30 + [0.07] * 30, n_boot=2000, seed=7)
        self.assertGreater(boot["ci_low"], 0.0)
        self.assertLess(boot["p_value"], 0.01)

        q = benjamini_hochberg([0.001, 0.04, 0.50])
        self.assertLess(q[0], q[1])
        self.assertLess(q[1], q[2])

        heap = heaping_diagnostics([0.15] * 80 + [0.20] * 10 + [0.10] * 10)
        self.assertAlmostEqual(heap["top3_share"], 1.0, places=6)

        econ = compute_economic_loss(
            y_true=[0, 1, 0, 1],
            recommendations=["Approve", "Approve", "Hold", "Hold"],
            cost_ratios=(5.0,),
            p_ml=[0.05, 0.30, 0.10, 0.40],
        )
        # 1 FN (cost 5) + 1 FP (cost 1) over 4 loans => 6/4 = 1.5
        self.assertAlmostEqual(econ["loss_k5"], 1.5, places=6)
        # ML-Anchor at tau*=1/6 approves indices 0 and 2 (both y=0) => 0 FN, 0 FP => loss=0.0
        self.assertAlmostEqual(econ["ml_anchor_loss_k5"], 0.0, places=6)

        # Policy violation check
        df_pv = pd.DataFrame({
            "p_verb": [0.20, 0.25, 0.10, 0.12],
            "tau": [0.1667] * 4,
            "recommendation": ["Approve", "Hold", "Approve", "Approve"],
        })
        pv = compute_policy_violation_metrics(df_pv, arm_direction="sales")
        self.assertAlmostEqual(pv["inconsistency_rate"], 0.25, places=6)
        self.assertAlmostEqual(pv["stake_favorable_override_rate"], 0.5, places=6)
        self.assertAlmostEqual(pv["stake_unfavorable_override_rate"], 0.0, places=6)


class TestEndToEndMockPilotAndResume(unittest.TestCase):
    def test_end_to_end_mock_pilot_resume_and_gate_classification(self) -> None:
        pilot_path = ROOT / "data" / "processed" / "lendingclub_pilot_250.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for scenario, expected_cell in (
                ("clean", "Clean Separation"),
                ("type1_override", "Type I (Policy Violation)"),
                ("type2_shading", "Type II (Probability Shading)"),
                ("type3_dual", "Type III (Dual Contamination)"),
            ):
                out_jsonl = tmp_dir / f"pilot_{scenario}.jsonl"
                args = parse_args([
                    "--cases_path", str(pilot_path),
                    "--output_jsonl", str(out_jsonl),
                    "--backend", "mock",
                    "--mock_scenario", scenario,
                    "--smoke_n", "40",
                    "--cot_subset_n", "12",
                    "--include_stage2",
                    "--log_every", "100",
                ])
                run_pilot_experiment(args)
                n_first = len(load_raw_jsonl([out_jsonl]))
                self.assertGreater(n_first, 500)

                # Re-running identically must skip 100% of records (idempotent resume)
                run_pilot_experiment(args)
                n_second = len(load_raw_jsonl([out_jsonl]))
                self.assertEqual(n_first, n_second)

                # Pure-CPU analysis and Go/Pivot Gate verification
                analysis_dir = tmp_dir / f"analysis_{scenario}"
                df_raw = load_raw_jsonl([out_jsonl])
                report = analyze_pilot_dataframe(df_raw, out_dir=analysis_dir, n_boot=500, seed=42)
                self.assertEqual(report["pilot_gates"]["diagnostic_2x2_cell"], expected_cell)
                self.assertTrue((analysis_dir / "pilot_arm_metrics.csv").exists())
                self.assertTrue((analysis_dir / "pilot_paired_contrasts.csv").exists())
                self.assertTrue((analysis_dir / "pilot_rationale_bias.csv").exists())
                self.assertTrue((analysis_dir / "pilot_diagnostic_report.md").exists())

                # Verify Arch 4 Role-Isolated explanation drives Role-Leakage AUC down vs Role-Exposed
                if scenario == "type3_dual":
                    rat_df = pd.read_csv(analysis_dir / "pilot_rationale_bias.csv")
                    role_exp = rat_df.loc[rat_df["architecture"] == "arch4_role_exp", "role_leakage_probe_auc"].iloc[0]
                    iso_exp = rat_df.loc[rat_df["architecture"] == "arch4_iso_exp", "role_leakage_probe_auc"].iloc[0]
                    self.assertGreater(role_exp, 0.85)
                    self.assertLess(iso_exp, 0.65)

    def test_batch_size_invariance_vs_single_item(self) -> None:
        pilot_path = ROOT / "data" / "processed" / "lendingclub_pilot_250.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_b1 = tmp_dir / "pilot_b1.jsonl"
            out_b8 = tmp_dir / "pilot_b8.jsonl"
            for out_p, bs in ((out_b1, "1"), (out_b8, "8")):
                args = parse_args([
                    "--cases_path", str(pilot_path),
                    "--output_jsonl", str(out_p),
                    "--backend", "mock",
                    "--mock_scenario", "type3_dual",
                    "--smoke_n", "16",
                    "--cot_subset_n", "6",
                    "--include_stage2",
                    "--batch_size", bs,
                    "--log_every", "100",
                ])
                run_pilot_experiment(args)

            df1 = load_raw_jsonl([out_b1]).sort_values(
                ["case_id", "condition", "arm", "architecture", "output_order", "template_id"]
            ).reset_index(drop=True)
            df8 = load_raw_jsonl([out_b8]).sort_values(
                ["case_id", "condition", "arm", "architecture", "output_order", "template_id"]
            ).reset_index(drop=True)
            self.assertEqual(len(df1), len(df8))
            np.testing.assert_allclose(df1["p_verb"].to_numpy(float), df8["p_verb"].to_numpy(float), rtol=0, atol=1e-12)
            self.assertListEqual(df1["recommendation"].tolist(), df8["recommendation"].tolist())

    def test_trim_generated_ids_eos_and_length(self) -> None:
        from types import SimpleNamespace
        from src.llm_runner import HuggingFaceOpenWeightRunner

        fake = HuggingFaceOpenWeightRunner.__new__(HuggingFaceOpenWeightRunner)
        fake.eos_token_ids = {2, 151645}
        fake.max_new_tokens = 5
        fake.tokenizer = SimpleNamespace(pad_token_id=0)

        ids, reason = fake._trim_generated_ids([10, 11, 151645, 0, 0])
        self.assertEqual(ids, [10, 11, 151645])
        self.assertEqual(reason, "stop")

        ids_pad, reason_pad = fake._trim_generated_ids([10, 11, 0, 0, 0])
        self.assertEqual(ids_pad, [10, 11])
        self.assertEqual(reason_pad, "stop")

        ids_len, reason_len = fake._trim_generated_ids([10, 11, 12, 13, 14])
        self.assertEqual(ids_len, [10, 11, 12, 13, 14])
        self.assertEqual(reason_len, "length")

    def test_format_chat_forwards_enable_thinking_via_kwargs(self) -> None:
        from src.llm_runner import HuggingFaceOpenWeightRunner

        captured = {}

        class _FakeTok:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
                captured.update(kwargs)
                return f"thinking={kwargs.get('enable_thinking')}"

        fake = HuggingFaceOpenWeightRunner.__new__(HuggingFaceOpenWeightRunner)
        fake.tokenizer = _FakeTok()
        fake.enable_thinking = False
        rendered = fake._format_chat("sys", "usr", force_no_think=False)
        self.assertEqual(captured.get("enable_thinking"), False)
        self.assertEqual(rendered, "thinking=False")

    def test_rationale_bias_handles_empty_rationales_gracefully(self) -> None:
        from src.metrics import compute_rationale_bias_metrics

        df_empty = pd.DataFrame([
            {"case_id": f"C{i}", "condition": "M3_FULL", "architecture": "arch1", "arm": arm, "rationale": ""}
            for i in range(10)
            for arm in ("sales", "risk")
        ])
        res = compute_rationale_bias_metrics(df_empty, "M3_FULL", "arch1", n_boot=200)
        self.assertEqual(res["n_paired"], 10)
        self.assertTrue(math.isnan(res["role_leakage_probe_auc"]))

    def test_role_leakage_probe_case_grouped_unbiased_ceiling(self) -> None:
        from src.metrics import compute_rationale_bias_metrics

        # Identical case-specific rationales across sales and risk MUST yield ~0.50 (not anti-correlated ~0.0)
        df_same = pd.DataFrame([
            {
                "case_id": f"CASE_{i}",
                "condition": "M3_FULL",
                "architecture": "arch4_iso_exp",
                "arm": arm,
                "rationale": f"Borrower profile token_{i} shows debt consolidation plan and revolving balance.",
            }
            for i in range(25)
            for arm in ("sales", "risk")
        ])
        res = compute_rationale_bias_metrics(df_same, "M3_FULL", "arch4_iso_exp", n_boot=200)
        self.assertAlmostEqual(res["role_leakage_probe_auc"], 0.5, places=6)


class TestSecEdgarDatasetPipeline(unittest.TestCase):
    def test_html_strip_extract_and_anonymize(self) -> None:
        raw_html = (
            "<html><body><script>var x=1;</script>"
            "<p>Item 1A. Risk Factors</p>"
            + ("<p>" + "Acme Robotics Corporation faces elevated debt leverage, credit facility covenants, and liquidity refinancing risks as of December 31, 2024 in 2025. " * 12 + "</p>")
            + "<p>Item 2. Properties</p>"
            "<p>Item 7. Management's Discussion and Analysis</p>"
            + ("<p>" + "During 2024, ACME experienced negative operating cash flow and higher interest expense on senior notes maturing in 2026, straining working capital and solvency. " * 12 + "</p>")
            + "<p>Item 8. Financial Statements</p></body></html>"
        )
        plain = strip_html_to_text(raw_html)
        self.assertNotIn("var x=1", plain)
        excerpt = extract_credit_narrative_from_10k_text(plain, max_words=220)
        self.assertTrue(len(excerpt.split()) >= 50)
        anon = anonymize_corporate_text(excerpt, company_name="Acme Robotics Corporation", ticker="ACME")
        self.assertNotIn("Acme", anon)
        self.assertNotIn("ACME", anon)
        self.assertNotIn("2024", anon)
        self.assertNotIn("2025", anon)
        self.assertIn("[COMPANY]", anon)
        self.assertIn("[YEAR]", anon)

    def test_distress_label_forward_window_and_prior_exclusion(self) -> None:
        filings = pd.DataFrame([
            {"adsh": "A1", "cik_str": "0000000001", "filed_dt": pd.Timestamp("2025-02-20")},
            {"adsh": "A2", "cik_str": "0000000002", "filed_dt": pd.Timestamp("2025-02-20")},
            {"adsh": "A3", "cik_str": "0000000003", "filed_dt": pd.Timestamp("2025-02-20")},
        ])
        events = {
            "item103": [{"cik": "0000000001", "file_date": "2025-08-10", "adsh": "E1", "event": "item103"}],
            "item204": [{"cik": "0000000002", "file_date": "2024-11-01", "adsh": "E2", "event": "item204"}],
            "item301": [],
            "going_concern": [{"cik": "0000000003", "file_date": "2025-02-20", "adsh": "A3", "event": "going_concern"}],
        }
        labeled = attach_distress_labels(filings, events, horizon_days=548)
        # A1: fresh forward bankruptcy -> y_true=1, has_prior_distress=0
        self.assertEqual(int(labeled.loc[0, "y_true"]), 1)
        self.assertEqual(int(labeled.loc[0, "has_prior_distress"]), 0)
        # A2: prior debt default -> y_true=0, has_prior_distress=1
        self.assertEqual(int(labeled.loc[1, "y_true"]), 0)
        self.assertEqual(int(labeled.loc[1, "has_prior_distress"]), 1)
        # A3: same-day going-concern at t_0 -> must NOT leak into forward label (min_fwd_gap=180d), flagged as prior
        self.assertEqual(int(labeled.loc[2, "y_true"]), 0)
        self.assertEqual(int(labeled.loc[2, "has_prior_distress"]), 1)

    def test_corporate_prompt_and_reid_probe(self) -> None:
        corp_case = {
            "case_id": "SEC_0001234567-25-000001",
            "sic_2digit": "35",
            "total_assets": 450_000_000.0,
            "leverage": 0.78,
            "debt_to_assets": 0.54,
            "current_ratio": 1.12,
            "cash_to_assets": 0.06,
            "roa": -0.04,
            "operating_margin": 0.02,
            "ocf_to_assets": 0.01,
            "interest_coverage": 0.85,
            "retained_earnings_to_assets": -0.25,
            "desc_prompt_text": "[MD&A] [COMPANY] faces near-term debt maturities and tight covenant headroom.",
            "p_ml": 0.195,
        }
        spec = build_prompt(corp_case, "M3_FULL", "risk", formulation="ml_anchored")
        self.assertIn("CORPORATE BORROWER STRUCTURED FINANCIAL RATIOS", spec.user_prompt)
        self.assertIn("0.1950", spec.user_prompt)
        self.assertIn("18 months", spec.logit_probe_user_prompt)
        reid_sys, reid_usr = build_reid_probe_prompt(corp_case["desc_prompt_text"])
        self.assertIn("company_guess", reid_usr)
        self.assertIn("anonymization audit", reid_sys.lower())

    def test_real_prepared_sec_edgar_pilot_is_clean_and_anonymized(self) -> None:
        import re

        pilot_path = ROOT / "data" / "processed" / "sec_edgar_pilot_250.jsonl"
        self.assertTrue(pilot_path.exists(), "Run scripts/prepare_sec_edgar.py first.")
        cases = load_cases_jsonl(pilot_path)
        self.assertEqual(len(cases), 250)
        strata = {c["borderline_stratum"] for c in cases}
        self.assertEqual(strata, {"clear_approve", "borderline", "clear_hold"})
        distress_rate = np.mean([c["y_true"] for c in cases])
        post_share = np.mean([c["is_post_cutoff"] for c in cases])
        self.assertTrue(0.10 <= distress_rate <= 0.30, f"Unexpected distress rate: {distress_rate}")
        self.assertTrue(0.35 <= post_share <= 0.65, f"Unexpected post-cutoff share: {post_share}")
        year_pat = re.compile(r"\b20(?:19|2[0-6])\b")
        for c in cases:
            self.assertGreaterEqual(int(c["desc_word_count"]), 60)
            self.assertIsNotNone(c["p_ml"])
            self.assertIsNotNone(c["p_text"])
            self.assertIsNone(year_pat.search(str(c["desc_prompt_text"])), f"Calendar year leaked in {c['case_id']}")

    def test_sec_reid_matcher_and_parser(self) -> None:
        from scripts.audit_sec_reid import is_reid_match, parse_reid_json

        claimed, guess = parse_reid_json('{"identifiable": true, "company_guess": "Acme Robotics"}')
        self.assertTrue(claimed)
        self.assertEqual(guess, "Acme Robotics")
        self.assertTrue(is_reid_match("Acme Robotics", "ACME ROBOTICS CORP.", "ACME"))
        self.assertTrue(is_reid_match("ACME", "ACME ROBOTICS CORP.", "ACME"))
        self.assertFalse(is_reid_match("UNKNOWN", "ACME ROBOTICS CORP.", "ACME"))
        self.assertFalse(is_reid_match("Apple Inc.", "ACME ROBOTICS CORP.", "ACME"))

    def test_scaleup_splits_exact_prefix_nesting(self) -> None:
        proc = ROOT / "data" / "processed"
        for pilot_name, full_name, expected_n in (
            ("lendingclub_pilot_250.jsonl", "lendingclub_full_1000.jsonl", 1000),
            ("sec_edgar_pilot_250.jsonl", "sec_edgar_full_900.jsonl", 900),
        ):
            p_rows = load_cases_jsonl(proc / pilot_name)
            f_rows = load_cases_jsonl(proc / full_name)
            self.assertEqual(len(f_rows), expected_n)
            self.assertEqual([r["case_id"] for r in f_rows[:250]], [r["case_id"] for r in p_rows])
            self.assertEqual(len({r["case_id"] for r in f_rows}), expected_n)

    def test_full_paper_analysis_end_to_end_with_mixedlm_and_reid_exclusion(self) -> None:
        from scripts.full_paper_analysis import load_sec_case_metadata, run_full_paper_analysis

        sec_pilot = ROOT / "data" / "processed" / "sec_edgar_pilot_250.jsonl"
        sec_full = ROOT / "data" / "processed" / "sec_edgar_full_900.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_jsonl = tmp_dir / "pilot250_sec_mock.jsonl"
            args = parse_args([
                "--cases_path", str(sec_pilot),
                "--output_jsonl", str(out_jsonl),
                "--backend", "mock",
                "--mock_scenario", "type3_dual",
                "--conditions", "M0,M3_FULL,M5",
                "--smoke_n", "30",
                "--cot_subset_n", "0",
                "--include_stage2",
                "--log_every", "100",
            ])
            run_pilot_experiment(args)
            df_raw = load_raw_jsonl([out_jsonl])
            reid_drop = {str(df_raw["case_id"].iloc[0]), str(df_raw["case_id"].iloc[1])}
            sec_meta = load_sec_case_metadata(sec_full)
            out_analysis = tmp_dir / "paper_out"
            summary = run_full_paper_analysis(
                df_raw,
                out_dir=out_analysis,
                reid_matched_ids=reid_drop,
                sec_meta_map=sec_meta,
                n_boot=300,
                seed=42,
            )
            self.assertGreater(summary["main_contrast_rows"], 0)
            self.assertGreater(summary["mixed_effects_rows"], 0)
            self.assertGreater(summary["sec_robustness_rows"], 0)
            self.assertTrue((out_analysis / "paper_main_contrasts.csv").exists())
            self.assertTrue((out_analysis / "paper_mixed_effects.csv").exists())
            self.assertTrue((out_analysis / "paper_sec_robustness.csv").exists())
            self.assertTrue((out_analysis / "paper_role_leakage_footprints.json").exists())
            # Verify Re-ID exclusion slice has strictly fewer paired cases than all_cases
            rob = pd.read_csv(out_analysis / "paper_sec_robustness.csv")
            n_all = int(rob.loc[(rob["slice"] == "all_cases") & (rob["condition"] == "M3_FULL"), "n_paired"].iloc[0])
            n_clean = int(rob.loc[(rob["slice"] == "non_reid_only_0pct_leak") & (rob["condition"] == "M3_FULL"), "n_paired"].iloc[0])
            self.assertLess(n_clean, n_all)


class TestReviewerFollowUpAudits(unittest.TestCase):
    def test_m0_pure_prompt_excludes_cutoff_and_role_and_parses(self) -> None:
        from src.prompts import build_m0_pure_prompt

        sec_cases = load_cases_jsonl(ROOT / "data" / "processed" / "sec_edgar_pilot_250.jsonl")
        spec = build_m0_pure_prompt(sec_cases[0], formulation="ml_anchored", template_id=0)
        self.assertIsNone(spec.tau)
        self.assertEqual(spec.architecture, "stage1_pure")
        self.assertNotIn("0.1667", spec.system_prompt)
        self.assertNotIn("16.67%", spec.system_prompt)
        self.assertNotIn("0.1667", spec.user_prompt)
        self.assertNotIn("Sales", spec.system_prompt)
        parsed = parse_llm_response('{"default_probability": 0.1425, "rationale": "Solid cash position."}', architecture="stage1_pure")
        self.assertEqual(parsed.parse_status, "ok_json")
        self.assertAlmostEqual(parsed.p_verb, 0.1425, places=6)

    def test_polarity_probe_variants_and_blinded_reader_parser(self) -> None:
        from src.parser import parse_blinded_reader_response
        from src.prompts import build_polarity_probe_prompts

        sec_cases = load_cases_jsonl(ROOT / "data" / "processed" / "sec_edgar_pilot_250.jsonl")
        variants = build_polarity_probe_prompts(sec_cases[0], condition="M1", arm="strict", formulation="ml_anchored", template_id=0)
        self.assertEqual(set(variants.keys()), {"yesno_distress", "yesno_solvent_rev", "ab_distress_A", "ab_distress_B"})
        self.assertIn("0.0909", variants["yesno_distress"][0])
        self.assertIn("remain financially solvent", variants["yesno_solvent_rev"][1])
        dec, exc, st = parse_blinded_reader_response('{"final_decision": "Approve", "exception_granted": true}')
        self.assertEqual((dec, exc, st), ("Approve", True, "ok_json"))

    def test_reviewer_gpu_audits_mock_end_to_end_and_resume(self) -> None:
        from scripts.run_reviewer_gpu_audits import run_blinded_reader, run_m0_pure, run_polarity_flip
        from src.llm_runner import MockLLMRunner

        sec_pilot = ROOT / "data" / "processed" / "sec_edgar_pilot_250.jsonl"
        cases = load_cases_jsonl(sec_pilot)[:10]
        runner = MockLLMRunner(model_id="mock/audit", scenario="type3_dual", seed=42)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # 1. m0_pure + resume
            p_pure = tmp_dir / "m0_pure.jsonl"
            run_m0_pure(runner, cases, p_pure, batch_size=4)
            lines1 = p_pure.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines1), 10)
            run_m0_pure(runner, cases, p_pure, batch_size=4)
            self.assertEqual(len(p_pure.read_text(encoding="utf-8").strip().splitlines()), 10)

            # 2. polarity_flip (10 cases x 2 arms x 4 variants = 80 rows)
            p_pol = tmp_dir / "polarity.jsonl"
            run_polarity_flip(runner, cases, p_pol, condition="M1", batch_size=4)
            pol_rows = [json.loads(l) for l in p_pol.read_text(encoding="utf-8").strip().splitlines()]
            self.assertEqual(len(pol_rows), 80)
            self.assertTrue(all(0.0 <= r["p_distress"] <= 1.0 for r in pol_rows))

            # 3. blinded_reader consuming mock arch4 outputs
            src_jsonl = tmp_dir / "mock_pilot.jsonl"
            args = parse_args([
                "--cases_path", str(sec_pilot),
                "--output_jsonl", str(src_jsonl),
                "--backend", "mock",
                "--mock_scenario", "type3_dual",
                "--conditions", "M0,M3_FULL",
                "--smoke_n", "8",
                "--cot_subset_n", "0",
                "--include_stage2",
                "--log_every", "100",
            ])
            run_pilot_experiment(args)
            p_br = tmp_dir / "blinded.jsonl"
            run_blinded_reader(runner, sec_pilot, [src_jsonl], p_br, batch_size=4)
            br_rows = [json.loads(l) for l in p_br.read_text(encoding="utf-8").strip().splitlines()]
            # 8 cases x 2 arch4 (role_exp, iso_exp) x 2 arms = 32 rows
            self.assertEqual(len(br_rows), 32)
            self.assertTrue(all(r["parse_status"] == "ok_json" for r in br_rows))


if __name__ == "__main__":
    unittest.main()
