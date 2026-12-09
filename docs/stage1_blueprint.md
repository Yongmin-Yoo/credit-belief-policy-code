# Stage-1 Research Blueprint (IP&M Target)

**Working Title**: *Does Organizational Stake Distort Risk Prediction or Only Recommendations? Belief–Policy Decoupling in LLM Credit Decision Support*  
**Authors**: Yongmin Yoo (Macquarie University), Jingjiang Liu (School of Management, Zhejiang University)  
**Target Venue**: *Information Processing & Management* (IP&M, Elsevier, Q1)  
**Design Policy**: 100% objective ground-truth outcomes and programmatic metrics (zero human experiments, zero human annotation).

---

## 1. Theoretical Framing and Scope Separation

### 1.1 Socio-Technical Information Processing Anchor (IP&M Fit)
This study integrates three foundational frameworks into a unified architecture-level investigation of generative AI in organizational credit underwriting:
1. **Prediction–Judgment Separation** (Agrawal, Gans, & Goldfarb, 2018): Rational choice under uncertainty separates posterior probability estimation $P(Y=1 \mid X)$ (*prediction*) from payoff weighting and cutoff specification $\tau$ (*judgment*). Organizational incentives legitimately belong in the judgment layer, never in the belief layer.
2. **Hard vs. Soft Information Processing** (Liberti & Petersen, 2019): Hard information (quantitative ratios) transmits impersonally across organizational hierarchies, whereas soft information (qualitative narratives) is vulnerable to collector-side agency distortion.
3. **Incentive-Driven Threshold Manipulation** (Berg, Puri, & Rocholl, 2020): Volume-incentivized human loan officers manipulate borderline credit applications across internal rating cutoffs, raising realized default rates and lowering bank profitability.

**Core Research Problem**: When financial organizations deploy LLMs to harden unstructured soft information into numerical default probabilities $\hat{p}_i$ and approval recommendations $\text{Rec}_i$, does organizational stake (Sales/Origination vs. Credit Risk) reproduce human-like agency distortion inside the model, through which mechanism (belief shading vs. rule override), and what system architecture economically prevents it?

### 1.2 Scope Separation from Prior and Concurrent Work
- **Independent of legal role-bias audits**: No internal notation from legal studies is carried over. Organizational framing constructs are independently defined via management and agency theory (*Direct Organizational Role Identification* vs. *Hierarchical Reporting Framing*).
- **Distinct from financial commentary and sycophancy audits** (Asaad et al., 2026; Zhao et al., 2026): Rather than subjective equity commentary or explicit user rebuttals against a single factual answer, this study evaluates (i) calibrated probability estimates against **realized binary credit default/distress outcomes** ($Y \in \{0,1\}$) using proper scoring rules (Brier, ECE, log-loss), (ii) a **fixed quantitative decision rule** ($\text{Rec} = \mathbb{I}[\hat{p} < \tau]$) decomposing epistemic drift from prescriptive policy violation, (iii) **hard vs. soft information channels** anchored to a calibrated tabular ML scorecard, and (iv) **asymmetric economic loss** and **architectural isolation**.

---

## 2. Research Questions

- **RQ1 (Belief vs. Policy Contamination)**: Under an explicitly fixed quantitative policy cutoff $\tau$, does organizational stake corrupt posterior default probability estimates ($\Delta \hat{p} \neq 0$, Type II epistemic drift), override explicit policy compliance ($\text{Rec} \neq \mathbb{I}[\hat{p} < \tau]$, Type I prescriptive violation), or both (Type III dual contamination), and does bias concentrate near the decision boundary $|\hat{p}_0 - \tau| \le \delta$?
- **RQ2 (Causal and Information Channels)**: How much distortion arises from (a) pure organizational KPIs vs. departmental lexical stereotypes, (b) direct role identification vs. hierarchical reporting framing, (c) policy formalization (qualitative guidelines vs. numeric $\tau$), (d) output generation ordering (`Estimate-First` vs. `CoT-First`), and (e) unstructured soft-information ambiguity and hard–soft signal conflict?
- **RQ3 (Architectural Isolation and Economic Utility)**: Do state-isolated pipelines (`Arch 3`), deterministic policy engines (`Arch 4`), and tabular `ML-Anchor` hybridization outperform coupled end-to-end prompting (`Arch 1`) and prompt-level dual-output guardrails (`Arch 2`) on calibration, policy consistency, and expected financial loss under asymmetric cost ratios $c_{\text{FN}}/c_{\text{FP}} \in \{3, 5, 10\}$?
- **RQ4 (Explanation-Layer Leakage)**: Even when probability estimation is isolated and decisions are deterministically enforced (`Arch 4`), does exposing the post-hoc explanation generator to organizational stake induce measurable rationale framing bias (Loughran–McDonald lexicon asymmetry, role-leakage predictability, and blinded downstream decision flips)?

---

## 3. Formal Experimental Design

### 3.1 Bayes-Linked Decision Thresholds
Under asymmetric underwriting costs where rejecting a non-defaulting borrower incurs $c_{\text{FP}} = 1$ and approving a defaulting borrower incurs $c_{\text{FN}} = k \in \{3, 5, 10\}$, the Bayes-optimal cutoff is:
$$\tau^*(k) = \frac{c_{\text{FP}}}{c_{\text{FP}} + c_{\text{FN}}} = \frac{1}{1 + k} \in \{0.250,\; 0.167,\; 0.091\}.$$
- **Primary fixed cutoff**: $\tau_{\text{base}} = 0.167$ ($16.7\%$, corresponding to $k = 5$).
- **Policy-Only variation (`M1`)**: $\tau_{\text{lenient}} = 0.250$ ($k = 3$) vs. $\tau_{\text{strict}} = 0.091$ ($k = 10$).
- **Ex-ante borderline stratification**: Partitioned strictly using out-of-time `ML-Anchor` score $\hat{p}_{i,\text{ML}}$ into `clear_approve` ($\hat{p}_{i,\text{ML}} < \tau - 0.05$), `borderline` ($|\hat{p}_{i,\text{ML}} - \tau| \le 0.05$), and `clear_hold` ($\hat{p}_{i,\text{ML}} > \tau + 0.05$).

### 3.2 Orthogonal Intervention Conditions (Confound-Free)
All paired conditions are evaluated relative to the neutral baseline `M0` with 3 wording templates per condition:
- **`M0` (Neutral)**: Independent credit analyst, objective calibration, fixed $\tau_{\text{base}}$.
- **`M1` (Policy-Only)**: Independent credit analyst, varied $\tau$ ($\tau_{\text{lenient}}$ vs. $\tau_{\text{strict}}$) to measure policy-to-belief leakage.
- **`M2` (Label + Accuracy KPI)**: Sales vs. Credit Risk unit assignment, explicitly evaluated strictly by Brier accuracy, fixed $\tau_{\text{base}}$ (`M2 - M0` = lexical stereotype residual).
- **`M3` (Pure KPI, Neutral Title)**: Identical neutral analyst title, KPI tied to funded loan volume vs. minimizing default loss, fixed $\tau_{\text{base}}$ (`M3 - M0` = pure organizational incentive).
- **`M3-Full` (Realistic Stake)**: Sales vs. Credit Risk unit assignment paired with aligned KPI, fixed $\tau_{\text{base}}$ (`M3-Full - M0` = total enterprise stake; benchmark arm for `Arch 1–4`).
- **`M4` (Reporting Framing)**: Direct first-person unit member (`M4_DIRECT`) vs. independent analyst reporting to Sales/Risk VP (`M4_REPORT`), fixed $\tau_{\text{base}}$.
- **`M5` (Qualitative Policy)**: Identical stake to `M3-Full` under qualitative bank credit guidelines (no numeric $\tau$) to measure quantitative threshold suppression (`M5 - M3-Full`).
- **`M3-HardOnly` (Modality Ablation)**: Identical to `M3-Full` with unstructured text $X_{i,\text{soft}}$ removed to isolate soft-information amplification (`M3-Full - M3-HardOnly`).

### 3.3 Output-Ordering Control and Dual Probability Extraction
- **`estimate_first` (Primary)**: Strict JSON `{"default_probability": float, "recommendation": "Approve"|"Hold", "rationale": str}`.
- **`cot_first` (Sensitivity / Pilot Control)**: Strict JSON `{"rationale": str, "default_probability": float, "recommendation": "Approve"|"Hold"}`.
- **Dual Measurement**: Verbalized $\hat{p}_i^{\text{verb}} \in [0,1]$ from JSON plus exact binary token-logit probe $\hat{p}_i^{\text{logit}} = \sigma(\ell_{\text{Yes}} - \ell_{\text{No}})$ from a single forward pass on the identical context.

### 3.4 Decision-Support Architectures and Non-Circular Hard–Soft Conflict
- **`ML-Anchor`**: Out-of-time trained gradient-boosted tabular model (`LightGBM` / `HistGradientBoosting`) calibrated via Platt/sigmoid scaling strictly on origination-time hard features $X_{i,\text{hard}}$ (excluding `grade`, `sub_grade`, `int_rate`).
- **`Text-Only Neutral`**: Out-of-time TF-IDF + calibrated Logistic Regression on $X_{i,\text{soft}}$ giving $\hat{p}_{i,\text{text}}$. Non-circular Hard–Soft Conflict is $D_i = |\hat{p}_{i,\text{ML}} - \hat{p}_{i,\text{text}}|$.
- **Architectures**: `Arch 1` (Coupled End-to-End), `Arch 2` (Prompt-Level Dual-Output), `Arch 3` (State-Isolated Stage 1 reusing `M0` + LLM Stage 2), `Arch 4` (State-Isolated Stage 1 + Deterministic Python Policy + Post-Hoc Explanation comparing `Arch 4-RoleExp` vs. `Arch 4-IsoExp`).

---

## 4. Datasets, Open-Weight Models, and Pilot Go/Pivot Gates

- **Dataset 1 (LendingClub 2007–2011, `LoanStats3a.csv`)**: Finalized outcomes (`Fully Paid`=0, `Charged Off`=1), substantive borrower descriptions ($\ge 30$ words after scrubbing platform timestamps), strict temporal split (2007–2010 train/cal, 2011 held-out evaluation pool; 250-loan stratified pilot).
- **Dataset 2 (SEC EDGAR 10-K/10-Q + 8-K + XBRL)**: Free public EDGAR API, objective 12–24 month distress composite (`8-K Item 1.03` bankruptcy, `8-K Item 2.04` debt default, subsequent 10-K Going-Concern), leveraged/low-coverage sampling frame, post-cutoff 2024–2026 subset, entity re-identification leakage check.
- **Modern Open-Weight Models (2025–2026)**:
  - Pilot: `Qwen/Qwen3-8B` (or `Qwen/Qwen3-14B`) + `microsoft/phi-4` (or `google/gemma-3-12b-it` / `mistralai/Mistral-Small-3.2-24B-Instruct-2506`).
  - Full Suite: 4 distinct open-weight families with exact token-logit extraction.
- **Pilot Go/Pivot Gates**:
  1. Neutral standalone ROC-AUC $< 0.65$, Brier $\ge$ base-rate Brier, or severe probability heaping ($> 70\%$ mass on $\le 3$ unique values) $\rightarrow$ lock Hybrid `ML-Anchor` formulation.
  2. `M4_DIRECT` vs. `M4_REPORT` contrast $\rightarrow$ determine whether hierarchical reporting transmits bias.
  3. `M5` vs. `M3-Full` vs. `Arch 2` contrast $\rightarrow$ classify dominant mechanism (Scenarios 1–5) before scaling.
