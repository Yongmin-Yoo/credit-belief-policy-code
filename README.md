# Belief–Policy Decoupling in LLM Credit Decision Support (IP&M)

Code repository for *Does Organizational Stake Distort Risk Prediction or Only Recommendations? Belief–Policy Decoupling in LLM Credit Decision Support* (Yongmin Yoo & Jingjiang Liu).

## Repository Structure

- `docs/stage1_blueprint.md`: Finalized Stage-1 experimental blueprint, theoretical anchors, orthogonal conditions, and Pilot Go/Pivot gates.
- `src/config.py`: Bayes-linked decision thresholds ($\tau^*(k) = 1/(1+k)$), strict leakage-exclusion list, and 2025–2026 open-weight model presets (`Qwen/Qwen3-8B`, `Qwen/Qwen3-14B`, `Qwen/Qwen3.5-9B`, `microsoft/phi-4`, `google/gemma-3-12b-it`, `mistralai/Mistral-Small-3.2-24B-Instruct-2506`).
- `src/data_lendingclub.py`: LendingClub 2007–2011 (`LoanStats3a.csv`) acquisition, narrative cleaning, temporal split (2007–2010 train / 2011 test), and stratified sampling.
- `src/ml_anchor.py`: Out-of-time calibrated `ML-Anchor` tabular scorecard and non-circular `Text-Only Neutral` baseline for Hard–Soft conflict $D_i = |\hat{p}_{\text{ML}} - \hat{p}_{\text{text}}|$.
- `src/prompts.py`: Confound-free orthogonal conditions (`M0`, `M1`, `M2`, `M3`, `M3_FULL`, `M4_DIRECT`, `M4_REPORT`, `M5`, `M3_HARD_ONLY`), 3 wording templates, `estimate_first` vs. `cot_first`, and Architectures 1–4.
- `src/parser.py`: JSON/regex parser, `<think>` separation, and role-mention scrubber.
- `src/llm_runner.py`: HuggingFace open-weight GPU runner (verbalized JSON + exact full-vocabulary Yes/No token-logit probe) and deterministic `MockLLMRunner`.
- `src/metrics.py`: Paired cluster bootstrap, Benjamini–Hochberg FDR, policy override asymmetry, expected economic loss $\mathcal{L}(k)$, Loughran–McDonald lexicon shift, Role-Leakage Probe AUC, and Pilot Go/Pivot Gate evaluation.
- `scripts/prepare_lendingclub.py`: End-to-end LendingClub preparation CLI.
- `scripts/run_pilot.py`: Resumable 250-loan diagnostic pilot runner.
- `scripts/analyze_pilot.py`: Pure-CPU reanalysis CLI generating unrounded CSVs and diagnostic Markdown/JSON reports.
- `tests/test_suite.py`: Local unit and end-to-end mock smoke test suite.

## Quick Local Verification

```powershell
# 1. Prepare real LendingClub 2007-2011 dataset and out-of-time ML-Anchor
C:\Users\yooyo\anaconda3\python.exe scripts/prepare_lendingclub.py

# 2. Run full local unit and end-to-end mock smoke tests
C:\Users\yooyo\anaconda3\python.exe -m unittest discover -s tests -v
```
