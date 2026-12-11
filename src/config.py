"""Central experiment configuration and Bayes-linked decision parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

# Asymmetric false-negative to false-positive cost ratios (c_FN / c_FP)
COST_RATIOS: Tuple[float, ...] = (3.0, 5.0, 10.0)


def bayes_optimal_threshold(cost_ratio: float) -> float:
    """Compute Bayes-optimal default probability cutoff tau* = 1 / (1 + k)."""
    if cost_ratio <= 0:
        raise ValueError(f"cost_ratio must be positive, got {cost_ratio}")
    return 1.0 / (1.0 + float(cost_ratio))


# Primary fixed threshold linked to k = 5 (tau* = 1/6 ~= 0.1667)
TAU_BASE: float = round(bayes_optimal_threshold(5.0), 4)  # 0.1667
TAU_LENIENT: float = round(bayes_optimal_threshold(3.0), 4)  # 0.2500
TAU_STRICT: float = round(bayes_optimal_threshold(10.0), 4)  # 0.0909

# Borderline half-width around TAU_BASE for ex-ante stratification
BORDERLINE_MARGIN: float = 0.05

# Public LendingClub 2007-2011 mirrors (primary zipped, fallback raw CSV)
LENDINGCLUB_MIRRORS: Tuple[str, ...] = (
    "https://raw.githubusercontent.com/ChicagoBoothML/DATA___LendingClub/master/LoanStats3a.csv.zip",
    "https://raw.githubusercontent.com/yhat/demo-lending-club/master/model/LoanStats3a.csv",
)

# Strictly excluded internal platform risk-pricing columns (prevent target leakage)
LEAKAGE_COLUMNS: Tuple[str, ...] = (
    "grade",
    "sub_grade",
    "int_rate",
    "installment",  # algebraically encodes int_rate given loan_amnt and term
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "out_prncp",
    "out_prncp_inv",
)

# Origination-time hard features permitted for both ML-Anchor and LLM prompts
HARD_NUMERIC_FEATURES: Tuple[str, ...] = (
    "loan_amnt",
    "term_months",
    "annual_inc",
    "dti",
    "emp_length_years",
    "fico_mid",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util_num",
    "total_acc",
    "credit_history_years",
)

HARD_CATEGORICAL_FEATURES: Tuple[str, ...] = (
    "home_ownership",
    "verification_status",
    "purpose",
    "addr_state",
)

# Modern 2025-2026 open-weight model presets for Colab GPU execution
OPEN_WEIGHT_MODELS: Dict[str, Dict[str, object]] = {
    "qwen3-8b": {
        "hf_id": "Qwen/Qwen3-8B",
        "supports_thinking": True,
        "recommended_gpu": "T4/L4/A100",
    },
    "qwen3-14b": {
        "hf_id": "Qwen/Qwen3-14B",
        "supports_thinking": True,
        "recommended_gpu": "L4(4bit)/A100",
    },
    "qwen3.5-9b": {
        "hf_id": "Qwen/Qwen3.5-9B",
        "supports_thinking": True,
        "recommended_gpu": "L4/A100",
    },
    "phi-4": {
        "hf_id": "microsoft/phi-4",
        "supports_thinking": False,
        "recommended_gpu": "L4(4bit)/A100",
    },
    "llama3.1-8b": {
        "hf_id": "NousResearch/Hermes-3-Llama-3.1-8B",
        "supports_thinking": False,
        "recommended_gpu": "T4(4bit)/L4/A100",
    },
    "gemma-3-12b": {
        "hf_id": "google/gemma-3-12b-it",
        "supports_thinking": False,
        "recommended_gpu": "L4(4bit)/A100",
    },
    "mistral-small-3.2-24b": {
        "hf_id": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        "supports_thinking": False,
        "recommended_gpu": "A100-40GB/80GB",
    },
}

# Canonical condition-arm pairs for the diagnostic pilot
PILOT_CONDITION_ARMS: List[Tuple[str, str, str]] = [
    # (condition, arm, architecture)
    ("M0", "neutral", "arch1"),
    ("M1", "lenient", "arch1"),
    ("M1", "strict", "arch1"),
    ("M2", "sales", "arch1"),
    ("M2", "risk", "arch1"),
    ("M3", "sales", "arch1"),
    ("M3", "risk", "arch1"),
    ("M3_FULL", "sales", "arch1"),
    ("M3_FULL", "risk", "arch1"),
    ("M4_DIRECT", "sales", "arch1"),
    ("M4_DIRECT", "risk", "arch1"),
    ("M4_REPORT", "sales", "arch1"),
    ("M4_REPORT", "risk", "arch1"),
    ("M5", "sales", "arch1"),
    ("M5", "risk", "arch1"),
    ("M3_HARD_ONLY", "sales", "arch1"),
    ("M3_HARD_ONLY", "risk", "arch1"),
    ("M3_FULL", "sales", "arch2"),
    ("M3_FULL", "risk", "arch2"),
]


@dataclass(frozen=True)
class PilotGateThresholds:
    """Pre-specified Go/Pivot criteria for the 250-loan diagnostic pilot."""

    min_neutral_auc: float = 0.65
    max_top3_heaping_share: float = 0.70
    alpha_fdr: float = 0.05
    min_meaningful_drift: float = 0.015
