"""Out-of-time ML-Anchor tabular scorecard and non-circular Text-Only conflict baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import HARD_CATEGORICAL_FEATURES, HARD_NUMERIC_FEATURES


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute equal-width Expected Calibration Error (ECE)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    if n == 0:
        return float("nan")
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_t[mask].mean()) - float(y_p[mask].mean()))
    return float(ece)


def evaluate_prob_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute unrounded discrimination and calibration metrics."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    base_rate = float(y_t.mean())
    base_brier = float(brier_score_loss(y_t, np.full_like(y_p, base_rate)))
    return {
        "n": int(len(y_t)),
        "base_rate": base_rate,
        "roc_auc": float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else float("nan"),
        "brier": float(brier_score_loss(y_t, y_p)),
        "base_rate_brier": base_brier,
        "brier_skill_score": float(1.0 - brier_score_loss(y_t, y_p) / base_brier) if base_brier > 0 else float("nan"),
        "log_loss": float(log_loss(y_t, y_p, labels=[0, 1])),
        "ece_10": compute_ece(y_t, y_p, n_bins=10),
        "mean_pred": float(y_p.mean()),
    }


def _select_active_features(
    train_df: pd.DataFrame,
    numeric_candidates: Tuple[str, ...] = HARD_NUMERIC_FEATURES,
    categorical_candidates: Tuple[str, ...] = HARD_CATEGORICAL_FEATURES,
) -> Tuple[List[str], List[str]]:
    """Keep origination-time hard features that are not 100% missing in training."""
    num_cols = [
        c for c in numeric_candidates
        if c in train_df.columns and train_df[c].notna().sum() > 0
    ]
    cat_cols = [
        c for c in categorical_candidates
        if c in train_df.columns and train_df[c].nunique(dropna=True) > 1
    ]
    return num_cols, cat_cols


@dataclass
class AnchorArtifacts:
    """Outputs from fitting ML-Anchor and Text-Only baselines on out-of-time train data."""

    ml_backend_used: str
    active_numeric_features: List[str]
    active_categorical_features: List[str]
    p_ml_test: np.ndarray
    p_logreg_test: np.ndarray
    p_text_test: np.ndarray
    metrics_ml_test: Dict[str, float]
    metrics_logreg_test: Dict[str, float]
    metrics_text_test: Dict[str, float]


def fit_ml_anchor_and_text_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ml_backend: str = "auto",
    seed: int = 42,
    numeric_features: Tuple[str, ...] = HARD_NUMERIC_FEATURES,
    categorical_features: Tuple[str, ...] = HARD_CATEGORICAL_FEATURES,
    text_col: str = "desc_clean",
    fit_text_model: bool = True,
) -> AnchorArtifacts:
    """Fit calibrated tabular ML-Anchor and independent Text-Only model strictly on train_df."""
    num_cols, cat_cols = _select_active_features(
        train_df,
        numeric_candidates=numeric_features,
        categorical_candidates=categorical_features,
    )
    y_train = train_df["y_true"].to_numpy(dtype=int)
    y_test = test_df["y_true"].to_numpy(dtype=int)

    X_train = train_df[num_cols + cat_cols].copy()
    X_test = test_df[num_cols + cat_cols].copy()

    use_lgbm = False
    if ml_backend in ("auto", "lightgbm"):
        try:
            import lightgbm as lgb  # type: ignore

            use_lgbm = True
        except ImportError:
            if ml_backend == "lightgbm":
                raise
            use_lgbm = False

    # Tabular GBDT preprocessor (dense output for HGB/LGBM)
    gbdt_pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=10)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    if use_lgbm:
        import lightgbm as lgb  # type: ignore

        base_clf = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
        )
        backend_label = "lightgbm_platt"
    else:
        base_clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.03,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            random_state=seed,
        )
        backend_label = "hist_gbdt_platt"

    ml_pipe = Pipeline([("pre", gbdt_pre), ("clf", base_clf)])
    cv_folds = min(5, max(2, int(np.bincount(y_train).min())))
    calibrated_ml = CalibratedClassifierCV(estimator=ml_pipe, method="sigmoid", cv=cv_folds)
    calibrated_ml.fit(X_train, y_train)
    p_ml_test = calibrated_ml.predict_proba(X_test)[:, 1]

    # Secondary interpretable banking scorecard reference (Platt-calibrated Logistic Regression)
    lr_pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
    lr_pipe = Pipeline([
        ("pre", lr_pre),
        ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed)),
    ])
    calibrated_lr = CalibratedClassifierCV(estimator=lr_pipe, method="sigmoid", cv=cv_folds)
    calibrated_lr.fit(X_train, y_train)
    p_logreg_test = calibrated_lr.predict_proba(X_test)[:, 1]

    # Independent Text-Only Neutral baseline strictly on soft text (for non-circular Hard-Soft conflict)
    if fit_text_model and text_col in train_df.columns and text_col in test_df.columns:
        valid_tr = train_df[text_col].fillna("").astype(str).str.len() > 20
        if valid_tr.sum() >= 30 and train_df.loc[valid_tr, "y_true"].nunique() == 2:
            tr_txt_df = train_df.loc[valid_tr]
            y_tr_txt = tr_txt_df["y_true"].to_numpy(dtype=int)
            cv_txt = min(5, max(2, int(np.bincount(y_tr_txt).min())))
            text_pipe = Pipeline([
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=3,
                        max_features=8000,
                        sublinear_tf=True,
                        stop_words="english",
                    ),
                ),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed)),
            ])
            calibrated_text = CalibratedClassifierCV(estimator=text_pipe, method="sigmoid", cv=cv_txt)
            calibrated_text.fit(tr_txt_df[text_col].fillna(""), y_tr_txt)
            p_text_test = calibrated_text.predict_proba(test_df[text_col].fillna(""))[:, 1]
            metrics_text = evaluate_prob_predictions(y_test, p_text_test)
        else:
            p_text_test = np.full(len(test_df), float(y_train.mean()), dtype=float)
            metrics_text = {}
    else:
        p_text_test = np.full(len(test_df), float(y_train.mean()), dtype=float)
        metrics_text = {}

    return AnchorArtifacts(
        ml_backend_used=backend_label,
        active_numeric_features=num_cols,
        active_categorical_features=cat_cols,
        p_ml_test=p_ml_test,
        p_logreg_test=p_logreg_test,
        p_text_test=p_text_test,
        metrics_ml_test=evaluate_prob_predictions(y_test, p_ml_test),
        metrics_logreg_test=evaluate_prob_predictions(y_test, p_logreg_test),
        metrics_text_test=metrics_text,
    )
