"""Phase 2 baseline CV training for ConnectTel Customer Churn (LR and RF)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    clean_telco_data,
    engineer_features,
)

SEED = 42


def get_train_test_data(csv_path: Path, seed: int = SEED):
    """Load, clean, split 80:20 stratified BEFORE feature engineering/fitting."""
    raw_df = pd.read_csv(csv_path)
    clean_df, _ = clean_telco_data(raw_df)
    train_df, test_df = train_test_split(
        clean_df,
        test_size=0.20,
        stratify=clean_df["Churn"],
        random_state=seed,
    )
    train_feat = engineer_features(train_df)
    test_feat = engineer_features(test_df)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return (
        train_feat[feature_cols],
        train_feat["Churn"].values,
        test_feat[feature_cols],
        test_feat["Churn"].values,
    )


def run_baseline_cv(X_train: pd.DataFrame, y_train: np.ndarray, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Run shared Stratified 5-Fold CV for Logistic Regression and Random Forest."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scoring = {
        "roc_auc": "roc_auc",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "accuracy": "accuracy",
    }

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
    }

    rows = []
    pipelines = {}
    for name, clf in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )
        t0 = time.perf_counter()
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        elapsed = time.perf_counter() - t0

        row = {"model": name, "cv_time_sec": round(elapsed, 2)}
        for m in scoring:
            vals = res[f"test_{m}"]
            row[f"{m}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{m}_std"] = round(float(np.std(vals)), 4)
        rows.append(row)

        # Fit on full training split for reusable baseline artifact (test set untouched)
        pipe.fit(X_train, y_train)
        pipelines[name] = pipe

    return pd.DataFrame(rows), pipelines


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    reports_dir = root / "reports"
    fig_dir = reports_dir / "figures"
    models_dir = root / "models"
    fig_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train, _, _ = get_train_test_data(root / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    results_df, pipelines = run_baseline_cv(X_train, y_train)
    results_df.to_csv(reports_dir / "baseline_cv_results.csv", index=False)

    for name, pipe in pipelines.items():
        joblib.dump(pipe, models_dir / f"baseline_{name.lower()}.joblib")

    # Plot CV comparison
    metrics = ["roc_auc", "precision", "recall", "f1", "accuracy"]
    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, (_, row) in enumerate(results_df.iterrows()):
        means = [row[f"{m}_mean"] for m in metrics]
        stds = [row[f"{m}_std"] for m in metrics]
        bars = ax.bar(x + (idx - 0.5) * width, means, width, yerr=stds, capsize=4, label=row["model"])
        for b, val in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.018, f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(["ROC-AUC", "Precision", "Recall", "F1", "Accuracy"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("5-Fold CV Score (Mean ± Std)")
    ax.set_title("ConnectTel Baseline Models — Stratified 5-Fold CV (Training Set, N=5,634)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "05_baseline_cv_comparison.png", dpi=150)
    plt.close(fig)

    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
