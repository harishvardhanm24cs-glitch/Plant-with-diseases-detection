"""Phase 3 hyperparameter tuning (GridSearchCV), model selection, and OOF threshold tuning."""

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
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import build_preprocessor
from src.train_baselines import get_train_test_data

SEED = 42


def run_tuning_and_selection(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict, str, float, Pipeline, np.ndarray]:
    """Tune LR, RF, and XGBoost via GridSearchCV (ROC-AUC) and select threshold on OOF predictions."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    pos_weight = round(neg_count / pos_count, 4)

    configs = {
        "LogisticRegression": (
            LogisticRegression(max_iter=1500, random_state=seed),
            {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__class_weight": ["balanced", None],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=seed, n_jobs=-1),
            {
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [6, 10, None],
                "classifier__min_samples_leaf": [1, 5],
                "classifier__class_weight": ["balanced"],
            },
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=-1),
            {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.03, 0.1],
                "classifier__subsample": [0.8],
                "classifier__colsample_bytree": [0.8],
                "classifier__scale_pos_weight": [1.0, pos_weight],
            },
        ),
    }

    rows = []
    best_estimators: dict[str, Pipeline] = {}
    best_params_map: dict[str, dict] = {}

    for name, (clf, grid) in configs.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        t0 = time.perf_counter()
        gs.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        best_idx = gs.best_index_
        cv_mean = float(gs.cv_results_["mean_test_score"][best_idx])
        cv_std = float(gs.cv_results_["std_test_score"][best_idx])

        rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": round(cv_mean, 4),
                "cv_roc_auc_std": round(cv_std, 4),
                "n_candidates": len(gs.cv_results_["params"]),
                "grid_time_sec": round(elapsed, 2),
                "best_params": json.dumps(gs.best_params_),
            }
        )
        best_estimators[name] = gs.best_estimator_
        best_params_map[name] = gs.best_params_

    results_df = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
    winner_name = str(results_df.loc[0, "model"])
    winner_pipe = best_estimators[winner_name]

    # Out-of-fold probability predictions on training set for threshold selection (test set untouched)
    oof_probs = cross_val_predict(
        winner_pipe,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(y_train, oof_probs)
    f1_scores = 2 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    best_thr_idx = int(np.argmax(f1_scores))
    selected_threshold = float(round(thresholds[best_thr_idx], 4))

    return results_df, best_params_map, winner_name, selected_threshold, winner_pipe, oof_probs


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    reports_dir = root / "reports"
    fig_dir = reports_dir / "figures"
    models_dir = root / "models"
    fig_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train, _, _ = get_train_test_data(root / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    tuned_df, best_params_map, winner_name, threshold, winner_pipe, oof_probs = run_tuning_and_selection(
        X_train, y_train
    )
    tuned_df.to_csv(reports_dir / "tuned_cv_results.csv", index=False)

    # Save selected model & metadata
    model_path = models_dir / "selected_churn_model.joblib"
    joblib.dump(winner_pipe, model_path)

    oof_preds_default = (oof_probs >= 0.5).astype(int)
    oof_preds_opt = (oof_probs >= threshold).astype(int)

    metadata = {
        "seed": SEED,
        "selection_metric": "5-fold CV ROC-AUC",
        "selected_model": winner_name,
        "selected_threshold": threshold,
        "best_params": best_params_map[winner_name],
        "oof_roc_auc": round(float(roc_auc_score(y_train, oof_probs)), 4),
        "oof_metrics_at_0_50": {
            "precision": round(float(precision_score(y_train, oof_preds_default)), 4),
            "recall": round(float(recall_score(y_train, oof_preds_default)), 4),
            "f1": round(float(f1_score(y_train, oof_preds_default)), 4),
            "accuracy": round(float(accuracy_score(y_train, oof_preds_default)), 4),
        },
        "oof_metrics_at_selected_threshold": {
            "precision": round(float(precision_score(y_train, oof_preds_opt)), 4),
            "recall": round(float(recall_score(y_train, oof_preds_opt)), 4),
            "f1": round(float(f1_score(y_train, oof_preds_opt)), 4),
            "accuracy": round(float(accuracy_score(y_train, oof_preds_opt)), 4),
        },
        "model_artifact": str(model_path.relative_to(root)).replace("\\", "/"),
    }
    (reports_dir / "model_selection_metadata.json").write_text(json.dumps(metadata, indent=2))

    # Plot 1: Baseline vs Tuned CV ROC-AUC
    base_df = pd.read_csv(reports_dir / "baseline_cv_results.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    models_order = ["LogisticRegression", "RandomForest", "XGBoost"]
    base_map = dict(zip(base_df["model"], base_df["roc_auc_mean"]))
    tuned_map = dict(zip(tuned_df["model"], tuned_df["cv_roc_auc_mean"]))
    x = np.arange(len(models_order))
    w = 0.35
    b_vals = [base_map.get(m, 0.0) for m in models_order]
    t_vals = [tuned_map[m] for m in models_order]

    bars1 = ax.bar(x - w / 2, b_vals, w, label="Baseline (Phase 2)", color="#90cdf4")
    bars2 = ax.bar(x + w / 2, t_vals, w, label="Tuned GridSearchCV (Phase 3)", color="#2b6cb0")
    for b, v in list(zip(bars1, b_vals)) + list(zip(bars2, t_vals)):
        if v > 0:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(models_order)
    ax.set_ylim(0.75, 0.90)
    ax.set_ylabel("5-Fold CV ROC-AUC")
    ax.set_title("ConnectTel — Baseline vs. Tuned 5-Fold CV ROC-AUC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "06_baseline_vs_tuned_cv.png", dpi=150)
    plt.close(fig)

    # Plot 2: OOF Precision-Recall & Threshold Trade-off
    precisions, recalls, thresholds = precision_recall_curve(y_train, oof_probs)
    f1s = 2 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(recalls, precisions, color="#2b6cb0", lw=2)
    axes[0].set_title(f"OOF Precision-Recall Curve ({winner_name})")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")

    axes[1].plot(thresholds, precisions[:-1], label="Precision")
    axes[1].plot(thresholds, recalls[:-1], label="Recall")
    axes[1].plot(thresholds, f1s, label="F1-Score", lw=2)
    axes[1].axvline(threshold, color="#e53e3e", linestyle="--", label=f"Selected Threshold ({threshold:.4f})")
    axes[1].set_title("OOF Threshold Trade-off (Training Set Only)")
    axes[1].set_xlabel("Classification Threshold")
    axes[1].set_ylabel("Score")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "07_oof_pr_threshold.png", dpi=150)
    plt.close(fig)

    print("Tuned CV Results:")
    print(tuned_df[["model", "cv_roc_auc_mean", "cv_roc_auc_std", "n_candidates", "grid_time_sec"]].to_string(index=False))
    print("\nSelection Metadata:")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
