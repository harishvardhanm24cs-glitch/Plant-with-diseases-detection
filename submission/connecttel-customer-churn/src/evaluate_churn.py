"""Phase 4 held-out test evaluation and SHAP explainability for ConnectTel Customer Churn."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import build_preprocessor
from src.train_baselines import get_train_test_data

SEED = 42


def _strip_clf_prefix(params: dict) -> dict:
    return {k.replace("classifier__", "", 1): v for k, v in params.items()}


def evaluate_all_models_on_test(root: Path) -> tuple[pd.DataFrame, dict, np.ndarray, np.ndarray, Pipeline, float]:
    """Fit all three finalized models on X_train using frozen Phase 3 hyperparameters and evaluate on X_test."""
    X_train, y_train, X_test, y_test = get_train_test_data(
        root / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv", seed=SEED
    )

    tuned_df = pd.read_csv(root / "reports" / "tuned_cv_results.csv")
    meta = json.loads((root / "reports" / "model_selection_metadata.json").read_text(encoding="utf-8"))
    selected_threshold = float(meta["selected_threshold"])
    params_by_model = {
        row["model"]: _strip_clf_prefix(json.loads(row["best_params"]))
        for _, row in tuned_df.iterrows()
    }

    lr_pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(max_iter=1500, random_state=SEED, **params_by_model["LogisticRegression"])),
    ])
    rf_pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(random_state=SEED, n_jobs=-1, **params_by_model["RandomForest"])),
    ])
    xgb_pipe = joblib.load(root / "models" / "selected_churn_model.joblib")

    lr_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    models = {
        "LogisticRegression": (lr_pipe, 0.50),
        "RandomForest": (rf_pipe, 0.50),
        "XGBoost (thr=0.50)": (xgb_pipe, 0.50),
        f"XGBoost (thr={selected_threshold:.4f})": (xgb_pipe, selected_threshold),
    }

    rows = []
    roc_data = {}
    cms = {}

    for label, (pipe, thr) in models.items():
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= thr).astype(int)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        assert cm.sum() == len(y_test)
        tn, fp, fn, tp = cm.ravel()

        rows.append(
            {
                "model": label,
                "threshold": thr,
                "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "precision": round(float(precision_score(y_test, preds)), 4),
                "recall": round(float(recall_score(y_test, preds)), 4),
                "f1": round(float(f1_score(y_test, preds)), 4),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
        base_name = label.split(" (")[0]
        if base_name not in roc_data:
            fpr, tpr, _ = roc_curve(y_test, probs)
            roc_data[base_name] = (fpr, tpr, float(roc_auc_score(y_test, probs)))
        cms[label] = cm

    return pd.DataFrame(rows), {"roc": roc_data, "cms": cms}, X_test, y_test, xgb_pipe, selected_threshold


def run_shap_analysis(
    xgb_pipe: Pipeline,
    X_test: pd.DataFrame,
    fig_dir: Path,
) -> pd.DataFrame:
    """Compute and validate TreeExplainer SHAP values for the selected XGBoost model (positive class=1)."""
    preprocessor = xgb_pipe.named_steps["preprocessor"]
    clf = xgb_pipe.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())
    X_test_t = preprocessor.transform(X_test)

    assert X_test_t.shape[1] == len(feature_names)

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test_t)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    assert shap_values.shape == X_test_t.shape

    # Verify additivity in log-odds space
    raw_margin = clf.predict(X_test_t, output_margin=True)
    expected_val = float(np.atleast_1d(explainer.expected_value)[-1])
    assert np.allclose(expected_val + shap_values.sum(axis=1), raw_margin, atol=1e-3)

    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
    exp = shap.Explanation(
        values=shap_values,
        base_values=np.full(len(X_test_t), expected_val),
        data=X_test_t,
        feature_names=clean_names,
    )

    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(exp, max_display=15, show=False)
    plt.title("SHAP Summary (Beeswarm) — Top 15 Churn Drivers (XGBoost, Positive Class)")
    plt.tight_layout()
    plt.savefig(fig_dir / "10_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9, 5.5))
    shap.plots.bar(exp, max_display=15, show=False)
    plt.title("SHAP Mean |Value| Feature Importance — Top 15 (XGBoost)")
    plt.tight_layout()
    plt.savefig(fig_dir / "11_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Local explanation for highest-predicted-risk customer in test set
    probs = xgb_pipe.predict_proba(X_test)[:, 1]
    top_idx = int(np.argmax(probs))
    plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(exp[top_idx], max_display=12, show=False)
    plt.title(f"Local SHAP Waterfall — Test Customer #{top_idx} (Model Score={probs[top_idx]:.3f})")
    plt.tight_layout()
    plt.savefig(fig_dir / "12_shap_local_customer.png", dpi=150, bbox_inches="tight")
    plt.close()

    importance_df = pd.DataFrame({
        "feature": clean_names,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        "mean_shap": shap_values.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return importance_df


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    reports_dir = root / "reports"
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    test_df, plot_data, X_test, y_test, xgb_pipe, thr = evaluate_all_models_on_test(root)
    test_df.to_csv(reports_dir / "test_evaluation_results.csv", index=False)

    # ROC Curve plot
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, (fpr, tpr, auc_val) in plot_data["roc"].items():
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"Held-Out Test ROC Curves (N={len(y_test):,})")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "08_test_roc_curves.png", dpi=150)
    plt.close(fig)

    # Confusion Matrix Heatmaps
    import seaborn as sns
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    cm_keys = [
        "LogisticRegression",
        "RandomForest",
        f"XGBoost (thr={thr:.4f})",
    ]
    for ax, key in zip(axes, cm_keys):
        cm = plot_data["cms"][key]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred No", "Pred Yes"], yticklabels=["Actual No", "Actual Yes"])
        ax.set_title(key)
    fig.suptitle(f"Held-Out Test Confusion Matrices (N={len(y_test):,})")
    fig.tight_layout()
    fig.savefig(fig_dir / "09_test_confusion_matrices.png", dpi=150)
    plt.close(fig)

    shap_df = run_shap_analysis(xgb_pipe, X_test, fig_dir)
    shap_df.to_csv(reports_dir / "shap_feature_importance.csv", index=False)

    print("Held-Out Test Evaluation:")
    print(test_df.to_string(index=False))
    print("\nTop 10 SHAP Features (Mean |SHAP|):")
    print(shap_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
