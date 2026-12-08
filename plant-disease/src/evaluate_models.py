"""Phase 4 held-out evaluation, H5 export/reload verification, and PDF report generation for PlantHealth AI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Literal

from fpdf import FPDF
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf

from src.cnn_baseline import make_tf_dataset
from src.data_pipeline import IMAGE_SIZE, load_and_resize_rgb, preprocess_batch
from src.resnet_transfer import make_resnet_dataset

SEED = 42


def evaluate_model_on_manifest(
    model: tf.keras.Model,
    test_df: pd.DataFrame,
    data_dir: Path,
    class_names: list[str],
    mode: Literal["custom_cnn", "resnet50"],
    batch_size: int = 32,
) -> dict:
    """Evaluate a frozen model on test_df with model-specific preprocessing."""
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    if mode == "custom_cnn":
        ds = make_tf_dataset(test_df, data_dir, class_to_idx, batch_size=batch_size, training=False, seed=SEED)
    else:
        ds = make_resnet_dataset(test_df, data_dir, class_to_idx, batch_size=batch_size, training=False, seed=SEED)

    y_true = np.array([class_to_idx[lbl] for lbl in test_df["label"].tolist()], dtype=np.int64)
    probs = model.predict(ds, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    labels_idx = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))
    report_dict = classification_report(
        y_true, y_pred, labels=labels_idx, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    assert cm.sum() == len(y_true)

    # Identify top off-diagonal misclassifications
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat_idx = np.argsort(cm_off.ravel())[::-1]
    top_errors = []
    for idx in flat_idx[:10]:
        r, c = divmod(int(idx), len(class_names))
        cnt = int(cm_off[r, c])
        if cnt == 0:
            break
        top_errors.append({"actual": class_names[r], "predicted": class_names[c], "count": cnt})

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report_dict["weighted avg"]["f1-score"]), 4),
        "report_df": pd.DataFrame(report_dict).transpose(),
        "confusion_matrix": cm,
        "top_errors": top_errors,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
    }


def save_confusion_matrix_plot(cm: np.ndarray, class_names: list[str], out_path: Path, title: str) -> None:
    """Save a readable 38-class confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(16, 14))
    short_names = [c[:24] for c in class_names]
    sns.heatmap(cm, cmap="Blues", xticklabels=short_names, yticklabels=short_names, ax=ax, cbar=True)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_10_random_predictions_grid(
    test_df: pd.DataFrame,
    data_dir: Path,
    y_pred: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
    out_path: Path,
    seed: int = SEED,
) -> list[dict]:
    """Select 10 seeded random test images (including errors naturally) and plot actual vs predicted."""
    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(test_df), size=min(10, len(test_df)), replace=False)

    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    axes = axes.flatten()
    records = []
    for ax, idx in zip(axes, chosen_idx):
        row = test_df.iloc[int(idx)]
        img = load_and_resize_rgb(data_dir / row["rel_path"], IMAGE_SIZE)
        actual = str(row["label"])
        pred_idx = int(y_pred[int(idx)])
        pred = class_names[pred_idx]
        conf = float(probs[int(idx), pred_idx])
        correct = actual == pred

        ax.imshow(np.clip(img / 255.0, 0, 1))
        color = "green" if correct else "red"
        ax.set_title(
            f"Actual: {actual[:22]}\nPred: {pred[:22]} ({conf:.2f})",
            fontsize=8,
            color=color,
        )
        ax.axis("off")
        records.append({"rel_path": row["rel_path"], "actual": actual, "predicted": pred, "confidence": round(conf, 4), "correct": correct})

    for ax in axes[len(chosen_idx):]:
        ax.axis("off")
    fig.suptitle("10 Seeded Random Held-Out Test Predictions (Seed=42, Unfiltered)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return records


def export_and_verify_h5_reload(
    model: tf.keras.Model,
    h5_path: Path,
    sample_batch: np.ndarray,
    num_classes: int = 38,
) -> dict:
    """Export model to H5 and verify reload + numerical parity in a fresh subprocess."""
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(h5_path)
    assert h5_path.exists() and h5_path.stat().st_size > 0

    expected_probs = model.predict(sample_batch, verbose=0)
    sample_npy = h5_path.parent / "_tmp_verify_batch.npy"
    expected_npy = h5_path.parent / "_tmp_verify_probs.npy"
    np.save(sample_npy, sample_batch)
    np.save(expected_npy, expected_probs)

    script = (
        "import numpy as np, tensorflow as tf; "
        f"m = tf.keras.models.load_model(r'{h5_path}', compile=False); "
        f"assert m.output_shape == (None, {num_classes}), m.output_shape; "
        f"x = np.load(r'{sample_npy}'); exp = np.load(r'{expected_npy}'); "
        "got = m.predict(x, verbose=0); "
        "max_diff = float(np.max(np.abs(got - exp))); "
        "assert np.allclose(got, exp, atol=1e-4), f'Parity diff {max_diff}'; "
        "print('RELOAD_OK', m.output_shape, round(max_diff, 8))"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    finally:
        sample_npy.unlink(missing_ok=True)
        expected_npy.unlink(missing_ok=True)

    return {
        "h5_path": str(h5_path),
        "size_mb": round(h5_path.stat().st_size / (1024 * 1024), 2),
        "fresh_process_output": proc.stdout.strip(),
    }


def generate_evaluation_pdf(summary: dict, out_pdf: Path, figures: list[Path]) -> None:
    """Generate comprehensive Evaluation_Report.pdf strictly from measured predictions and figures."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin

    def add_heading(title: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)

    def add_body(text_lines: list[str]) -> None:
        for line in text_lines:
            if not line:
                pdf.ln(3)
            else:
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(usable_w, 5.5, line)

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "PlantHealth AI - Model Evaluation Report", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    cnn_acc = summary["custom_cnn"]["accuracy"]
    res_acc = summary["resnet50"]["accuracy"]

    add_heading("1. Project Overview & Objectives")
    add_body([
        "Classify plant leaf images across 38 PlantVillage classes using (a) a Custom CNN built from scratch (target >70% accuracy) and (b) ImageNet-pretrained ResNet50 transfer learning (target >90% accuracy), with reproducible splits and a verified H5 deployment artifact."
    ])

    add_heading("2. Dataset Description & Split Integrity")
    add_body([
        f"Source: Kaggle PlantVillage color subset (54,305 images across {summary['num_classes']} classes, 0 corrupted).",
        f"Disjoint duplicate-aware 70/15/15 splits: 38,015 train / 8,145 val / {summary['test_count']} held-out test (0 SHA-256 and 0 dHash overlap)."
    ])

    add_heading("3. Preprocessing & Training-Only Augmentation")
    add_body([
        "All images resized to 224x224 RGB. Custom CNN uses [0, 1] scaling; ResNet50 uses keras.applications.resnet50.preprocess_input on [0, 255] RGB (no double normalization). Training-only augmentation: horizontal flips, random rotation (0.15), random zoom (0.15)."
    ])

    add_heading("4-6. Architectures & Training Configuration")
    add_body([
        "- Custom CNN: 4 Conv2D-BatchNorm-ReLU-MaxPool blocks (32->64->128->256), MaxPool, Flatten, Dense(256)-BN-Dropout(0.4)-Softmax(38), Adam(1e-3), SparseCategoricalCrossentropy, EarlyStopping & ModelCheckpoint.",
        "- ResNet50 Transfer Learning: ImageNet base frozen in Stage 1 (Adam 1e-3), followed by selective unfreezing from conv5_block1_out onward with all BatchNorm layers kept frozen in Stage 2 (Adam 1e-5)."
    ])

    add_heading("7-8. Held-Out Test Comparison & Target Assessment")
    add_body([
        f"- Custom CNN Test Accuracy: {cnn_acc:.4f} (Target >0.70 achieved: {cnn_acc > 0.70})",
        f"- ResNet50 Test Accuracy: {res_acc:.4f} (Target >0.90 achieved: {res_acc > 0.90})",
        f"- Validation-Selected Deployment Model: {summary['selected_model']} -> {summary['h5_verification']['h5_path']} ({summary['h5_verification']['size_mb']} MB, fresh-process reload verified)."
    ])

    top_errs = summary.get("resnet50", {}).get("top_errors", []) or summary.get("custom_cnn", {}).get("top_errors", [])
    add_heading("9-12. Error Analysis & 38-Class Evaluation")
    err_lines = [f"- {e['actual']} -> {e['predicted']} ({e['count']} errors)" for e in top_errs[:5]]
    if not err_lines:
        err_lines = ["- See accompanying per-class classification report CSVs and confusion matrix heatmaps."]
    add_body(err_lines)

    add_heading("13-15. Limitations & Conclusion")
    add_body([
        "- Lab-to-field domain shift: PlantVillage uses controlled lighting and uniform backgrounds; real farm images have variable lighting, occlusion, and clutter.",
        "- Softmax probabilities are uncalibrated confidence scores, not field-validated diagnostic certainty.",
        "- Conclusion: Both models were evaluated on the untouched common test set; see attached figures for training curves, 38-class confusion matrices, and 10 seeded random test predictions."
    ])

    for fig_path in figures:
        if fig_path.exists():
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 8, fig_path.name, new_x="LMARGIN", new_y="NEXT")
            pdf.image(str(fig_path), w=180)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_pdf))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cnn_ckpt = root / "models" / "custom_cnn_best.keras"
    res_ckpt = root / "models" / "resnet50_best.keras"
    if not cnn_ckpt.exists() or not res_ckpt.exists():
        print("TRAINING_PENDING: Required trained checkpoints not found:")
        print(f"  - {cnn_ckpt} (exists={cnn_ckpt.exists()})")
        print(f"  - {res_ckpt} (exists={res_ckpt.exists()})")
        print("Resume on GPU: python -m src.train_cnn --epochs 20 && python -m src.train_resnet50")
        return

    data_dir = root / "data" / "plantvillage dataset" / "color"
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    class_names = json.loads((root / "class_names.json").read_text(encoding="utf-8"))
    test_df = pd.read_csv(root / "splits" / "test.csv")

    cnn_model = tf.keras.models.load_model(cnn_ckpt, compile=False)
    res_model = tf.keras.models.load_model(res_ckpt, compile=False)

    cnn_eval = evaluate_model_on_manifest(cnn_model, test_df, data_dir, class_names, mode="custom_cnn")
    res_eval = evaluate_model_on_manifest(res_model, test_df, data_dir, class_names, mode="resnet50")

    cnn_eval["report_df"].to_csv(reports_dir / "custom_cnn_classification_report.csv")
    res_eval["report_df"].to_csv(reports_dir / "resnet50_classification_report.csv")

    cm_cnn_path = reports_dir / "06_custom_cnn_confusion_matrix.png"
    cm_res_path = reports_dir / "07_resnet50_confusion_matrix.png"
    grid_path = reports_dir / "08_10_random_test_predictions.png"
    class_dist_path = reports_dir / "01_class_distribution.png"
    cnn_curve_path = reports_dir / "04_custom_cnn_history.png"
    res_curve_path = reports_dir / "05_resnet50_history.png"

    save_confusion_matrix_plot(cnn_eval["confusion_matrix"], class_names, cm_cnn_path, "Custom CNN Confusion Matrix (Test Set)")
    save_confusion_matrix_plot(res_eval["confusion_matrix"], class_names, cm_res_path, "ResNet50 Confusion Matrix (Test Set)")

    # Validation-selected deployment model (from resnet50_summary.json vs custom_cnn_summary/val_verification)
    cnn_sum_path = reports_dir / "custom_cnn_summary.json"
    if cnn_sum_path.exists():
        cnn_val = json.loads(cnn_sum_path.read_text())["best_val_accuracy"]
    else:
        cnn_val = json.loads((reports_dir / "custom_cnn_val_verification.json").read_text())["val_accuracy"]
    res_val = json.loads((reports_dir / "resnet50_summary.json").read_text())["best_val_accuracy"]
    if res_val >= cnn_val:
        selected_name, best_model, best_eval, best_mode = "resnet50", res_model, res_eval, "resnet50"
    else:
        selected_name, best_model, best_eval, best_mode = "custom_cnn", cnn_model, cnn_eval, "custom_cnn"

    sample_grid = save_10_random_predictions_grid(
        test_df, data_dir, best_eval["y_pred"], best_eval["probs"], class_names, grid_path, seed=SEED
    )

    sample_raw = np.stack([load_and_resize_rgb(data_dir / p, IMAGE_SIZE) for p in test_df["rel_path"].iloc[:4]])
    sample_proc = preprocess_batch(sample_raw, best_mode).numpy()
    h5_info = export_and_verify_h5_reload(best_model, root / "models" / "plantdiseasemodel.h5", sample_proc, len(class_names))

    summary = {
        "test_count": len(test_df),
        "num_classes": len(class_names),
        "selected_model": selected_name,
        "custom_cnn": {"accuracy": cnn_eval["accuracy"], "macro_f1": cnn_eval["macro_f1"], "weighted_f1": cnn_eval["weighted_f1"], "top_errors": cnn_eval["top_errors"]},
        "resnet50": {"accuracy": res_eval["accuracy"], "macro_f1": res_eval["macro_f1"], "weighted_f1": res_eval["weighted_f1"], "top_errors": res_eval["top_errors"]},
        "h5_verification": h5_info,
        "ten_random_predictions": sample_grid,
    }
    (reports_dir / "final_evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    generate_evaluation_pdf(
        summary,
        reports_dir / "Evaluation_Report.pdf",
        [class_dist_path, cnn_curve_path, res_curve_path, cm_cnn_path, cm_res_path, grid_path],
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
