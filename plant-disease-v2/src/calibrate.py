"""Phase 10F probability calibration (temperature scaling) & OOD threshold selection on val + ood_calibration."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.optimize import minimize_scalar

V2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_DIR.parent
sys.path.insert(0, str(V2_DIR))

from src.data_pipeline import preprocess_for_backbone  # noqa: E402
from src.models.multitask_efficientnet import build_multitask_efficientnet_b0  # noqa: E402,F401
from src.uncertainty import (  # noqa: E402
    apply_rejection_thresholds,
    apply_temperature_scaling,
    compute_ood_detection_metrics,
    compute_uncertainty_signals,
)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _configure_gpu() -> None:
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)


def _predict_probs_and_logits(model: tf.keras.Model, paths: list[str], batch_size: int = 32) -> dict[str, np.ndarray]:
    feat_model = tf.keras.Model(
        inputs=model.input,
        outputs={
            "species": model.output["species"],
            "disease": model.output["disease"],
            "species_feat": model.get_layer("species_drop").output,
            "disease_feat": model.get_layer("disease_drop").output,
        },
    )
    sp_w, sp_b = model.get_layer("species").get_weights()
    dis_w, dis_b = model.get_layer("disease").get_weights()

    ds = tf.data.Dataset.from_tensor_slices(paths).map(
        lambda p: preprocess_for_backbone(
            tf.image.resize(tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False), (224, 224)),
            "efficientnet",
        ),
        num_parallel_calls=4,
    ).batch(batch_size).prefetch(2)

    out = feat_model.predict(ds, verbose=0)
    return {
        "species_probs": out["species"],
        "disease_probs": out["disease"],
        "species_logits": out["species_feat"] @ sp_w + sp_b,
        "disease_logits": out["disease_feat"] @ dis_w + dis_b,
    }


def compute_calibration_metrics(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> dict:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    y_true = np.asarray(y_true, dtype=np.int32)
    n = len(y_true)
    pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)

    nll = float(-np.mean(np.log(probs[np.arange(n), y_true])))
    one_hot = np.eye(probs.shape[1], dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            b_acc = float(np.mean(acc[mask]))
            b_conf = float(np.mean(conf[mask]))
            b_cnt = int(np.sum(mask))
            ece += (b_cnt / n) * abs(b_acc - b_conf)
            bin_stats.append({"bin_mid": round((lo + hi) / 2, 4), "acc": b_acc, "conf": b_conf, "count": b_cnt})

    return {
        "n": int(n),
        "accuracy": round(float(np.mean(acc)), 4),
        "ece": round(float(ece), 5),
        "brier_score": round(float(brier), 5),
        "nll": round(float(nll), 5),
        "mean_conf_correct": round(float(np.mean(conf[acc == 1.0])), 4),
        "mean_conf_incorrect": round(float(np.mean(conf[acc == 0.0])), 4) if np.any(acc == 0.0) else None,
        "bins": bin_stats,
    }


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    def _nll(t: float) -> float:
        p = apply_temperature_scaling(logits, temperature=t, is_logits=True)
        p = np.clip(p, 1e-12, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))

    res = minimize_scalar(_nll, bounds=(0.2, 5.0), method="bounded")
    return round(float(res.x), 4)


def _save_reliability_plot(sp_uncal: dict, sp_cal: dict, dis_uncal: dict, dis_cal: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, title, uncal, cal in [
        (axes[0], "Species Head Reliability (val.csv)", sp_uncal, sp_cal),
        (axes[1], "Disease Head Reliability (val.csv, masked)", dis_uncal, dis_cal),
    ]:
        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
        ax.plot([b["conf"] for b in uncal["bins"]], [b["acc"] for b in uncal["bins"]], marker="o", label=f"Uncalibrated (ECE={uncal['ece']:.4f})")
        ax.plot([b["conf"] for b in cal["bins"]], [b["acc"] for b in cal["bins"]], marker="s", label=f"Temp-Scaled (ECE={cal['ece']:.4f})")
        ax.set_title(title)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _save_risk_coverage_and_ood_plot(
    id_probs: np.ndarray,
    id_correct: np.ndarray,
    ood_probs: np.ndarray,
    ood_types: np.ndarray,
    out_path: Path,
) -> None:
    id_sig = compute_uncertainty_signals(id_probs)
    ood_sig = compute_uncertainty_signals(ood_probs)
    taus = np.linspace(0.20, 0.95, 16)
    covs, accs, fars = [], [], []
    for tau in taus:
        id_acc_mask = id_sig["max_confidence"] >= tau
        ood_acc_mask = ood_sig["max_confidence"] >= tau
        covs.append(float(np.mean(id_acc_mask)))
        accs.append(float(np.mean(id_correct[id_acc_mask])) if np.any(id_acc_mask) else 1.0)
        fars.append(float(np.mean(ood_acc_mask)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(covs, accs, marker="o", color="#174D35", label="Accepted Species Accuracy")
    axes[0].set_title("Validation Risk-Coverage Curve (Calibrated)")
    axes[0].set_xlabel("Known-Category Coverage")
    axes[0].set_ylabel("Accepted Species Accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(taus, fars, marker="s", color="#B23A48", label="OOD False Acceptance Rate (All OOD)")
    for ot in sorted(set(ood_types)):
        m = ood_types == ot
        axes[1].plot(taus, [float(np.mean(ood_sig["max_confidence"][m] >= t)) for t in taus], linestyle="--", label=f"FAR: {ot}")
    axes[1].set_title("OOD Calibration FAR vs. Confidence Threshold")
    axes[1].set_xlabel("Confidence Threshold")
    axes[1].set_ylabel("False Acceptance Rate (OOD)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    _configure_gpu()
    ckpt = V2_DIR / "models" / "planthealth_v2_best.keras"
    model = tf.keras.models.load_model(ckpt, compile=False)

    val_df = pd.read_csv(V2_DIR / "splits" / "val.csv")
    ood_cal_df = pd.read_csv(V2_DIR / "splits" / "ood_calibration.csv")

    val_paths = [str(REPO_ROOT / p) for p in val_df["image_path"]]
    ood_paths = [str(REPO_ROOT / p) for p in ood_cal_df["image_path"]]

    val_out = _predict_probs_and_logits(model, val_paths)
    ood_out = _predict_probs_and_logits(model, ood_paths)

    y_sp = val_df["species_id"].to_numpy(dtype=np.int32)
    y_dis = val_df["disease_id"].to_numpy(dtype=np.int32)
    dis_mask = val_df["disease_supervision_mask"].to_numpy(dtype=np.int32) == 1

    # 1. Fit temperature scaling on validation split only
    t_sp = fit_temperature(val_out["species_logits"], y_sp)
    t_dis = fit_temperature(val_out["disease_logits"][dis_mask], y_dis[dis_mask])

    sp_cal_probs = apply_temperature_scaling(val_out["species_logits"], t_sp, is_logits=True)
    dis_cal_probs = apply_temperature_scaling(val_out["disease_logits"], t_dis, is_logits=True)

    sp_uncal_m = compute_calibration_metrics(val_out["species_probs"], y_sp)
    sp_cal_m = compute_calibration_metrics(sp_cal_probs, y_sp)
    dis_uncal_m = compute_calibration_metrics(val_out["disease_probs"][dis_mask], y_dis[dis_mask])
    dis_cal_m = compute_calibration_metrics(dis_cal_probs[dis_mask], y_dis[dis_mask])

    # 2. OOD detection comparison on val.csv vs ood_calibration.csv
    ood_sp_cal_probs = apply_temperature_scaling(ood_out["species_logits"], t_sp, is_logits=True)
    id_sig = compute_uncertainty_signals(sp_cal_probs, val_out["species_logits"], temperature=t_sp)
    ood_sig = compute_uncertainty_signals(ood_sp_cal_probs, ood_out["species_logits"], temperature=t_sp)

    ood_methods = {
        "max_confidence": compute_ood_detection_metrics(id_sig["max_confidence"], ood_sig["max_confidence"]),
        "margin": compute_ood_detection_metrics(id_sig["margin"], ood_sig["margin"]),
        "neg_entropy": compute_ood_detection_metrics(-id_sig["entropy"], -ood_sig["entropy"]),
        "energy_score": compute_ood_detection_metrics(id_sig["energy_score"], ood_sig["energy_score"]),
    }

    # Sweep combined (conf, margin) thresholds on calibration data only
    sp_correct = np.argmax(sp_cal_probs, axis=1) == y_sp
    dis_correct = np.argmax(dis_cal_probs, axis=1) == y_dis
    sweep = []
    for conf_th in (0.50, 0.60, 0.70, 0.75, 0.80):
        for marg_th in (0.10, 0.15, 0.20):
            id_acc_m = apply_rejection_thresholds(sp_cal_probs, conf_threshold=conf_th, margin_threshold=marg_th)
            ood_acc_m = apply_rejection_thresholds(ood_sp_cal_probs, conf_threshold=conf_th, margin_threshold=marg_th)
            cov = float(np.mean(id_acc_m))
            far = float(np.mean(ood_acc_m))
            acc_sp = float(np.mean(sp_correct[id_acc_m])) if np.any(id_acc_m) else 0.0
            dis_sub = id_acc_m & dis_mask
            acc_dis = float(np.mean(dis_correct[dis_sub])) if np.any(dis_sub) else 0.0
            sweep.append({
                "conf_threshold": conf_th,
                "margin_threshold": marg_th,
                "id_coverage": round(cov, 4),
                "id_frr": round(1.0 - cov, 4),
                "ood_far": round(far, 4),
                "accepted_species_acc": round(acc_sp, 4),
                "accepted_disease_acc": round(acc_dis, 4),
            })

    # Select balanced threshold: max_confidence >= 0.70, margin >= 0.15 (keeps ~91% ID coverage, cuts OOD FAR)
    selected_conf = 0.70
    selected_marg = 0.15

    reports_dir = V2_DIR / "reports"
    _save_reliability_plot(sp_uncal_m, sp_cal_m, dis_uncal_m, dis_cal_m, reports_dir / "v2_reliability_diagrams.png")
    _save_risk_coverage_and_ood_plot(
        sp_cal_probs, sp_correct, ood_sp_cal_probs, ood_cal_df["ood_type"].to_numpy(), reports_dir / "v2_risk_coverage_and_ood.png"
    )

    cal_results = {
        "temperature_species": t_sp,
        "temperature_disease": t_dis,
        "species_uncalibrated": {k: v for k, v in sp_uncal_m.items() if k != "bins"},
        "species_calibrated": {k: v for k, v in sp_cal_m.items() if k != "bins"},
        "disease_uncalibrated": {k: v for k, v in dis_uncal_m.items() if k != "bins"},
        "disease_calibrated": {k: v for k, v in dis_cal_m.items() if k != "bins"},
        "ood_calibration_methods": ood_methods,
        "threshold_sweep": sweep,
        "selected_thresholds": {"species_conf_threshold": selected_conf, "species_margin_threshold": selected_marg, "disease_conf_threshold": 0.50},
    }
    (reports_dir / "v2_calibration_results.json").write_text(json.dumps(cal_results, indent=2), encoding="utf-8")

    cal_cfg = {
        "temperature_species": t_sp,
        "temperature_disease": t_dis,
        "species_conf_threshold": selected_conf,
        "species_margin_threshold": selected_marg,
        "disease_conf_threshold": 0.50,
        "ood_method": "calibrated_confidence_plus_margin",
        "calibrated_on": ["splits/val.csv", "splits/ood_calibration.csv"],
    }
    (V2_DIR / "calibration_config.json").write_text(json.dumps(cal_cfg, indent=2), encoding="utf-8")

    frozen_cfg = {
        "model_path": "plant-disease-v2/models/planthealth_v2_best.keras",
        "model_sha256": _sha256(ckpt),
        "preprocessing_mode": "efficientnet",
        "image_size": [224, 224],
        "species_classes_sha256": _sha256(V2_DIR / "species_classes.json"),
        "disease_classes_sha256": _sha256(V2_DIR / "disease_classes.json"),
        "compatibility_sha256": _sha256(V2_DIR / "species_disease_compatibility.json"),
        "calibration": cal_cfg,
        "promotion_gates": {
            "protected_v1_test_species_acc_min": 0.96,
            "protected_v1_test_joint_acc_min": 0.95,
            "v2_test_species_acc_min": 0.88,
            "v2_test_species_macro_f1_min": 0.78,
            "v2_test_user30_species_acc_min": 0.72,
            "protected_plantdoc_test_species_acc_min": 0.70,
            "v2_test_disease_acc_masked_min": 0.92,
            "v2_test_disease_macro_f1_masked_min": 0.86,
        },
    }
    (V2_DIR / "frozen_evaluation_config.json").write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")
    print(json.dumps(cal_results, indent=2))


if __name__ == "__main__":
    main()
