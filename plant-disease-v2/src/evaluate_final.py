"""Phase 10F frozen held-out evaluation, V1 vs V2 fair comparison, OOD test, and promotion gate audit."""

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
from sklearn.metrics import classification_report, confusion_matrix

V2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_DIR.parent
sys.path.insert(0, str(V2_DIR))

from src.compatibility import CompatibilityResolver  # noqa: E402
from src.data_pipeline import preprocess_for_backbone  # noqa: E402
from src.metrics import compute_masked_classification_metrics  # noqa: E402
from src.models.multitask_efficientnet import build_multitask_efficientnet_b0  # noqa: E402,F401
from src.taxonomy import PLANTVILLAGE_CLASS_MAP  # noqa: E402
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


def _bootstrap_ci(correct: np.ndarray, n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(correct)
    accs = [float(np.mean(correct[rng.integers(0, n, size=n)])) for _ in range(n_boot)]
    return [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)]


def _predict_v2(model: tf.keras.Model, paths: list[str], t_sp: float, t_dis: float, batch_size: int = 32) -> dict[str, np.ndarray]:
    feat_model = tf.keras.Model(
        inputs=model.input,
        outputs={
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
    sp_logits = out["species_feat"] @ sp_w + sp_b
    dis_logits = out["disease_feat"] @ dis_w + dis_b
    return {
        "species_logits": sp_logits,
        "disease_logits": dis_logits,
        "species_probs": apply_temperature_scaling(sp_logits, t_sp, is_logits=True),
        "disease_probs": apply_temperature_scaling(dis_logits, t_dis, is_logits=True),
    }


def _predict_v1(v1_model: tf.keras.Model, paths: list[str], batch_size: int = 32) -> np.ndarray:
    ds = tf.data.Dataset.from_tensor_slices(paths).map(
        lambda p: tf.keras.applications.resnet50.preprocess_input(
            tf.cast(tf.image.resize(tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False), (224, 224)), tf.float32)
        ),
        num_parallel_calls=4,
    ).batch(batch_size).prefetch(2)
    return v1_model.predict(ds, verbose=0)


def _evaluate_v2_df(
    df: pd.DataFrame,
    v2_out: dict[str, np.ndarray],
    resolver: CompatibilityResolver,
    conf_th: float,
    marg_th: float,
) -> dict:
    sp_probs = v2_out["species_probs"]
    dis_probs = v2_out["disease_probs"]
    sp_pred = np.argmax(sp_probs, axis=1)
    dis_pred = np.argmax(dis_probs, axis=1)

    y_sp = df["species_id"].to_numpy(dtype=np.int32)
    y_dis = df["disease_id"].to_numpy(dtype=np.int32)
    dis_mask = df["disease_supervision_mask"].to_numpy(dtype=np.int32) == 1

    sp_m = compute_masked_classification_metrics(y_sp, sp_pred)
    top3_idx = np.argsort(sp_probs, axis=1)[:, -3:]
    top3_acc = float(np.mean([y_sp[i] in top3_idx[i] for i in range(len(y_sp))]))

    dis_m = compute_masked_classification_metrics(y_dis, dis_pred, dis_mask) if np.any(dis_mask) else None

    # Joint breakdown on disease-labelled rows
    joint_breakdown = None
    if np.any(dis_mask):
        sp_ok = y_sp[dis_mask] == sp_pred[dis_mask]
        dis_ok = y_dis[dis_mask] == dis_pred[dis_mask]
        joint_breakdown = {
            "denominator": int(np.sum(dis_mask)),
            "both_correct": round(float(np.mean(sp_ok & dis_ok)), 4),
            "species_only_correct": round(float(np.mean(sp_ok & ~dis_ok)), 4),
            "disease_only_correct": round(float(np.mean(~sp_ok & dis_ok)), 4),
            "both_incorrect": round(float(np.mean(~sp_ok & ~dis_ok)), 4),
        }

    # Abstention & compatibility-filtered evaluation
    accepted = apply_rejection_thresholds(sp_probs, conf_threshold=conf_th, margin_threshold=marg_th)
    compat_dis_pred = np.full_like(dis_pred, -1)
    for i in range(len(sp_pred)):
        res = resolver.resolve_prediction(
            sp_probs[i],
            dis_probs[i],
            species_conf_threshold=0.0,
            disease_conf_threshold=0.0,
            margin_threshold=0.0,
        )
        d_name = res.get("disease")
        if d_name is not None and d_name in resolver.disease_to_idx:
            compat_dis_pred[i] = resolver.disease_to_idx[d_name]
    compat_valid = dis_mask & (compat_dis_pred >= 0)
    compat_dis_acc = float(np.mean(y_dis[compat_valid] == compat_dis_pred[compat_valid])) if np.any(compat_valid) else 0.0

    by_source = {}
    for src in sorted(df["source_dataset"].unique()):
        sm = (df["source_dataset"] == src).to_numpy()
        by_source[src] = compute_masked_classification_metrics(y_sp, sp_pred, sm)

    return {
        "total": int(len(df)),
        "species_metrics": sp_m,
        "species_top3_acc": round(top3_acc, 4),
        "species_acc_ci95": _bootstrap_ci((y_sp == sp_pred).astype(np.float64)),
        "disease_metrics_masked": dis_m,
        "compat_disease_acc_masked": round(compat_dis_acc, 4),
        "joint_breakdown_masked": joint_breakdown,
        "abstention_rate": round(float(1.0 - np.mean(accepted)), 4),
        "accepted_coverage": round(float(np.mean(accepted)), 4),
        "accepted_species_acc": round(float(np.mean((y_sp == sp_pred)[accepted])), 4) if np.any(accepted) else 0.0,
        "end_to_end_species_correct_rate": round(float(np.mean((y_sp == sp_pred) & accepted)), 4),
        "by_source": by_source,
    }


def _evaluate_v1_df(
    df: pd.DataFrame,
    v1_probs: np.ndarray,
    v1_class_names: list[str],
    sp_to_idx: dict[str, int],
    dis_to_idx: dict[str, int],
) -> dict:
    v1_idx = np.argmax(v1_probs, axis=1)
    v1_sp_pred = np.array([sp_to_idx[PLANTVILLAGE_CLASS_MAP[v1_class_names[i]][0]] for i in v1_idx], dtype=np.int32)
    v1_dis_pred = np.array([dis_to_idx[PLANTVILLAGE_CLASS_MAP[v1_class_names[i]][1]] for i in v1_idx], dtype=np.int32)
    v1_supported_sp = {sp_to_idx[PLANTVILLAGE_CLASS_MAP[c][0]] for c in v1_class_names}

    y_sp = df["species_id"].to_numpy(dtype=np.int32)
    y_dis = df["disease_id"].to_numpy(dtype=np.int32)
    dis_mask = df["disease_supervision_mask"].to_numpy(dtype=np.int32) == 1
    sup_mask = np.isin(y_sp, list(v1_supported_sp))

    sp_all = compute_masked_classification_metrics(y_sp, v1_sp_pred)
    sp_sup = compute_masked_classification_metrics(y_sp, v1_sp_pred, sup_mask) if np.any(sup_mask) else None
    dis_m = compute_masked_classification_metrics(y_dis, v1_dis_pred, dis_mask) if np.any(dis_mask) else None
    joint = float(np.mean((y_sp[dis_mask] == v1_sp_pred[dis_mask]) & (y_dis[dis_mask] == v1_dis_pred[dis_mask]))) if np.any(dis_mask) else None

    return {
        "total": int(len(df)),
        "v1_supported_count": int(np.sum(sup_mask)),
        "v1_unsupported_count": int(np.sum(~sup_mask)),
        "species_all": sp_all,
        "species_v1_supported_only": sp_sup,
        "disease_masked": dis_m,
        "joint_masked": round(joint, 4) if joint is not None else None,
    }


def main() -> None:
    _configure_gpu()
    frozen = json.loads((V2_DIR / "frozen_evaluation_config.json").read_text(encoding="utf-8"))
    ckpt = REPO_ROOT / frozen["model_path"]
    assert _sha256(ckpt) == frozen["model_sha256"], "Frozen V2 checkpoint hash mismatch!"

    v2_model = tf.keras.models.load_model(ckpt, compile=False)
    v1_model = tf.keras.models.load_model(REPO_ROOT / "plant-disease" / "models" / "plantdiseasemodel.h5", compile=False)
    v1_classes = json.loads((REPO_ROOT / "plant-disease" / "class_names.json").read_text(encoding="utf-8"))

    species_list = json.loads((V2_DIR / "species_classes.json").read_text(encoding="utf-8"))
    disease_list = json.loads((V2_DIR / "disease_classes.json").read_text(encoding="utf-8"))
    sp_to_idx = {s: i for i, s in enumerate(species_list)}
    dis_to_idx = {d: i for i, d in enumerate(disease_list)}
    resolver = CompatibilityResolver(V2_DIR)

    cal = frozen["calibration"]
    t_sp = float(cal["temperature_species"])
    t_dis = float(cal["temperature_disease"])
    conf_th = float(cal["species_conf_threshold"])
    marg_th = float(cal["species_margin_threshold"])

    reports_dir = V2_DIR / "reports"
    splits = {
        "test": pd.read_csv(V2_DIR / "splits" / "test.csv"),
        "protected_v1_test": pd.read_csv(V2_DIR / "splits" / "protected_v1_test.csv"),
        "protected_plantdoc_test": pd.read_csv(V2_DIR / "splits" / "protected_plantdoc_test.csv"),
        "protected_regression_eval": pd.read_csv(V2_DIR / "splits" / "protected_regression_eval.csv"),
    }

    all_v2_res = {}
    all_v1_res = {}
    comp_rows = []
    test_v2_out = None

    for name, df in splits.items():
        paths = [str(REPO_ROOT / p) for p in df["image_path"]]
        v2_out = _predict_v2(v2_model, paths, t_sp=t_sp, t_dis=t_dis)
        v1_probs = _predict_v1(v1_model, paths)
        if name == "test":
            test_v2_out = v2_out
        v2_res = _evaluate_v2_df(df, v2_out, resolver, conf_th, marg_th)
        v1_res = _evaluate_v1_df(df, v1_probs, v1_classes, sp_to_idx, dis_to_idx)
        all_v2_res[name] = v2_res
        all_v1_res[name] = v1_res

        comp_rows.append({
            "partition": name,
            "n_total": v2_res["total"],
            "v1_supported_n": v1_res["v1_supported_count"],
            "v1_species_acc_all": v1_res["species_all"]["accuracy"],
            "v1_species_acc_supported": v1_res["species_v1_supported_only"]["accuracy"] if v1_res["species_v1_supported_only"] else None,
            "v2_species_acc_all": v2_res["species_metrics"]["accuracy"],
            "v2_species_macro_f1": v2_res["species_metrics"]["macro_f1"],
            "v1_disease_acc": v1_res["disease_masked"]["accuracy"] if v1_res["disease_masked"] else None,
            "v2_disease_acc": v2_res["disease_metrics_masked"]["accuracy"] if v2_res["disease_metrics_masked"] else None,
            "v1_joint_acc": v1_res["joint_masked"],
            "v2_joint_acc": v2_res["joint_breakdown_masked"]["both_correct"] if v2_res["joint_breakdown_masked"] else None,
        })

        if name == "protected_regression_eval":
            reg_df = df[["image_id", "image_path", "species_name", "species_id"]].copy()
            reg_df["v1_pred_species"] = [
                PLANTVILLAGE_CLASS_MAP[v1_classes[i]][0] for i in np.argmax(v1_probs, axis=1)
            ]
            reg_df["v1_conf"] = np.round(np.max(v1_probs, axis=1), 4)
            reg_df["v2_pred_species"] = [species_list[i] for i in np.argmax(v2_out["species_probs"], axis=1)]
            reg_df["v2_conf"] = np.round(np.max(v2_out["species_probs"], axis=1), 4)
            reg_df["v2_correct"] = reg_df["v2_pred_species"] == reg_df["species_name"]
            reg_df.to_csv(reports_dir / "v2_regression_results.csv", index=False)

    # Save detailed test.csv species/disease reports & confusion matrices
    test_df = splits["test"]
    y_sp_t = test_df["species_id"].to_numpy(dtype=np.int32)
    y_dis_t = test_df["disease_id"].to_numpy(dtype=np.int32)
    dis_mask_t = test_df["disease_supervision_mask"].to_numpy(dtype=np.int32) == 1
    sp_pred_t = np.argmax(test_v2_out["species_probs"], axis=1)
    dis_pred_t = np.argmax(test_v2_out["disease_probs"], axis=1)

    # V1-supported vs Newly introduced species breakdown on test.csv
    v1_supported_sp = {sp_to_idx[PLANTVILLAGE_CLASS_MAP[c][0]] for c in v1_classes}
    sup_t_mask = np.isin(y_sp_t, list(v1_supported_sp))
    all_v2_res["test"]["v1_supported_species_subset"] = compute_masked_classification_metrics(y_sp_t, sp_pred_t, sup_t_mask)
    all_v2_res["test"]["newly_introduced_species_subset"] = compute_masked_classification_metrics(y_sp_t, sp_pred_t, ~sup_t_mask)

    sp_rep = classification_report(
        y_sp_t, sp_pred_t, labels=list(range(len(species_list))), target_names=species_list, output_dict=True, zero_division=0
    )
    pd.DataFrame([{"label": k, **v} for k, v in sp_rep.items() if isinstance(v, dict)]).to_csv(
        reports_dir / "v2_final_species_report.csv", index=False
    )
    dis_rep = classification_report(
        y_dis_t[dis_mask_t], dis_pred_t[dis_mask_t], labels=list(range(len(disease_list))), target_names=disease_list, output_dict=True, zero_division=0
    )
    pd.DataFrame([{"label": k, **v} for k, v in dis_rep.items() if isinstance(v, dict)]).to_csv(
        reports_dir / "v2_final_disease_report.csv", index=False
    )

    sp_cm = confusion_matrix(y_sp_t, sp_pred_t, labels=list(range(len(species_list))))
    dis_cm = confusion_matrix(y_dis_t[dis_mask_t], dis_pred_t[dis_mask_t], labels=list(range(len(disease_list))))
    for title, cm, labels, out_name, figsize in [
        ("PlantHealth AI V2 — Held-Out Test Species Confusion Matrix (40 Classes)", sp_cm, species_list, "v2_final_species_confusion_matrix.png", (14, 12)),
        ("PlantHealth AI V2 — Held-Out Test Disease Confusion Matrix (21 Classes)", dis_cm, disease_list, "v2_final_disease_confusion_matrix.png", (11, 9)),
    ]:
        fig, ax = plt.subplots(figsize=figsize)
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cm_norm, cmap="Greens", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(reports_dir / out_name, dpi=180)
        plt.close(fig)

    # OOD Final Test Evaluation
    ood_test_df = pd.read_csv(V2_DIR / "splits" / "ood_test.csv")
    ood_paths = [str(REPO_ROOT / p) for p in ood_test_df["image_path"]]
    ood_v2_out = _predict_v2(v2_model, ood_paths, t_sp=t_sp, t_dis=t_dis)
    ood_v1_probs = _predict_v1(v1_model, ood_paths)

    id_sig = compute_uncertainty_signals(test_v2_out["species_probs"], test_v2_out["species_logits"], temperature=t_sp)
    ood_sig = compute_uncertainty_signals(ood_v2_out["species_probs"], ood_v2_out["species_logits"], temperature=t_sp)
    ood_metrics = {
        "max_confidence": compute_ood_detection_metrics(id_sig["max_confidence"], ood_sig["max_confidence"]),
        "margin": compute_ood_detection_metrics(id_sig["margin"], ood_sig["margin"]),
        "neg_entropy": compute_ood_detection_metrics(-id_sig["entropy"], -ood_sig["entropy"]),
        "energy_score": compute_ood_detection_metrics(id_sig["energy_score"], ood_sig["energy_score"]),
    }
    ood_acc_v2 = apply_rejection_thresholds(ood_v2_out["species_probs"], conf_threshold=conf_th, margin_threshold=marg_th)
    ood_far_by_type = {}
    for ot in sorted(ood_test_df["ood_type"].unique()):
        m = (ood_test_df["ood_type"] == ot).to_numpy()
        ood_far_by_type[ot] = {
            "count": int(np.sum(m)),
            "v2_false_acceptance_rate": round(float(np.mean(ood_acc_v2[m])), 4),
            "v2_rejection_rate": round(float(1.0 - np.mean(ood_acc_v2[m])), 4),
            "v1_forced_at_0_70": round(float(np.mean(np.max(ood_v1_probs[m], axis=1) >= 0.70)), 4),
        }

    ood_eval = {
        "ood_test_total": int(len(ood_test_df)),
        "frozen_thresholds": {"conf": conf_th, "margin": marg_th},
        "v2_overall_far": round(float(np.mean(ood_acc_v2)), 4),
        "v2_overall_rejection_rate": round(float(1.0 - np.mean(ood_acc_v2)), 4),
        "v1_overall_forced_at_0_70": round(float(np.mean(np.max(ood_v1_probs, axis=1) >= 0.70)), 4),
        "ood_detection_auroc_auprc": ood_metrics,
        "by_ood_type": ood_far_by_type,
    }
    (reports_dir / "v2_ood_evaluation.json").write_text(json.dumps(ood_eval, indent=2), encoding="utf-8")

    # Promotion Gates Check
    gates = frozen["promotion_gates"]
    t_m = all_v2_res["test"]
    pv_m = all_v2_res["protected_v1_test"]
    pd_m = all_v2_res["protected_plantdoc_test"]
    gate_results = {
        "protected_v1_test_species_acc": {
            "required": gates["protected_v1_test_species_acc_min"],
            "actual": pv_m["species_metrics"]["accuracy"],
            "passed": pv_m["species_metrics"]["accuracy"] >= gates["protected_v1_test_species_acc_min"],
        },
        "protected_v1_test_joint_acc": {
            "required": gates["protected_v1_test_joint_acc_min"],
            "actual": pv_m["joint_breakdown_masked"]["both_correct"],
            "passed": pv_m["joint_breakdown_masked"]["both_correct"] >= gates["protected_v1_test_joint_acc_min"],
        },
        "v2_test_species_acc": {
            "required": gates["v2_test_species_acc_min"],
            "actual": t_m["species_metrics"]["accuracy"],
            "passed": t_m["species_metrics"]["accuracy"] >= gates["v2_test_species_acc_min"],
        },
        "v2_test_species_macro_f1": {
            "required": gates["v2_test_species_macro_f1_min"],
            "actual": t_m["species_metrics"]["macro_f1"],
            "passed": t_m["species_metrics"]["macro_f1"] >= gates["v2_test_species_macro_f1_min"],
        },
        "v2_test_user30_species_acc": {
            "required": gates["v2_test_user30_species_acc_min"],
            "actual": t_m["by_source"]["user_30_species"]["accuracy"],
            "passed": t_m["by_source"]["user_30_species"]["accuracy"] >= gates["v2_test_user30_species_acc_min"],
        },
        "protected_plantdoc_test_species_acc": {
            "required": gates["protected_plantdoc_test_species_acc_min"],
            "actual": pd_m["species_metrics"]["accuracy"],
            "passed": pd_m["species_metrics"]["accuracy"] >= gates["protected_plantdoc_test_species_acc_min"],
        },
        "v2_test_disease_acc_masked": {
            "required": gates["v2_test_disease_acc_masked_min"],
            "actual": t_m["disease_metrics_masked"]["accuracy"],
            "passed": t_m["disease_metrics_masked"]["accuracy"] >= gates["v2_test_disease_acc_masked_min"],
        },
        "v2_test_disease_macro_f1_masked": {
            "required": gates["v2_test_disease_macro_f1_masked_min"],
            "actual": t_m["disease_metrics_masked"]["macro_f1"],
            "passed": t_m["disease_metrics_masked"]["macro_f1"] >= gates["v2_test_disease_macro_f1_masked_min"],
        },
    }

    pd.DataFrame(comp_rows).to_csv(reports_dir / "v1_vs_v2_comparison.csv", index=False)
    (reports_dir / "v2_final_test_metrics.json").write_text(
        json.dumps({"v2": all_v2_res, "v1": all_v1_res, "promotion_gates": gate_results}, indent=2),
        encoding="utf-8",
    )
    print("GATES:", json.dumps(gate_results, indent=2))
    print("OOD_EVAL:", json.dumps(ood_eval, indent=2))


if __name__ == "__main__":
    main()
