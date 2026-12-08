"""Phase 10E full two-stage training & validation evaluation for Multi-Task EfficientNetB0."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import sys
import time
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
from src.data_pipeline import make_multitask_dataset  # noqa: E402
from src.metrics import compute_masked_classification_metrics  # noqa: E402
from src.models.multitask_efficientnet import build_multitask_efficientnet_b0  # noqa: E402
from src.uncertainty import compute_uncertainty_signals  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _configure_gpu() -> list[str]:
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    return [g.name for g in gpus]


def _verify_v1_checksums() -> None:
    baseline = json.loads((V2_DIR / "reports" / "v1_checksums_baseline.json").read_text(encoding="utf-8"))
    for rel_path, meta in baseline.items():
        p = REPO_ROOT / rel_path
        if not p.exists() or _sha256(p) != meta["sha256"]:
            raise RuntimeError(f"V1 checksum verification failed for {rel_path}")


def _make_source_balanced_df(train_df: pd.DataFrame, cfg: dict, seed: int) -> tuple[pd.DataFrame, dict]:
    samp = cfg["sampling"]
    pv_all = train_df[train_df["source_dataset"] == "plantvillage"]
    pv = pv_all.sample(n=min(int(samp["plantvillage_cap"]), len(pv_all)), random_state=seed)
    user = train_df[train_df["source_dataset"] == "user_30_species"]
    pd_df = train_df[train_df["source_dataset"] == "plantdoc"]
    pd_rep = pd.concat([pd_df] * int(samp["plantdoc_multiplier"]), ignore_index=True)
    balanced = (
        pd.concat([pv, user, pd_rep], ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    dist = {
        "total_samples_per_epoch": int(len(balanced)),
        "by_source": {k: int(v) for k, v in balanced["source_dataset"].value_counts().items()},
        "disease_supervised_samples": int((balanced["disease_supervision_mask"] == 1).sum()),
        "species_only_samples": int((balanced["disease_supervision_mask"] == 0).sum()),
    }
    return balanced, dist


def evaluate_model_on_val(
    model: tf.keras.Model,
    val_df: pd.DataFrame,
    val_x_ds: tf.data.Dataset,
    species_list: list[str],
    disease_list: list[str],
    resolver: CompatibilityResolver,
    obj_weights: dict[str, float],
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    preds = model.predict(val_x_ds, verbose=0)
    sp_probs = preds["species"]
    dis_probs = preds["disease"]
    sp_pred = np.argmax(sp_probs, axis=1)
    dis_pred = np.argmax(dis_probs, axis=1)

    y_sp = val_df["species_id"].to_numpy(dtype=np.int32)
    y_dis = val_df["disease_id"].to_numpy(dtype=np.int32)
    dis_mask = val_df["disease_supervision_mask"].to_numpy(dtype=np.int32) == 1

    sp_all = compute_masked_classification_metrics(y_sp, sp_pred)
    dis_all = compute_masked_classification_metrics(y_dis, dis_pred, dis_mask)
    joint_acc = float(np.mean((y_sp[dis_mask] == sp_pred[dis_mask]) & (y_dis[dis_mask] == dis_pred[dis_mask])))

    # Compatibility-resolved disease prediction on disease-labelled rows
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

    by_src = {}
    for src in sorted(val_df["source_dataset"].unique()):
        sm = (val_df["source_dataset"] == src).to_numpy()
        by_src[src] = compute_masked_classification_metrics(y_sp, sp_pred, sm)

    sel_score = (
        obj_weights["species_macro_f1"] * sp_all["macro_f1"]
        + obj_weights["user30_species_acc"] * by_src["user_30_species"]["accuracy"]
        + obj_weights["plantdoc_species_acc"] * by_src["plantdoc"]["accuracy"]
        + obj_weights["disease_macro_f1"] * dis_all["macro_f1"]
    )
    metrics = {
        "species_acc": sp_all["accuracy"],
        "species_macro_f1": sp_all["macro_f1"],
        "species_macro_precision": sp_all["macro_precision"],
        "species_macro_recall": sp_all["macro_recall"],
        "disease_acc": dis_all["accuracy"],
        "disease_macro_f1": dis_all["macro_f1"],
        "disease_macro_precision": dis_all["macro_precision"],
        "disease_macro_recall": dis_all["macro_recall"],
        "joint_acc": round(joint_acc, 4),
        "compat_disease_acc": round(compat_dis_acc, 4),
        "by_source": by_src,
        "selection_score": round(float(sel_score), 4),
    }
    return metrics, sp_probs, dis_probs, sp_pred, dis_pred


class EpochValidationCallback(tf.keras.callbacks.Callback):
    """Compute per-epoch masked F1, joint accuracy, and per-source validation metrics."""

    def __init__(
        self,
        val_df: pd.DataFrame,
        val_x_ds: tf.data.Dataset,
        species_list: list[str],
        disease_list: list[str],
        resolver: CompatibilityResolver,
        obj_weights: dict[str, float],
        records: list[dict],
        stage_name: str,
    ):
        super().__init__()
        self.val_df = val_df
        self.val_x_ds = val_x_ds
        self.species_list = species_list
        self.disease_list = disease_list
        self.resolver = resolver
        self.obj_weights = obj_weights
        self.records = records
        self.stage_name = stage_name

    def on_epoch_end(self, epoch: int, logs: dict | None = None):
        logs = logs or {}
        m, _, _, _, _ = evaluate_model_on_val(
            self.model, self.val_df, self.val_x_ds, self.species_list, self.disease_list, self.resolver, self.obj_weights
        )
        rec = {
            "stage": self.stage_name,
            "epoch": int(epoch + 1),
            **{k: round(float(v), 5) for k, v in logs.items()},
            "val_species_macro_f1": m["species_macro_f1"],
            "val_disease_macro_f1": m["disease_macro_f1"],
            "val_joint_acc": m["joint_acc"],
            "val_pv_species_acc": m["by_source"]["plantvillage"]["accuracy"],
            "val_user30_species_acc": m["by_source"]["user_30_species"]["accuracy"],
            "val_plantdoc_species_acc": m["by_source"]["plantdoc"]["accuracy"],
            "selection_score": m["selection_score"],
        }
        self.records.append(rec)
        print(
            f"  [{self.stage_name} ep {epoch+1}] "
            f"sp_f1={m['species_macro_f1']:.4f} dis_f1={m['disease_macro_f1']:.4f} "
            f"joint={m['joint_acc']:.4f} user30={m['by_source']['user_30_species']['accuracy']:.4f} "
            f"plantdoc={m['by_source']['plantdoc']['accuracy']:.4f} sel={m['selection_score']:.4f}"
        )
        gc.collect()


def unfreeze_efficientnet_top_layers(model: tf.keras.Model, unfreeze_from_layer: str) -> dict:
    """Unfreeze upper EfficientNet layers while keeping backbone BatchNormalization frozen."""
    unfreeze = False
    trainable_conv = 0
    frozen_bn = 0
    for layer in model.layers:
        if layer.name == unfreeze_from_layer:
            unfreeze = True
        if layer.name in {"shared_bn", "shared_drop", "species_dense", "species_drop", "species", "disease_dense", "disease_drop", "disease"}:
            layer.trainable = True
            continue
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
            frozen_bn += 1
        else:
            layer.trainable = unfreeze
            if unfreeze:
                trainable_conv += 1
    if not unfreeze:
        raise ValueError(f"Layer '{unfreeze_from_layer}' not found in model.")
    return {"unfrozen_backbone_layers": trainable_conv, "frozen_backbone_bn_layers": frozen_bn}


def _save_confusion_and_reports(
    val_df: pd.DataFrame,
    sp_pred: np.ndarray,
    dis_pred: np.ndarray,
    species_list: list[str],
    disease_list: list[str],
    reports_dir: Path,
) -> None:
    y_sp = val_df["species_id"].to_numpy(dtype=np.int32)
    y_dis = val_df["disease_id"].to_numpy(dtype=np.int32)
    dis_mask = val_df["disease_supervision_mask"].to_numpy(dtype=np.int32) == 1

    # Species report & CM
    sp_rep = classification_report(
        y_sp, sp_pred, labels=list(range(len(species_list))), target_names=species_list, output_dict=True, zero_division=0
    )
    dis_rep = classification_report(
        y_dis[dis_mask], dis_pred[dis_mask], labels=list(range(len(disease_list))), target_names=disease_list, output_dict=True, zero_division=0
    )
    rows = []
    for task, rep in [("species", sp_rep), ("disease", dis_rep)]:
        for name, vals in rep.items():
            if isinstance(vals, dict):
                rows.append({"task": task, "label": name, **vals})
    pd.DataFrame(rows).to_csv(reports_dir / "v2_validation_classification_report.csv", index=False)

    sp_cm = confusion_matrix(y_sp, sp_pred, labels=list(range(len(species_list))))
    pd.DataFrame(sp_cm, index=species_list, columns=species_list).to_csv(reports_dir / "v2_species_confusion_matrix.csv")
    dis_cm = confusion_matrix(y_dis[dis_mask], dis_pred[dis_mask], labels=list(range(len(disease_list))))
    pd.DataFrame(dis_cm, index=disease_list, columns=disease_list).to_csv(reports_dir / "v2_disease_confusion_matrix.csv")

    for title, cm, labels, out_name, figsize in [
        ("PlantHealth AI V2 — Validation Species Confusion Matrix (40 Classes)", sp_cm, species_list, "v2_species_confusion_matrix.png", (14, 12)),
        ("PlantHealth AI V2 — Validation Disease Confusion Matrix (21 Classes, Masked)", dis_cm, disease_list, "v2_disease_confusion_matrix.png", (11, 9)),
    ]:
        fig, ax = plt.subplots(figsize=figsize)
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cm_norm, cmap="Greens", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(reports_dir / out_name, dpi=180)
        plt.close(fig)


def _save_training_and_source_plots(history_records: list[dict], val_metrics: dict, reports_dir: Path) -> None:
    df = pd.DataFrame(history_records)
    epochs = np.arange(1, len(df) + 1)
    s1_end = int((df["stage"] == "stage1").sum())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(epochs, df["species_acc"], label="Train Species Acc", marker="o")
    axes[0].plot(epochs, df["val_species_acc"], label="Val Species Acc", marker="o")
    axes[0].plot(epochs, df["disease_acc"], label="Train Disease Acc", marker="s", linestyle="--")
    axes[0].plot(epochs, df["val_disease_acc"], label="Val Disease Acc", marker="s", linestyle="--")
    if 0 < s1_end < len(df):
        axes[0].axvline(s1_end + 0.5, color="gray", linestyle=":", label="Stage 2 Fine-Tune Start")
    axes[0].set_title("V2 Multi-Task EfficientNetB0 — Accuracy")
    axes[0].set_xlabel("Cumulative Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, df["species_loss"], label="Train Species Loss", marker="o")
    axes[1].plot(epochs, df["val_species_loss"], label="Val Species Loss", marker="o")
    axes[1].plot(epochs, df["disease_loss"], label="Train Disease Loss", marker="s", linestyle="--")
    axes[1].plot(epochs, df["val_disease_loss"], label="Val Disease Loss", marker="s", linestyle="--")
    if 0 < s1_end < len(df):
        axes[1].axvline(s1_end + 0.5, color="gray", linestyle=":", label="Stage 2 Fine-Tune Start")
    axes[1].set_title("V2 Multi-Task EfficientNetB0 — Masked Loss")
    axes[1].set_xlabel("Cumulative Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(reports_dir / "v2_training_curves.png", dpi=180)
    plt.close(fig)

    # Per-source comparison: V1 baseline vs Pilot vs V2 Full
    sources = ["PlantVillage", "User 30-Species", "PlantDoc"]
    v1_vals = [0.9993, 0.0275, 0.4128]
    pilot_vals = [0.9693, 0.6574, 0.7064]
    v2_vals = [
        val_metrics["by_source"]["plantvillage"]["accuracy"],
        val_metrics["by_source"]["user_30_species"]["accuracy"],
        val_metrics["by_source"]["plantdoc"]["accuracy"],
    ]
    x = np.arange(len(sources))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - w, v1_vals, w, label="V1 ResNet50 Baseline", color="#9aa59f")
    b2 = ax.bar(x, pilot_vals, w, label="V2 Pilot EfficientNetB0 (3 ep)", color="#659b7c")
    b3 = ax.bar(x + w, v2_vals, w, label="V2 Full EfficientNetB0", color="#174D35")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h*100:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(sources)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Species Accuracy")
    ax.set_title("Validation Species Accuracy by Source (N = 7,981)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(reports_dir / "v2_per_source_comparison.png", dpi=180)
    plt.close(fig)


def run_full_training(config_path: Path, skip_stage1: bool = False, resume_stage2: bool = False, evaluate_only: bool = False) -> None:
    _verify_v1_checksums()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    batch_size = int(cfg["batch_size"])
    tf.keras.utils.set_random_seed(seed)
    gpus = _configure_gpu()
    if not gpus:
        raise RuntimeError("No GPU detected; Phase 10E full training requires RTX 4060 GPU.")
    print("FULL_TRAIN_GPUS:", gpus)

    train_df = pd.read_csv(V2_DIR / "splits" / "train.csv")
    val_df = pd.read_csv(V2_DIR / "splits" / "val.csv")
    species_list = json.loads((V2_DIR / "species_classes.json").read_text(encoding="utf-8"))
    disease_list = json.loads((V2_DIR / "disease_classes.json").read_text(encoding="utf-8"))
    resolver = CompatibilityResolver(V2_DIR)
    obj_weights = cfg["selection_objective"]["weights"]

    bal_train_df, sampling_dist = _make_source_balanced_df(train_df, cfg, seed)
    print("SAMPLED_EPOCH_DIST:", sampling_dist)

    models_dir = V2_DIR / "models"
    reports_dir = V2_DIR / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    s1_ckpt = models_dir / "v2_efficientnet_stage1_best.keras"
    s2_ckpt = models_dir / "v2_efficientnet_finetuned_best.keras"
    final_ckpt = models_dir / "planthealth_v2_best.keras"

    tr_ds = make_multitask_dataset(bal_train_df, repo_root=REPO_ROOT, batch_size=batch_size, mode="efficientnet", training=True, seed=seed)
    va_ds = make_multitask_dataset(val_df, repo_root=REPO_ROOT, batch_size=batch_size, mode="efficientnet", training=False, seed=seed)
    val_x_ds = va_ds.map(lambda x, y, w: x)

    epoch_records: list[dict] = []

    # Stage 1
    t_s1 = time.perf_counter()
    s1_csv = reports_dir / "v2_stage1_history.csv"
    if skip_stage1 and s1_ckpt.exists():
        print("Skipping Stage 1 training; loading existing checkpoint:", s1_ckpt)
        model = tf.keras.models.load_model(s1_ckpt)
        if s1_csv.exists():
            s1_df = pd.read_csv(s1_csv)
            for _, row in s1_df.iterrows():
                rec = {"stage": "stage1", "epoch": int(row["epoch"]) + 1}
                for col in s1_df.columns:
                    if col != "epoch":
                        rec[col] = round(float(row[col]), 5)
                epoch_records.append(rec)
        s1_dur = 0.0
    else:
        s1_cfg = cfg["stage1"]
        model, _ = build_multitask_efficientnet_b0(
            num_species=len(species_list),
            num_diseases=len(disease_list),
            dropout_rate=float(cfg["dropout_rate"]),
            seed=seed,
            species_weight=float(cfg["loss_weights"]["species"]),
            disease_weight=float(cfg["loss_weights"]["disease"]),
        )
        model.compile(optimizer=tf.keras.optimizers.Adam(float(s1_cfg["learning_rate"])))
        model.fit(
            tr_ds,
            validation_data=va_ds,
            epochs=int(s1_cfg["max_epochs"]),
            callbacks=[
                EpochValidationCallback(val_df, val_x_ds, species_list, disease_list, resolver, obj_weights, epoch_records, "stage1"),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=float(s1_cfg["lr_reduce_factor"]),
                    patience=int(s1_cfg["lr_reduce_patience"]),
                    min_lr=float(s1_cfg["min_lr"]),
                ),
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(s1_cfg["early_stopping_patience"]), restore_best_weights=True),
                tf.keras.callbacks.ModelCheckpoint(str(s1_ckpt), monitor="val_loss", save_best_only=True),
                tf.keras.callbacks.CSVLogger(str(reports_dir / "v2_stage1_history.csv")),
            ],
            verbose=2,
        )
        s1_dur = round(time.perf_counter() - t_s1, 1)

    s1_sha = _sha256(s1_ckpt)
    del model
    tf.keras.backend.clear_session()
    gc.collect()

    # Evaluate Stage 1 best checkpoint
    s1_best = tf.keras.models.load_model(s1_ckpt)
    s1_metrics, _, _, _, _ = evaluate_model_on_val(s1_best, val_df, val_x_ds, species_list, disease_list, resolver, obj_weights)
    print("STAGE1_BEST_VAL:", json.dumps(s1_metrics, indent=2))

    # Stage 2: Selective fine-tuning from exact Stage 1 best checkpoint (or resume from Stage 2 checkpoint)
    s2_cfg = cfg["stage2"]
    s2_csv = reports_dir / "v2_stage2_history.csv"
    unfreeze_info = unfreeze_efficientnet_top_layers(s1_best, s2_cfg["unfreeze_from_layer"])
    if evaluate_only and s2_ckpt.exists():
        print("Evaluate-only mode: using existing Stage 2 checkpoint:", s2_ckpt)
        if s2_csv.exists():
            s2_prev_df = pd.read_csv(s2_csv)
            for _, row in s2_prev_df.iterrows():
                rec = {"stage": "stage2", "epoch": int(row["epoch"]) + 1}
                for col in s2_prev_df.columns:
                    if col != "epoch":
                        rec[col] = round(float(row[col]), 5)
                epoch_records.append(rec)
        s2_dur = 0.0
    else:
        initial_s2_epoch = 0
        s2_best_threshold = None
        if resume_stage2 and s2_ckpt.exists() and s2_csv.exists():
            print("Resuming Stage 2 from checkpoint:", s2_ckpt)
            s2_prev_df = pd.read_csv(s2_csv)
            initial_s2_epoch = int(len(s2_prev_df))
            s2_best_threshold = float(s2_prev_df["val_loss"].min())
            for _, row in s2_prev_df.iterrows():
                rec = {"stage": "stage2", "epoch": int(row["epoch"]) + 1}
                for col in s2_prev_df.columns:
                    if col != "epoch":
                        rec[col] = round(float(row[col]), 5)
                epoch_records.append(rec)
            del s1_best
            tf.keras.backend.clear_session()
            gc.collect()
            s1_best = tf.keras.models.load_model(s2_ckpt)

        unfreeze_info = unfreeze_efficientnet_top_layers(s1_best, s2_cfg["unfreeze_from_layer"])
        print("STAGE2_UNFREEZE:", unfreeze_info)
        s1_best.compile(optimizer=tf.keras.optimizers.Adam(float(s2_cfg["learning_rate"])))

        t_s2 = time.perf_counter()
        s1_best.fit(
            tr_ds,
            validation_data=va_ds,
            initial_epoch=initial_s2_epoch,
            epochs=int(s2_cfg["max_epochs"]),
            callbacks=[
                EpochValidationCallback(val_df, val_x_ds, species_list, disease_list, resolver, obj_weights, epoch_records, "stage2"),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=float(s2_cfg["lr_reduce_factor"]),
                    patience=int(s2_cfg["lr_reduce_patience"]),
                    min_lr=float(s2_cfg["min_lr"]),
                ),
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(s2_cfg["early_stopping_patience"]), restore_best_weights=True),
                tf.keras.callbacks.ModelCheckpoint(
                    str(s2_ckpt),
                    monitor="val_loss",
                    save_best_only=True,
                    initial_value_threshold=s2_best_threshold,
                ),
                tf.keras.callbacks.CSVLogger(str(s2_csv), append=resume_stage2 and s2_csv.exists()),
            ],
            verbose=2,
        )
        s2_dur = round(time.perf_counter() - t_s2, 1)
    s2_sha = _sha256(s2_ckpt)
    del s1_best
    tf.keras.backend.clear_session()
    gc.collect()

    s2_best = tf.keras.models.load_model(s2_ckpt)
    s2_metrics, s2_sp_probs, s2_dis_probs, s2_sp_pred, s2_dis_pred = evaluate_model_on_val(
        s2_best, val_df, val_x_ds, species_list, disease_list, resolver, obj_weights
    )
    print("STAGE2_BEST_VAL:", json.dumps(s2_metrics, indent=2))

    # Select stronger checkpoint across Stage 1 and Stage 2
    if s2_metrics["selection_score"] >= s1_metrics["selection_score"]:
        selected_stage = "stage2_finetuned"
        selected_ckpt = s2_ckpt
        selected_metrics = s2_metrics
        sp_probs, dis_probs, sp_pred, dis_pred = s2_sp_probs, s2_dis_probs, s2_sp_pred, s2_dis_pred
        del s2_best
    else:
        selected_stage = "stage1_frozen"
        selected_ckpt = s1_ckpt
        del s2_best
        tf.keras.backend.clear_session()
        gc.collect()
        s1_reload = tf.keras.models.load_model(s1_ckpt)
        selected_metrics, sp_probs, dis_probs, sp_pred, dis_pred = evaluate_model_on_val(
            s1_reload, val_df, val_x_ds, species_list, disease_list, resolver, obj_weights
        )
        del s1_reload

    shutil.copy2(selected_ckpt, final_ckpt)
    final_sha = _sha256(final_ckpt)
    tf.keras.backend.clear_session()
    gc.collect()

    # Uncertainty / calibration summary on validation split
    sp_unc = compute_uncertainty_signals(sp_probs)
    y_sp = val_df["species_id"].to_numpy(dtype=np.int32)
    correct_mask = sp_pred == y_sp
    val_unc_summary = {
        "mean_conf_correct": round(float(np.mean(sp_unc["max_confidence"][correct_mask])), 4),
        "mean_conf_incorrect": round(float(np.mean(sp_unc["max_confidence"][~correct_mask])), 4) if np.any(~correct_mask) else None,
        "mean_margin_correct": round(float(np.mean(sp_unc["margin"][correct_mask])), 4),
        "mean_margin_incorrect": round(float(np.mean(sp_unc["margin"][~correct_mask])), 4) if np.any(~correct_mask) else None,
        "mean_entropy_correct": round(float(np.mean(sp_unc["entropy"][correct_mask])), 4),
        "mean_entropy_incorrect": round(float(np.mean(sp_unc["entropy"][~correct_mask])), 4) if np.any(~correct_mask) else None,
        "accepted_at_0_50_conf_0_10_margin": round(float(np.mean((sp_unc["max_confidence"] >= 0.50) & (sp_unc["margin"] >= 0.10))), 4),
        "accepted_acc_at_0_50_conf_0_10_margin": round(
            float(np.mean(correct_mask[(sp_unc["max_confidence"] >= 0.50) & (sp_unc["margin"] >= 0.10)])), 4
        ),
    }

    _save_confusion_and_reports(val_df, sp_pred, dis_pred, species_list, disease_list, reports_dir)
    _save_training_and_source_plots(epoch_records, selected_metrics, reports_dir)

    (reports_dir / "v2_training_history.json").write_text(json.dumps(epoch_records, indent=2), encoding="utf-8")
    (reports_dir / "v2_validation_metrics.json").write_text(
        json.dumps({"selected_stage": selected_stage, "metrics": selected_metrics, "uncertainty_val_summary": val_unc_summary}, indent=2),
        encoding="utf-8",
    )
    summary = {
        "config": cfg,
        "gpus": gpus,
        "sampling_distribution": sampling_dist,
        "stage1_duration_sec": s1_dur,
        "stage1_metrics": s1_metrics,
        "stage2_unfreeze": unfreeze_info,
        "stage2_duration_sec": s2_dur,
        "stage2_metrics": s2_metrics,
        "selected_stage": selected_stage,
        "selected_checkpoint": str(final_ckpt.relative_to(REPO_ROOT)).replace("\\", "/"),
    }
    (reports_dir / "v2_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    checksums = {
        "models/v2_efficientnet_stage1_best.keras": {"bytes": s1_ckpt.stat().st_size, "sha256": s1_sha},
        "models/v2_efficientnet_finetuned_best.keras": {"bytes": s2_ckpt.stat().st_size, "sha256": s2_sha},
        "models/planthealth_v2_best.keras": {"bytes": final_ckpt.stat().st_size, "sha256": final_sha},
        "splits/train.csv": {"bytes": (V2_DIR / "splits" / "train.csv").stat().st_size, "sha256": _sha256(V2_DIR / "splits" / "train.csv")},
        "splits/val.csv": {"bytes": (V2_DIR / "splits" / "val.csv").stat().st_size, "sha256": _sha256(V2_DIR / "splits" / "val.csv")},
        "splits/test.csv": {"bytes": (V2_DIR / "splits" / "test.csv").stat().st_size, "sha256": _sha256(V2_DIR / "splits" / "test.csv")},
    }
    (reports_dir / "v2_model_checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    print("PHASE_10E_TRAINING_COMPLETE. Selected:", selected_stage, "SHA256:", final_sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=V2_DIR / "configs" / "v2_train_config.json")
    parser.add_argument("--skip-stage1", action="store_true")
    parser.add_argument("--resume-stage2", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    run_full_training(
        args.config,
        skip_stage1=args.skip_stage1 or args.evaluate_only,
        resume_stage2=args.resume_stage2,
        evaluate_only=args.evaluate_only,
    )
