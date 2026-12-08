"""Pilot training & comparison of Architectures A, B (natural vs balanced), and C on V2 splits."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

V2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_DIR.parent
sys.path.insert(0, str(V2_DIR))

from src.data_pipeline import make_multitask_dataset  # noqa: E402
from src.metrics import compute_masked_classification_metrics  # noqa: E402
from src.models.combined_classifier import (  # noqa: E402
    build_combined_resnet50,
    marginalize_combined_probs,
)
from src.models.multitask_efficientnet import build_multitask_efficientnet_b0  # noqa: E402
from src.models.multitask_resnet50 import build_multitask_resnet50  # noqa: E402


def _configure_gpu() -> list[str]:
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass
    return [g.name for g in gpus]


def _make_source_balanced_df(train_df: pd.DataFrame, seed: int = 42, pv_cap: int = 8000, plantdoc_mult: int = 4) -> pd.DataFrame:
    """Balance PlantVillage dominance against user_30_species and PlantDoc."""
    pv = train_df[train_df["source_dataset"] == "plantvillage"].sample(
        n=min(pv_cap, int((train_df["source_dataset"] == "plantvillage").sum())),
        random_state=seed,
    )
    user = train_df[train_df["source_dataset"] == "user_30_species"]
    pd_df = train_df[train_df["source_dataset"] == "plantdoc"]
    pd_rep = pd.concat([pd_df] * plantdoc_mult, ignore_index=True)
    balanced = pd.concat([pv, user, pd_rep], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return balanced


def _evaluate_multitask_on_val(
    model: tf.keras.Model,
    val_df: pd.DataFrame,
    mode: str,
    batch_size: int,
) -> dict:
    val_ds = make_multitask_dataset(val_df, repo_root=REPO_ROOT, batch_size=batch_size, mode=mode, training=False)
    preds = model.predict(val_ds, verbose=0)
    sp_pred = np.argmax(preds["species"], axis=1)
    dis_pred = np.argmax(preds["disease"], axis=1)

    y_sp = val_df["species_id"].to_numpy(dtype=np.int32)
    y_dis = val_df["disease_id"].to_numpy(dtype=np.int32)
    dis_mask = val_df["disease_supervision_mask"].to_numpy(dtype=np.int32) == 1

    sp_all = compute_masked_classification_metrics(y_sp, sp_pred)
    dis_all = compute_masked_classification_metrics(y_dis, dis_pred, dis_mask)
    joint_acc = float(np.mean((y_sp[dis_mask] == sp_pred[dis_mask]) & (y_dis[dis_mask] == dis_pred[dis_mask])))

    by_src = {}
    for src in sorted(val_df["source_dataset"].unique()):
        sm = (val_df["source_dataset"] == src).to_numpy()
        by_src[src] = compute_masked_classification_metrics(y_sp, sp_pred, sm)

    return {
        "species_acc": sp_all["accuracy"],
        "species_macro_f1": sp_all["macro_f1"],
        "disease_acc": dis_all["accuracy"],
        "disease_macro_f1": dis_all["macro_f1"],
        "joint_acc": round(joint_acc, 4),
        "pv_species_acc": by_src["plantvillage"]["accuracy"],
        "user30_species_acc": by_src["user_30_species"]["accuracy"],
        "user30_species_f1": by_src["user_30_species"]["macro_f1"],
        "plantdoc_species_acc": by_src["plantdoc"]["accuracy"],
        "plantdoc_species_f1": by_src["plantdoc"]["macro_f1"],
    }


def run_pilot(epochs: int = 3, batch_size: int = 32, seed: int = 42, resume: bool = False) -> None:
    tf.keras.utils.set_random_seed(seed)
    gpus = _configure_gpu()
    print("PILOT_DEVICES:", gpus or ["CPU_ONLY"])

    train_df = pd.read_csv(V2_DIR / "splits" / "train.csv")
    val_df = pd.read_csv(V2_DIR / "splits" / "val.csv")
    species_list = json.loads((V2_DIR / "species_classes.json").read_text(encoding="utf-8"))
    disease_list = json.loads((V2_DIR / "disease_classes.json").read_text(encoding="utf-8"))

    hist_dir = V2_DIR / "reports" / "pilot_training_histories"
    hist_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = V2_DIR / "models" / "pilot"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    # 1. Architecture A: Combined ResNet50 on disease-labelled rows only
    dis_train = train_df[train_df["disease_supervision_mask"] == 1].copy().reset_index(drop=True)
    pairs = sorted({(int(r.species_id), int(r.disease_id)) for r in dis_train.itertuples(index=False)})
    pair_to_idx = {p: i for i, p in enumerate(pairs)}
    dis_train["combined_id"] = [pair_to_idx[(int(r.species_id), int(r.disease_id))] for r in dis_train.itertuples(index=False)]

    dis_val = val_df[val_df["disease_supervision_mask"] == 1].copy().reset_index(drop=True)
    dis_val["combined_id"] = [pair_to_idx[(int(r.species_id), int(r.disease_id))] for r in dis_val.itertuples(index=False)]

    def _make_comb_ds(df_c: pd.DataFrame, training: bool):
        paths = [str(REPO_ROOT / p) for p in df_c["image_path"]]
        ys = df_c["combined_id"].to_numpy(dtype=np.int32)
        ds = tf.data.Dataset.from_tensor_slices((paths, ys))
        if training:
            ds = ds.shuffle(min(len(df_c), 8192), seed=seed)
        ds = ds.map(
            lambda p, y: (
                tf.image.resize(tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False), (224, 224)),
                y,
            ),
            num_parallel_calls=tf.data.AUTOTUNE,
        ).batch(batch_size)
        ds = ds.map(
            lambda x, y: (tf.keras.applications.resnet50.preprocess_input(tf.cast(x, tf.float32)), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        return ds.prefetch(tf.data.AUTOTUNE)

    t0 = time.perf_counter()
    arch_a_ckpt = ckpt_dir / "arch_a_combined.keras"
    arch_a_hist = hist_dir / "arch_a_combined.json"
    if resume and arch_a_ckpt.exists() and arch_a_hist.exists():
        comb_model = tf.keras.models.load_model(arch_a_ckpt)
        dur_a = 0.0
    else:
        comb_model, _ = build_combined_resnet50(len(pairs), seed=seed)
        comb_model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        h_a = comb_model.fit(
            _make_comb_ds(dis_train, True),
            validation_data=_make_comb_ds(dis_val, False),
            epochs=epochs,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
                tf.keras.callbacks.ModelCheckpoint(str(arch_a_ckpt), monitor="val_loss", save_best_only=True),
                tf.keras.callbacks.CSVLogger(str(hist_dir / "arch_a_combined.csv")),
            ],
            verbose=2,
        )
        dur_a = round(time.perf_counter() - t0, 1)
        arch_a_hist.write_text(json.dumps({k: [float(v) for v in vs] for k, vs in h_a.history.items()}, indent=2))

    # Evaluate Arch A on full val_df via marginalization
    full_val_x_ds = tf.data.Dataset.from_tensor_slices([str(REPO_ROOT / p) for p in val_df["image_path"]]).map(
        lambda p: tf.keras.applications.resnet50.preprocess_input(
            tf.cast(tf.image.resize(tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False), (224, 224)), tf.float32)
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    comb_probs = comb_model.predict(full_val_x_ds, verbose=0)
    sp_p_a, dis_p_a = marginalize_combined_probs(
        comb_probs,
        np.array([p[0] for p in pairs]),
        np.array([p[1] for p in pairs]),
        len(species_list),
        len(disease_list),
    )
    sp_pred_a = np.argmax(sp_p_a, axis=1)
    dis_pred_a = np.argmax(dis_p_a, axis=1)
    y_sp = val_df["species_id"].to_numpy(dtype=np.int32)
    y_dis = val_df["disease_id"].to_numpy(dtype=np.int32)
    dis_mask = val_df["disease_supervision_mask"].to_numpy(dtype=np.int32) == 1
    sp_m_a = compute_masked_classification_metrics(y_sp, sp_pred_a)
    dis_m_a = compute_masked_classification_metrics(y_dis, dis_pred_a, dis_mask)
    rows.append({
        "model": "arch_a_combined_resnet50",
        "sampling": "disease_labelled_only",
        "params": int(comb_model.count_params()),
        "train_sec": dur_a,
        "species_acc": sp_m_a["accuracy"],
        "species_macro_f1": sp_m_a["macro_f1"],
        "disease_acc": dis_m_a["accuracy"],
        "disease_macro_f1": dis_m_a["macro_f1"],
        "joint_acc": round(float(np.mean((y_sp[dis_mask] == sp_pred_a[dis_mask]) & (y_dis[dis_mask] == dis_pred_a[dis_mask]))), 4),
        "pv_species_acc": compute_masked_classification_metrics(y_sp, sp_pred_a, (val_df["source_dataset"] == "plantvillage").to_numpy())["accuracy"],
        "user30_species_acc": compute_masked_classification_metrics(y_sp, sp_pred_a, (val_df["source_dataset"] == "user_30_species").to_numpy())["accuracy"],
        "user30_species_f1": compute_masked_classification_metrics(y_sp, sp_pred_a, (val_df["source_dataset"] == "user_30_species").to_numpy())["macro_f1"],
        "plantdoc_species_acc": compute_masked_classification_metrics(y_sp, sp_pred_a, (val_df["source_dataset"] == "plantdoc").to_numpy())["accuracy"],
        "plantdoc_species_f1": compute_masked_classification_metrics(y_sp, sp_pred_a, (val_df["source_dataset"] == "plantdoc").to_numpy())["macro_f1"],
    })
    del comb_model
    tf.keras.backend.clear_session()
    gc.collect()

    # 2–4. Multi-task candidates
    bal_train_df = _make_source_balanced_df(train_df, seed=seed)
    configs = [
        ("arch_b_multitask_resnet50_natural", "resnet50", train_df, "natural", build_multitask_resnet50),
        ("arch_b_multitask_resnet50_balanced", "resnet50", bal_train_df, "source_balanced", build_multitask_resnet50),
        ("arch_c_multitask_efficientnet_b0", "efficientnet", bal_train_df, "source_balanced", build_multitask_efficientnet_b0),
    ]
    for name, mode, tr_df, samp_name, builder in configs:
        t0 = time.perf_counter()
        ckpt_path = ckpt_dir / f"{name}.keras"
        hist_path = hist_dir / f"{name}.json"
        if resume and ckpt_path.exists() and hist_path.exists():
            m = tf.keras.models.load_model(ckpt_path)
            dur = 0.0
        else:
            m, _ = builder(num_species=len(species_list), num_diseases=len(disease_list), seed=seed)
            m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
            tr_ds = make_multitask_dataset(tr_df, repo_root=REPO_ROOT, batch_size=batch_size, mode=mode, training=True, seed=seed)
            va_ds = make_multitask_dataset(val_df, repo_root=REPO_ROOT, batch_size=batch_size, mode=mode, training=False, seed=seed)
            h = m.fit(
                tr_ds,
                validation_data=va_ds,
                epochs=epochs,
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
                    tf.keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True),
                    tf.keras.callbacks.CSVLogger(str(hist_dir / f"{name}.csv")),
                ],
                verbose=2,
            )
            dur = round(time.perf_counter() - t0, 1)
            hist_path.write_text(json.dumps({k: [float(v) for v in vs] for k, vs in h.history.items()}, indent=2))
        ev = _evaluate_multitask_on_val(m, val_df, mode, batch_size)
        rows.append({"model": name, "sampling": samp_name, "params": int(m.count_params()), "train_sec": dur, **ev})
        del m
        tf.keras.backend.clear_session()
        gc.collect()

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(V2_DIR / "reports" / "pilot_model_comparison.csv", index=False)
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_pilot(epochs=args.epochs, batch_size=args.batch_size, resume=args.resume)
