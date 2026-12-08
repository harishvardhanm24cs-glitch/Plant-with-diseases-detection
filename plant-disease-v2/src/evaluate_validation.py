"""Evaluate V1 ResNet50 baseline on eligible V2 validation split (splits/val.csv) only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_DIR = REPO_ROOT / "plant-disease"
V2_DIR = REPO_ROOT / "plant-disease-v2"

sys.path.insert(0, str(V2_DIR))
from src.taxonomy import PLANTVILLAGE_CLASS_MAP, UNKNOWN_ID  # noqa: E402


def evaluate_v1_on_v2_val(batch_size: int = 64) -> dict:
    val_df = pd.read_csv(V2_DIR / "splits" / "val.csv")
    v1_classes = json.loads((V1_DIR / "class_names.json").read_text(encoding="utf-8"))
    species_list = json.loads((V2_DIR / "species_classes.json").read_text(encoding="utf-8"))
    disease_list = json.loads((V2_DIR / "disease_classes.json").read_text(encoding="utf-8"))
    sp_to_id = {s: i for i, s in enumerate(species_list)}
    dis_to_id = {d: i for i, d in enumerate(disease_list)}

    # Map each V1 index -> canonical (species_id, disease_id)
    v1_idx_to_sp = np.array([sp_to_id[PLANTVILLAGE_CLASS_MAP[c][0]] for c in v1_classes], dtype=np.int32)
    v1_idx_to_dis = np.array([dis_to_id[PLANTVILLAGE_CLASS_MAP[c][1]] for c in v1_classes], dtype=np.int32)
    v1_supported_species = set(v1_idx_to_sp.tolist())

    model = tf.keras.models.load_model(V1_DIR / "models" / "plantdiseasemodel.h5", compile=False)

    paths = [str(REPO_ROOT / p) for p in val_df["image_path"]]
    ds = tf.data.Dataset.from_tensor_slices(paths)

    def _load(p):
        img = tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        img = tf.image.resize(img, (224, 224))
        img = tf.keras.applications.resnet50.preprocess_input(tf.cast(img, tf.float32))
        return img

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    probs = model.predict(ds, verbose=0)
    pred_v1 = np.argmax(probs, axis=1)
    pred_conf = np.max(probs, axis=1)
    pred_sp = v1_idx_to_sp[pred_v1]
    pred_dis = v1_idx_to_dis[pred_v1]

    y_sp = val_df["species_id"].to_numpy(dtype=np.int32)
    y_dis = val_df["disease_id"].to_numpy(dtype=np.int32)
    dis_mask = val_df["disease_supervision_mask"].to_numpy(dtype=np.int32) == 1
    in_v1_mask = np.isin(y_sp, list(v1_supported_species))

    def _sp_metrics(mask: np.ndarray) -> dict:
        if mask.sum() == 0:
            return {"count": 0}
        yt, yp = y_sp[mask], pred_sp[mask]
        labels = sorted(set(yt.tolist()))
        _, _, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
        return {
            "count": int(mask.sum()),
            "species_accuracy": round(float(accuracy_score(yt, yp)), 4),
            "species_macro_f1_present_classes": round(float(mf1), 4),
        }

    def _dis_metrics(mask: np.ndarray) -> dict:
        m = mask & dis_mask
        if m.sum() == 0:
            return {"count": 0}
        yt, yp = y_dis[m], pred_dis[m]
        labels = sorted(set(yt.tolist()))
        _, _, mf1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
        joint = float(np.mean((y_sp[m] == pred_sp[m]) & (yt == yp)))
        return {
            "count": int(m.sum()),
            "disease_accuracy": round(float(accuracy_score(yt, yp)), 4),
            "disease_macro_f1_present_classes": round(float(mf1), 4),
            "joint_species_disease_accuracy": round(joint, 4),
        }

    by_source = {}
    for src in sorted(val_df["source_dataset"].unique()):
        sm = (val_df["source_dataset"] == src).to_numpy()
        by_source[src] = {
            "species": _sp_metrics(sm),
            "disease": _dis_metrics(sm),
        }

    unsup_mask = ~in_v1_mask
    report = {
        "split": "splits/val.csv",
        "total_val_images": int(len(val_df)),
        "overall_species": _sp_metrics(np.ones(len(val_df), dtype=bool)),
        "v1_supported_species_subset": _sp_metrics(in_v1_mask),
        "new_v2_unsupported_species_subset": {
            **_sp_metrics(unsup_mask),
            "forced_conf_ge_0_70": int(np.sum(pred_conf[unsup_mask] >= 0.70)),
            "forced_conf_ge_0_90": int(np.sum(pred_conf[unsup_mask] >= 0.90)),
        },
        "species_only_images": _sp_metrics(~dis_mask),
        "disease_labelled_images": {**_sp_metrics(dis_mask), **_dis_metrics(dis_mask)},
        "by_source": by_source,
    }
    out_path = V2_DIR / "reports" / "v1_validation_baseline.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    evaluate_v1_on_v2_val()
