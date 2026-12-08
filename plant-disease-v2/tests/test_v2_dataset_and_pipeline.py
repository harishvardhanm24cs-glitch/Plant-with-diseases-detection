"""Automated verification tests for Phase 10C unified V2 dataset and pipeline."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.audit_dataset import _audit_single_image
from src.data_pipeline import make_multitask_dataset, preprocess_for_backbone
from src.taxonomy import UNKNOWN_ID, UNKNOWN_LABEL

V2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_DIR.parent


def test_taxonomy_aliases_and_compatibility():
    species = json.loads((V2_DIR / "species_classes.json").read_text(encoding="utf-8"))
    diseases = json.loads((V2_DIR / "disease_classes.json").read_text(encoding="utf-8"))
    aliases = json.loads((V2_DIR / "species_aliases.json").read_text(encoding="utf-8"))
    compat = json.loads((V2_DIR / "species_disease_compatibility.json").read_text(encoding="utf-8"))

    assert len(species) == len(set(species)) == 40
    assert len(diseases) == len(set(diseases)) == 21
    assert diseases[0] == "healthy"
    assert aliases["jagung"] == "Maize"
    assert aliases["delima"] == "Pomegranate"
    assert aliases["sawi"] == "Mustard Greens"
    assert aliases["soyabean"] == "Soybean"
    assert compat["Mango"] == []
    assert "Apple scab" in compat["Apple"]


def test_corrupted_image_rejected(tmp_path: Path):
    bad = tmp_path / "corrupted.jpg"
    bad.write_bytes(b"not-an-image")
    rec, err = _audit_single_image(bad, "test", "x", "train", "Apple", UNKNOWN_LABEL, UNKNOWN_LABEL, "leaf", "CC0")
    assert rec is None
    assert err is not None and "corrupted_or_unreadable" in err["reason"]


def test_manifest_splits_leakage_and_masks():
    manifest = pd.read_csv(V2_DIR / "data" / "unified_manifest.csv")
    assert not manifest["image_path"].str.contains(":", regex=False).any()
    assert not manifest["image_path"].str.contains("\\\\", regex=False).any()

    # Species-only images must have disease_id == -1 and disease_supervision_mask == 0
    user_rows = manifest[manifest["source_dataset"] == "user_30_species"]
    assert (user_rows["disease_id"] == UNKNOWN_ID).all()
    assert (user_rows["disease_supervision_mask"] == 0).all()
    assert (user_rows["health_supervision_mask"] == 0).all()

    # Zero duplicate_group_id overlap between train and any protected/val/test split
    train_gids = set(manifest.loc[manifest["final_split"] == "train", "duplicate_group_id"])
    for sp in ["val", "test", "protected_v1_val", "protected_v1_test", "protected_plantdoc_test", "protected_regression_eval"]:
        sp_gids = set(manifest.loc[manifest["final_split"] == sp, "duplicate_group_id"])
        assert len(train_gids & sp_gids) == 0, f"Duplicate group leak in {sp}"

    # Verify V1 protected test.csv count matches
    v1_test = pd.read_csv(REPO_ROOT / "plant-disease" / "splits" / "test.csv")
    prot_v1_test = pd.read_csv(V2_DIR / "splits" / "protected_v1_test.csv")
    assert len(prot_v1_test) == len(v1_test)


def test_multitask_pipeline_shapes_and_zero_disease_loss():
    train_df = pd.read_csv(V2_DIR / "splits" / "train.csv")
    user_sample = train_df[train_df["source_dataset"] == "user_30_species"].head(4)
    pv_sample = train_df[train_df["source_dataset"] == "plantvillage"].head(4)
    mix_df = pd.concat([user_sample, pv_sample], ignore_index=True)

    ds = make_multitask_dataset(mix_df, repo_root=REPO_ROOT, batch_size=8, training=False)
    imgs, targets, weights = next(iter(ds))
    assert imgs.shape == (8, 224, 224, 3)
    assert targets["species"].shape == (8,)
    assert targets["disease"].shape == (8,)
    assert np.all(weights["disease"].numpy()[:4] == 0.0)
    assert np.all(weights["disease"].numpy()[4:] == 1.0)

    # Verify masked SparseCategoricalCrossentropy produces 0 loss for species-only rows
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False, reduction="none")
    logits = tf.ones((8, 21), dtype=tf.float32) / 21.0
    per_ex = loss_fn(targets["disease"], logits) * weights["disease"]
    assert float(tf.reduce_sum(per_ex[:4])) == 0.0
    assert float(tf.reduce_sum(per_ex[4:])) > 0.0

    # Verify preprocessing parity
    raw = tf.zeros((1, 224, 224, 3), dtype=tf.float32)
    assert np.allclose(
        preprocess_for_backbone(raw, "resnet50").numpy(),
        tf.keras.applications.resnet50.preprocess_input(raw.numpy().copy()),
    )


def test_v1_checksums_unchanged():
    baseline = json.loads((V2_DIR / "reports" / "v1_checksums_baseline.json").read_text(encoding="utf-8"))
    for rel_path, meta in baseline.items():
        p = REPO_ROOT / rel_path
        assert p.exists()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"]
