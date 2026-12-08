"""Automated verification tests for Phase 10D V2 architectures, masked loss, gradients, and compatibility."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.compatibility import CompatibilityResolver
from src.data_pipeline import preprocess_for_backbone
from src.losses import compute_masked_ce_loss
from src.metrics import compute_masked_classification_metrics
from src.models.combined_classifier import build_combined_resnet50, marginalize_combined_probs
from src.models.multitask_efficientnet import build_multitask_efficientnet_b0
from src.models.multitask_resnet50 import build_multitask_resnet50
from src.uncertainty import apply_rejection_thresholds, compute_uncertainty_signals

V2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_DIR.parent


def test_model_input_output_dimensions():
    comb, _ = build_combined_resnet50(num_combined_classes=38, weights=None)
    assert comb.input_shape == (None, 224, 224, 3)
    assert comb.output_shape == (None, 38)

    mt_res, _ = build_multitask_resnet50(num_species=40, num_diseases=21, weights=None)
    out = mt_res(tf.zeros((2, 224, 224, 3)), training=False)
    assert out["species"].shape == (2, 40)
    assert out["disease"].shape == (2, 21)

    mt_eff, _ = build_multitask_efficientnet_b0(num_species=40, num_diseases=21, weights=None)
    out_e = mt_eff(tf.zeros((2, 224, 224, 3)), training=False)
    assert out_e["species"].shape == (2, 40)
    assert out_e["disease"].shape == (2, 21)


def test_masked_loss_exact_normalization_and_all_masked_batch():
    y_true = tf.constant([-1, -1, 0, 2], dtype=tf.int32)
    y_pred = tf.constant(
        [
            [0.1, 0.2, 0.7],
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.2, 0.7],
        ],
        dtype=tf.float32,
    )
    mask = tf.constant([0.0, 0.0, 1.0, 1.0], dtype=tf.float32)
    loss_mixed = float(compute_masked_ce_loss(y_true, y_pred, mask))
    loss_only_supervised = float(compute_masked_ce_loss(y_true[2:], y_pred[2:], mask[2:]))
    assert np.isclose(loss_mixed, loss_only_supervised, atol=1e-6)

    # All-masked batch must return 0.0 and never NaN
    zero_mask = tf.zeros((4,), dtype=tf.float32)
    loss_zero = compute_masked_ce_loss(y_true, y_pred, zero_mask)
    assert not np.isnan(float(loss_zero))
    assert float(loss_zero) == 0.0


def test_zero_disease_gradients_from_species_only_samples():
    model, _ = build_multitask_resnet50(num_species=40, num_diseases=21, weights=None)
    x = tf.random.normal((4, 224, 224, 3))
    y_sp = tf.constant([1, 2, 3, 4], dtype=tf.int32)
    y_dis = tf.constant([-1, -1, -1, -1], dtype=tf.int32)
    sw_dis = tf.zeros((4,), dtype=tf.float32)

    disease_head_vars = (
        model.get_layer("disease_dense").trainable_variables
        + model.get_layer("disease").trainable_variables
    )
    assert len(disease_head_vars) > 0

    with tf.GradientTape() as tape:
        preds = model(x, training=True)
        dis_loss = compute_masked_ce_loss(y_dis, preds["disease"], sw_dis)
        sp_loss = compute_masked_ce_loss(y_sp, preds["species"], tf.ones((4,), dtype=tf.float32))
        total = sp_loss + dis_loss

    grads = tape.gradient(total, disease_head_vars)
    for g in grads:
        assert g is None or float(tf.reduce_max(tf.abs(g))) == 0.0


def test_masked_metrics_and_compatibility_layer():
    yt = np.array([0, 1, 2, -1, -1])
    yp = np.array([0, 1, 0, 2, 2])
    mask = np.array([1, 1, 1, 0, 0])
    m = compute_masked_classification_metrics(yt, yp, mask)
    assert m["count"] == 3
    assert np.isclose(m["accuracy"], 2 / 3, atol=1e-4)

    resolver = CompatibilityResolver(V2_DIR)
    # Species-only crop (Mango) must never receive a disease or healthy label
    sp_probs = np.zeros(len(resolver.species_classes))
    sp_probs[resolver.species_classes.index("Mango")] = 0.95
    dis_probs = np.zeros(len(resolver.disease_classes))
    dis_probs[0] = 0.99  # healthy
    res = resolver.resolve_prediction(sp_probs, dis_probs)
    assert res["status"] == "SPECIES_ONLY_NO_DISEASE_SUPPORT"
    assert res["disease_supported"] is False
    assert res["health_status"] == "UNKNOWN"

    # Incompatible disease (Apple + Tomato mosaic virus) must abstain
    sp_probs2 = np.zeros(len(resolver.species_classes))
    sp_probs2[resolver.species_classes.index("Apple")] = 0.95
    dis_probs2 = np.zeros(len(resolver.disease_classes))
    dis_probs2[resolver.disease_classes.index("Tomato mosaic virus")] = 0.90
    res2 = resolver.resolve_prediction(sp_probs2, dis_probs2)
    assert res2["status"] == "INCOMPATIBLE_SPECIES_DISEASE"
    assert res2["is_compatible"] is False


def test_preprocessing_uncertainty_and_checkpoint_reload(tmp_path: Path):
    raw = tf.ones((2, 224, 224, 3), dtype=tf.float32) * 128.0
    eff = preprocess_for_backbone(raw, "efficientnet")
    assert float(tf.reduce_min(eff)) >= 0.0

    probs = np.array([[0.90, 0.05, 0.05], [0.40, 0.35, 0.25]])
    sig = compute_uncertainty_signals(probs)
    assert sig["entropy"][1] > sig["entropy"][0]
    acc = apply_rejection_thresholds(probs, conf_threshold=0.50, margin_threshold=0.10)
    assert acc.tolist() == [True, False]

    mt_res, _ = build_multitask_resnet50(num_species=40, num_diseases=21, weights=None)
    ckpt = tmp_path / "mt_test.keras"
    mt_res.save(ckpt)
    reloaded = tf.keras.models.load_model(ckpt, compile=False)
    p1 = mt_res(raw, training=False)
    p2 = reloaded(raw, training=False)
    assert np.allclose(p1["species"].numpy(), p2["species"].numpy(), atol=1e-5)
    assert np.allclose(p1["disease"].numpy(), p2["disease"].numpy(), atol=1e-5)

    # Verify combined marginalization sums to 1
    comb = np.array([[0.6, 0.4]])
    sp_p, dis_p = marginalize_combined_probs(comb, np.array([0, 1]), np.array([0, 2]), 3, 4)
    assert np.isclose(sp_p.sum(), 1.0) and np.isclose(dis_p.sum(), 1.0)


def test_trained_v2_checkpoint_reload_and_inference():
    ckpt = V2_DIR / "models" / "planthealth_v2_best.keras"
    assert ckpt.exists(), "Trained planthealth_v2_best.keras checkpoint missing"
    model = tf.keras.models.load_model(ckpt, compile=False)

    val_df = pd.read_csv(V2_DIR / "splits" / "val.csv")
    # Pick 1 disease-labelled sample (Tomato) and 1 species-only sample (Almond)
    dis_row = val_df[val_df["disease_supervision_mask"] == 1].iloc[0]
    sp_only_row = val_df[val_df["disease_supervision_mask"] == 0].iloc[0]

    imgs = []
    for row in (dis_row, sp_only_row):
        raw = tf.io.read_file(str(REPO_ROOT / row["image_path"]))
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, (224, 224))
        imgs.append(preprocess_for_backbone(img, "efficientnet"))
    batch = tf.stack(imgs, axis=0)

    out1 = model(batch, training=False)
    out2 = model(batch, training=False)
    assert out1["species"].shape == (2, 40)
    assert out1["disease"].shape == (2, 21)
    assert np.allclose(out1["species"].numpy(), out2["species"].numpy(), atol=1e-6)
    assert np.allclose(out1["disease"].numpy(), out2["disease"].numpy(), atol=1e-6)

    resolver = CompatibilityResolver(V2_DIR)
    # Species-only crops must not invent disease diagnoses
    almond_idx = resolver.species_classes.index("Almond")
    fake_almond_sp = np.zeros(40, dtype=np.float32)
    fake_almond_sp[almond_idx] = 0.99
    res = resolver.resolve_prediction(fake_almond_sp, out1["disease"][1].numpy())
    assert res["disease_supported"] is False
    assert res["disease"] is None


def test_v1_checksums_preserved():
    baseline = json.loads((V2_DIR / "reports" / "v1_checksums_baseline.json").read_text(encoding="utf-8"))
    for rel_path, meta in baseline.items():
        p = REPO_ROOT / rel_path
        assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"]
