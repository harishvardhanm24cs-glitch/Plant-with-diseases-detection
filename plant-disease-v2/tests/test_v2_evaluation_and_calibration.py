"""Phase 10F automated tests: calibration, OOD rejection, compatibility, denominators, isolation, and checksums."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from src.compatibility import CompatibilityResolver
from src.data_pipeline import preprocess_for_backbone
from src.models.multitask_efficientnet import build_multitask_efficientnet_b0  # noqa: F401
from src.uncertainty import (
    apply_rejection_thresholds,
    apply_temperature_scaling,
    compute_energy_score,
    compute_ood_detection_metrics,
)

V2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_DIR.parent


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_frozen_config_and_calibration_math():
    frozen = json.loads((V2_DIR / "frozen_evaluation_config.json").read_text(encoding="utf-8"))
    ckpt = REPO_ROOT / frozen["model_path"]
    assert ckpt.exists()
    assert _sha256(ckpt) == frozen["model_sha256"]

    logits = np.array([[4.0, 1.0, 0.0], [1.2, 1.0, 0.8]])
    p_cal = apply_temperature_scaling(logits, temperature=frozen["calibration"]["temperature_species"], is_logits=True)
    assert np.allclose(p_cal.sum(axis=1), 1.0)
    assert p_cal[0, 0] < apply_temperature_scaling(logits, temperature=1.0, is_logits=True)[0, 0]

    e = compute_energy_score(logits, temperature=1.3056)
    assert e[0] > e[1]
    ood_m = compute_ood_detection_metrics(np.array([5.0, 4.5]), np.array([1.0, 0.5]))
    assert ood_m["auroc"] == 1.0


def test_trained_checkpoint_ood_and_compatibility_integration():
    frozen = json.loads((V2_DIR / "frozen_evaluation_config.json").read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(REPO_ROOT / frozen["model_path"], compile=False)
    resolver = CompatibilityResolver(V2_DIR)

    # Real ID image (Tomato) vs real OOD non-plant image
    test_df = pd.read_csv(V2_DIR / "splits" / "test.csv")
    ood_df = pd.read_csv(V2_DIR / "splits" / "ood_test.csv")
    id_path = REPO_ROOT / test_df[test_df["disease_supervision_mask"] == 1].iloc[0]["image_path"]
    ood_path = REPO_ROOT / ood_df[ood_df["ood_type"] == "non_plant_object"].iloc[0]["image_path"]

    batch = []
    for p in (id_path, ood_path):
        img = tf.image.decode_image(tf.io.read_file(str(p)), channels=3, expand_animations=False)
        img = tf.image.resize(img, (224, 224))
        batch.append(preprocess_for_backbone(img, "efficientnet"))
    x = tf.stack(batch, axis=0)
    out1 = model(x, training=False)
    out2 = model(x, training=False)
    assert np.allclose(out1["species"].numpy(), out2["species"].numpy(), atol=1e-6)

    sp_cal = apply_temperature_scaling(out1["species"].numpy(), frozen["calibration"]["temperature_species"], is_logits=False)
    acc = apply_rejection_thresholds(
        sp_cal,
        conf_threshold=frozen["calibration"]["species_conf_threshold"],
        margin_threshold=frozen["calibration"]["species_margin_threshold"],
    )
    assert bool(acc[0]) is True

    # Species-only crop must never emit a disease prediction
    almond_sp = np.zeros(40, dtype=np.float32)
    almond_sp[resolver.species_classes.index("Almond")] = 0.99
    res = resolver.resolve_prediction(almond_sp, out1["disease"][0].numpy())
    assert res["disease_supported"] is False and res["disease"] is None


def test_ood_disjointness_and_evaluation_denominators():
    manifest = pd.read_csv(V2_DIR / "data" / "unified_manifest.csv")
    ood_cal = pd.read_csv(V2_DIR / "splits" / "ood_calibration.csv")
    ood_test = pd.read_csv(V2_DIR / "splits" / "ood_test.csv")

    assert len(set(ood_cal["sha256"]) & set(ood_test["sha256"])) == 0
    assert len(set(ood_cal["subtype"]) & set(ood_test["subtype"])) == 0
    assert len((set(ood_cal["sha256"]) | set(ood_test["sha256"])) & set(manifest["sha256"])) == 0

    final_m = json.loads((V2_DIR / "reports" / "v2_final_test_metrics.json").read_text(encoding="utf-8"))
    assert final_m["v2"]["test"]["species_metrics"]["count"] == 7982
    assert final_m["v2"]["test"]["disease_metrics_masked"]["count"] == 5758
    assert final_m["v2"]["protected_v1_test"]["species_metrics"]["count"] == 8145
    assert final_m["v2"]["protected_plantdoc_test"]["species_metrics"]["count"] == 236


def test_corrupted_file_handling_and_v1_checksums():
    try:
        tf.image.decode_image(tf.constant(b"not-an-image"), channels=3)
        raised = False
    except Exception:
        raised = True
    assert raised is True

    v1_base = json.loads((V2_DIR / "reports" / "v1_checksums_baseline.json").read_text(encoding="utf-8"))
    for rel_path, meta in v1_base.items():
        assert _sha256(REPO_ROOT / rel_path) == meta["sha256"]
