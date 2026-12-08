"""Phase 10G automated tests: V2 inference, guards, Grad-CAM, Streamlit AppTest, and checksums."""

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.inference_v2 import InvalidImageError, run_v2_inference, validate_and_load_image
from src.model_loader import load_v2_bundle

V2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_DIR.parent


@pytest.fixture(scope="module")
def bundle():
    return load_v2_bundle(V2_DIR)


def test_validate_image_guards():
    with pytest.raises(InvalidImageError):
        validate_and_load_image(b"", "empty.jpg")
    with pytest.raises(InvalidImageError):
        validate_and_load_image(b"not-an-image", "bad.jpg")
    with pytest.raises(InvalidImageError):
        validate_and_load_image(b"1234", "doc.pdf")

    # Oversized dimension guard (mocked via valid small PNG? Test normal valid RGB PNG passes)
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(34, 139, 34)).save(buf, format="PNG")
    rgb, sha = validate_and_load_image(buf.getvalue(), "leaf.png")
    assert rgb.mode == "RGB" and rgb.size == (64, 64) and len(sha) == 64


def test_real_trained_inference_supported_species_only_and_ood(bundle):
    test_df = pd.read_csv(V2_DIR / "splits" / "test.csv")
    ood_df = pd.read_csv(V2_DIR / "splits" / "ood_test.csv")

    # 1. Supported diseased Tomato leaf
    tom_row = test_df[(test_df["species_name"] == "Tomato") & (test_df["disease_supervision_mask"] == 1) & (test_df["health_status"] == "diseased")].iloc[0]
    rgb_tom, h_tom = validate_and_load_image((REPO_ROOT / tom_row["image_path"]).read_bytes(), "tomato.jpg")
    res_tom = run_v2_inference(bundle, rgb_tom, h_tom, enable_disease=True, enable_gradcam=True)
    assert res_tom["image_sha256"] == h_tom
    assert res_tom["species"] == "Tomato"
    assert res_tom["disease_supported"] is True
    assert res_tom["gradcam_species"] is not None and res_tom["gradcam_species"].shape == (224, 224, 3)

    # 2. Supported healthy leaf
    hl_row = test_df[(test_df["disease_supervision_mask"] == 1) & (test_df["health_status"] == "healthy")].iloc[0]
    rgb_hl, h_hl = validate_and_load_image((REPO_ROOT / hl_row["image_path"]).read_bytes(), "healthy.jpg")
    res_hl = run_v2_inference(bundle, rgb_hl, h_hl, enable_disease=True, enable_gradcam=False)
    assert res_hl["species"] == hl_row["species_name"]
    assert res_hl["disease_supported"] is True
    assert res_hl["gradcam_species"] is None

    # 3. Species-only crop (Mango / Coconut): disease must be unavailable
    for sp_only in ("Mango", "Coconut"):
        row = test_df[test_df["species_name"] == sp_only].iloc[0]
        rgb, h = validate_and_load_image((REPO_ROOT / row["image_path"]).read_bytes(), f"{sp_only}.jpg")
        res = run_v2_inference(bundle, rgb, h, enable_disease=True, enable_gradcam=True)
        if res["status"] != "UNCERTAIN_SPECIES":
            assert res["disease"] is None
            assert res["gradcam_disease"] is None
        if res["status"] == "SPECIES_ONLY_NO_DISEASE_SUPPORT":
            assert "Disease assessment is unavailable" in res["message"]

    # 4. Non-plant OOD object & Seed & Unknown tulip (verify valid structured response without crash)
    for ot in ("non_plant_object", "agricultural_seed", "unknown_plant_species"):
        sub = ood_df[ood_df["ood_type"] == ot]
        if ot == "unknown_plant_species":
            sub = sub[sub["subtype"] == "flower_tulips"]
        row = sub.iloc[0]
        rgb, h = validate_and_load_image((REPO_ROOT / row["image_path"]).read_bytes(), f"{ot}.jpg")
        res = run_v2_inference(bundle, rgb, h, enable_disease=True, enable_gradcam=False)
        assert res["image_sha256"] == h
        assert res["status"] in {"UNCERTAIN_SPECIES", "SPECIES_ONLY_NO_DISEASE_SUPPORT", "ACCEPTED_COMPATIBLE", "UNCERTAIN_DISEASE", "INCOMPATIBLE_DISEASE"}


def test_streamlit_apptest_navigation():
    at = AppTest.from_file(str(V2_DIR / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    # Navigate across all 5 sections
    for label in ["Leaf Disease Analysis", "Model Performance", "Supported Plants and Diseases", "About and Limitations", "Plant Identification"]:
        at.sidebar.radio[0].set_value(label).run()
        assert not at.exception


def test_v1_and_v2_checksums_preserved():
    v1_base = json.loads((V2_DIR / "reports" / "v1_checksums_baseline.json").read_text(encoding="utf-8"))
    for rel_path, meta in v1_base.items():
        assert hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest() == meta["sha256"]

    frozen = json.loads((V2_DIR / "frozen_evaluation_config.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((REPO_ROOT / frozen["model_path"]).read_bytes()).hexdigest() == frozen["model_sha256"]
