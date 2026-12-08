"""Tests for PlantHealth AI inference pipeline, edge cases, and Streamlit app."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import tensorflow as tf

from src.inference import (
    infer_preprocessing_mode,
    load_image_from_source,
    load_plant_artifacts,
    parse_class_label,
    predict_plant_disease,
)


def test_parse_class_label_and_missing_model(tmp_path: Path):
    assert parse_class_label("Apple___Apple_scab") == ("Apple", "Apple scab", False)
    assert parse_class_label("Blueberry___healthy") == ("Blueberry", "healthy", True)

    with pytest.raises(FileNotFoundError):
        load_plant_artifacts(tmp_path / "missing.h5", Path("class_names.json"))


def test_load_image_modes_and_corrupted_inputs(tmp_path: Path):
    # RGB, Grayscale (L), and RGBA must all convert cleanly to (224, 224, 3)
    for mode in ("RGB", "L", "RGBA"):
        im = Image.new(mode, (300, 200), color=128)
        arr = load_image_from_source(im)
        assert arr.shape == (224, 224, 3)
        assert arr.dtype == np.float32

    # Corrupted bytes & unsupported extension must raise ValueError
    with pytest.raises(ValueError):
        load_image_from_source(b"corrupted-not-an-image", filename="bad.jpg")
    with pytest.raises(ValueError):
        load_image_from_source(Image.new("RGB", (50, 50)), filename="bad.gif")


def test_inference_on_real_held_out_images_and_preprocessing_parity(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    class_names = json.loads((root / "class_names.json").read_text(encoding="utf-8"))
    test_df = pd.read_csv(root / "splits" / "test.csv").head(3)
    data_dir = root / "data" / "plantvillage dataset" / "color"

    # Build lightweight H5 with ResNet50-named input to verify full H5 load -> preprocessing -> 38-class output
    inputs = tf.keras.Input(shape=(224, 224, 3), name="resnet50_preprocessed")
    x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    tmp_model = tf.keras.Model(inputs, outputs)
    h5_path = tmp_path / "plantdiseasemodel.h5"
    tmp_model.save(h5_path)

    loaded_model, loaded_classes, mode = load_plant_artifacts(h5_path, root / "class_names.json")
    assert mode == "resnet50"
    assert loaded_classes == class_names

    # Verify custom_cnn input name detection
    cnn_in = tf.keras.Input(shape=(224, 224, 3), name="rgb_0_1")
    cnn_m = tf.keras.Model(cnn_in, tf.keras.layers.Dense(38, activation="softmax")(tf.keras.layers.GlobalAveragePooling2D()(cnn_in)))
    assert infer_preprocessing_mode(cnn_m) == "custom_cnn"

    for _, row in test_df.iterrows():
        img_arr = load_image_from_source(data_dir / row["rel_path"])
        res = predict_plant_disease(loaded_model, loaded_classes, mode, img_arr)
        assert res["raw_class"] in class_names
        assert 0.0 <= res["confidence"] <= 1.0
        assert len(res["top_3"]) == 3


def test_streamlit_app_renders_cleanly_with_real_model():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)
    assert not at.exception
    assert len(at.error) == 0
    assert any("PlantHealth AI" in t.value for t in at.title)
    assert at.session_state["prediction_result"] is None
    assert at.session_state["uploader_key"] == 0
    assert any(b.label == "Analyze Leaf" and b.disabled for b in at.button)
    assert any(b.label == "Reset" and b.disabled for b in at.button)

    # Simulate populated prediction state and verify Reset callback clears it
    at.session_state["prediction_result"] = {
        "plant": "Tomato",
        "disease": "healthy",
        "is_healthy": True,
        "confidence": 0.99,
        "top_3": [{"class": "Tomato___healthy", "confidence": 0.99}],
    }
    at.run(timeout=30)
    assert not at.exception
    reset_btn = [b for b in at.button if b.label == "Reset"][0]
    assert not reset_btn.disabled
    reset_btn.click().run(timeout=30)
    assert not at.exception
    assert at.session_state["prediction_result"] is None
    assert at.session_state["uploader_key"] == 1


def test_real_h5_healthy_and_diseased_predictions():
    root = Path(__file__).resolve().parents[1]
    model, class_names, mode = load_plant_artifacts(
        root / "models" / "plantdiseasemodel.h5",
        root / "class_names.json",
        root / "reports" / "final_evaluation_summary.json",
    )
    test_df = pd.read_csv(root / "splits" / "test.csv")
    data_dir = root / "data" / "plantvillage dataset" / "color"

    healthy_row = test_df[test_df["label"].str.endswith("___healthy")].iloc[0]
    diseased_row = test_df[~test_df["label"].str.endswith("___healthy")].iloc[0]

    for row, expected_healthy in [(healthy_row, True), (diseased_row, False)]:
        arr = load_image_from_source(data_dir / row["rel_path"])
        res = predict_plant_disease(model, class_names, mode, arr)
        assert res["raw_class"] == row["label"]
        assert res["is_healthy"] is expected_healthy
        assert 0.0 <= res["confidence"] <= 1.0
        assert abs(res["confidence"] - res["top_3"][0]["confidence"]) < 1e-6
