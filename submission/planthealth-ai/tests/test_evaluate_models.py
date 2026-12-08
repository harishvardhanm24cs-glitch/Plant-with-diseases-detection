"""Tests for PlantHealth AI evaluation metrics, H5 export/fresh-process reload, and PDF generation."""

from pathlib import Path
import numpy as np
import tensorflow as tf

from src.evaluate_models import export_and_verify_h5_reload, generate_evaluation_pdf


def test_h5_export_fresh_process_reload_and_pdf(tmp_path: Path):
    # Lightweight 38-class model to verify H5 export + fresh-process reload + PDF generation
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
    outputs = tf.keras.layers.Dense(38, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    sample = np.random.uniform(0.0, 1.0, size=(2, 224, 224, 3)).astype(np.float32)
    h5_path = tmp_path / "plantdiseasemodel.h5"
    info = export_and_verify_h5_reload(model, h5_path, sample, num_classes=38)

    assert "RELOAD_OK" in info["fresh_process_output"]
    assert h5_path.exists() and h5_path.stat().st_size > 0

    pdf_path = tmp_path / "Evaluation_Report.pdf"
    summary = {
        "test_count": 8145,
        "num_classes": 38,
        "selected_model": "smoke_test",
        "custom_cnn": {"accuracy": 0.0},
        "resnet50": {"accuracy": 0.0},
        "h5_verification": info,
    }
    generate_evaluation_pdf(summary, pdf_path, [])
    assert pdf_path.exists() and pdf_path.stat().st_size > 500
