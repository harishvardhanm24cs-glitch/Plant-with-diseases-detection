"""Reusable inference pipeline for PlantHealth AI (`models/plantdiseasemodel.h5`).

Input/Output Contract:
- Input: JPG/JPEG/PNG image (path, raw bytes, or PIL.Image.Image), any mode (RGB, L, RGBA).
- Preprocessing: Resize to 224x224 RGB float32 in [0, 255]; then apply model-matched
  preprocessing ('resnet50' -> resnet50.preprocess_input; 'custom_cnn' -> / 255.0).
- Output: dict with 'raw_class', 'plant', 'disease', 'is_healthy', 'confidence', 'top_3',
  and 'preprocessing_mode'.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
from PIL import Image, UnidentifiedImageError
import tensorflow as tf

from src.data_pipeline import IMAGE_SIZE, VALID_EXTENSIONS, preprocess_batch


def parse_class_label(raw_label: str) -> tuple[str, str, bool]:
    """Parse PlantVillage 'Plant___Disease' label into (plant, disease, is_healthy)."""
    if "___" in raw_label:
        plant_raw, disease_raw = raw_label.split("___", 1)
    else:
        plant_raw, disease_raw = raw_label, "Unknown"
    plant = plant_raw.replace("_", " ").strip()
    disease = disease_raw.replace("_", " ").strip()
    is_healthy = disease.lower() == "healthy"
    return plant, disease, is_healthy


def infer_preprocessing_mode(
    model: tf.keras.Model,
    summary_path: Path | None = None,
) -> Literal["custom_cnn", "resnet50"]:
    """Determine exact training preprocessing from model input name or evaluation summary."""
    if summary_path is not None and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        sel = summary.get("selected_model")
        if sel in ("custom_cnn", "resnet50"):
            return sel

    input_name = model.inputs[0].name.lower()
    if "resnet" in input_name:
        return "resnet50"
    if "rgb_0_1" in input_name:
        return "custom_cnn"
    return "resnet50"


def load_plant_artifacts(
    model_path: Path,
    class_names_path: Path,
    summary_path: Path | None = None,
) -> tuple[tf.keras.Model, list[str], Literal["custom_cnn", "resnet50"]]:
    """Load trained H5 model and 38-class mapping; raise FileNotFoundError if missing."""
    if not model_path.exists() or model_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"Trained model artifact not found or empty at '{model_path}'. "
            "Run GPU training (`src.train_cnn` and `src.train_resnet50`) and `src.evaluate_models` first."
        )
    if not class_names_path.exists():
        raise FileNotFoundError(f"Class mapping not found at '{class_names_path}'.")

    class_names = json.loads(class_names_path.read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(model_path, compile=False)
    if model.output_shape != (None, len(class_names)):
        raise ValueError(
            f"Model output shape {model.output_shape} does not match {len(class_names)} classes."
        )
    mode = infer_preprocessing_mode(model, summary_path=summary_path)
    return model, class_names, mode


def load_image_from_source(source: Path | str | bytes | BinaryIO | Image.Image, filename: str | None = None) -> np.ndarray:
    """Validate and convert an image source (RGB, L, RGBA) into (224, 224, 3) float32 [0, 255]."""
    if filename is not None:
        ext = Path(filename).suffix.lower()
        if ext and ext not in VALID_EXTENSIONS:
            raise ValueError(f"Unsupported file extension '{ext}'. Allowed: JPG, JPEG, PNG.")

    try:
        if isinstance(source, Image.Image):
            im = source
        elif isinstance(source, (str, Path)):
            p = Path(source)
            if p.suffix.lower() not in VALID_EXTENSIONS:
                raise ValueError(f"Unsupported file extension '{p.suffix}'. Allowed: JPG, JPEG, PNG.")
            im = Image.open(p)
        elif isinstance(source, bytes):
            im = Image.open(io.BytesIO(source))
        else:
            im = Image.open(source)

        rgb = im.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image input: {exc}") from exc


def predict_plant_disease(
    model: tf.keras.Model,
    class_names: list[str],
    mode: Literal["custom_cnn", "resnet50"],
    image_0_255: np.ndarray,
) -> dict:
    """Run genuine model inference on a single (224, 224, 3) [0, 255] image."""
    batch = np.expand_dims(image_0_255, axis=0)
    proc = preprocess_batch(batch, mode)
    probs = model.predict(proc, verbose=0)[0]

    top_indices = np.argsort(probs)[::-1][:3]
    best_idx = int(top_indices[0])
    raw_class = class_names[best_idx]
    plant, disease, is_healthy = parse_class_label(raw_class)

    return {
        "raw_class": raw_class,
        "plant": plant,
        "disease": disease,
        "is_healthy": is_healthy,
        "confidence": float(probs[best_idx]),
        "preprocessing_mode": mode,
        "top_3": [
            {"class": class_names[int(i)], "confidence": float(probs[int(i)])}
            for i in top_indices
        ],
    }
