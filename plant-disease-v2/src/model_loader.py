"""Cached model & metadata loader for PlantHealth AI V2 (with checksum verification)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tensorflow as tf

from src.compatibility import CompatibilityResolver
from src.models.multitask_efficientnet import build_multitask_efficientnet_b0  # noqa: F401
from src.taxonomy import PLANTVILLAGE_CLASS_MAP

V2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_DIR.parent


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class V2Bundle:
    model: tf.keras.Model
    feat_model: tf.keras.Model
    grad_model: tf.keras.Model
    sp_weights: tuple[Any, Any]
    dis_weights: tuple[Any, Any]
    species_classes: list[str]
    disease_classes: list[str]
    taxonomy: dict[str, dict[str, str]]
    compatibility: dict[str, list[str]]
    resolver: CompatibilityResolver
    calibration: dict[str, Any]
    frozen_config: dict[str, Any]
    model_sha256: str


def load_v2_bundle(v2_dir: Path = V2_DIR) -> V2Bundle:
    """Load frozen V2 model, calibration, taxonomy, and compatibility with SHA-256 verification."""
    frozen = json.loads((v2_dir / "frozen_evaluation_config.json").read_text(encoding="utf-8"))
    cal = json.loads((v2_dir / "calibration_config.json").read_text(encoding="utf-8"))
    ckpt = v2_dir / "models" / Path(frozen["model_path"]).name
    if not ckpt.exists():
        ckpt = v2_dir.parent / frozen["model_path"]
    if not ckpt.exists():
        raise FileNotFoundError(f"V2 model checkpoint not found: {ckpt}")
    actual_sha = compute_sha256(ckpt)
    if actual_sha != frozen["model_sha256"]:
        raise RuntimeError(f"V2 model checksum mismatch: expected {frozen['model_sha256']}, got {actual_sha}")

    model = tf.keras.models.load_model(ckpt, compile=False)
    feat_model = tf.keras.Model(
        inputs=model.input,
        outputs={
            "species_feat": model.get_layer("species_drop").output,
            "disease_feat": model.get_layer("disease_drop").output,
        },
    )
    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[
            model.get_layer("top_activation").output,
            model.output["species"],
            model.output["disease"],
        ],
    )
    sp_w, sp_b = model.get_layer("species").get_weights()
    dis_w, dis_b = model.get_layer("disease").get_weights()

    species_classes = json.loads((v2_dir / "species_classes.json").read_text(encoding="utf-8"))
    disease_classes = json.loads((v2_dir / "disease_classes.json").read_text(encoding="utf-8"))
    taxonomy = json.loads((v2_dir / "taxonomy.json").read_text(encoding="utf-8"))
    compatibility = json.loads((v2_dir / "species_disease_compatibility.json").read_text(encoding="utf-8"))
    resolver = CompatibilityResolver(v2_dir)

    return V2Bundle(
        model=model,
        feat_model=feat_model,
        grad_model=grad_model,
        sp_weights=(sp_w, sp_b),
        dis_weights=(dis_w, dis_b),
        species_classes=species_classes,
        disease_classes=disease_classes,
        taxonomy=taxonomy,
        compatibility=compatibility,
        resolver=resolver,
        calibration=cal,
        frozen_config=frozen,
        model_sha256=actual_sha,
    )


def is_v1_available(repo_root: Path = REPO_ROOT) -> bool:
    """Return True only if the optional V1 model and class mapping exist alongside V2."""
    v1_dir = repo_root / "plant-disease"
    return (v1_dir / "models" / "plantdiseasemodel.h5").exists() and (v1_dir / "class_names.json").exists()


def load_v1_comparison_bundle(repo_root: Path = REPO_ROOT) -> tuple[tf.keras.Model, list[str], dict[str, tuple[str, str]]]:
    """Load V1 ResNet50 model strictly for explicit research comparison."""
    v1_dir = repo_root / "plant-disease"
    v1_model = tf.keras.models.load_model(v1_dir / "models" / "plantdiseasemodel.h5", compile=False)
    v1_classes = json.loads((v1_dir / "class_names.json").read_text(encoding="utf-8"))
    return v1_model, v1_classes, PLANTVILLAGE_CLASS_MAP
