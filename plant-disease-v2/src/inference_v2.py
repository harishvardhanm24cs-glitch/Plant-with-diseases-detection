"""Validated V2 inference pipeline with calibrated uncertainty, compatibility, and optional Grad-CAM."""

from __future__ import annotations

import hashlib
import io
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
import tensorflow as tf

from src.data_pipeline import preprocess_for_backbone
from src.explainability import _overlay_heatmap, compute_gradcam_heatmap
from src.model_loader import V2Bundle
from src.taxonomy import PLANTVILLAGE_CLASS_MAP
from src.uncertainty import apply_temperature_scaling, compute_uncertainty_signals

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_IMAGE_SIDE = 8192
MAX_IMAGE_PIXELS = 40_000_000


class InvalidImageError(ValueError):
    """Raised when uploaded bytes fail format, size, dimension, or decoding checks."""


def validate_and_load_image(raw_bytes: bytes, filename: str = "upload.jpg") -> tuple[Image.Image, str]:
    """Validate uploaded image bytes against extension, size, dimension, and integrity guards."""
    if not raw_bytes:
        raise InvalidImageError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise InvalidImageError(f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB safety limit.")

    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise InvalidImageError(f"Unsupported file extension '{ext}'. Please upload JPG, JPEG, or PNG.")

    img_hash = hashlib.sha256(raw_bytes).hexdigest()
    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
            if w <= 0 or h <= 0 or w > MAX_IMAGE_SIDE or h > MAX_IMAGE_SIDE:
                raise InvalidImageError(f"Image dimensions {w}x{h} exceed {MAX_IMAGE_SIDE}px limit.")
            rgb = im.convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Corrupted or unreadable image file: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max

    return rgb, img_hash


def run_v2_inference(
    bundle: V2Bundle,
    rgb_image: Image.Image,
    image_sha256: str,
    enable_disease: bool = True,
    enable_gradcam: bool = False,
) -> dict[str, Any]:
    """Run deterministic calibrated V2 inference with frozen thresholds and compatibility rules."""
    resized = rgb_image.resize((224, 224), Image.Resampling.BILINEAR)
    rgb_arr = np.asarray(resized, dtype=np.uint8)
    x = preprocess_for_backbone(tf.convert_to_tensor(rgb_arr[None, ...], dtype=tf.float32), "efficientnet")

    feats = bundle.feat_model(x, training=False)
    sp_logits = feats["species_feat"].numpy() @ bundle.sp_weights[0] + bundle.sp_weights[1]
    dis_logits = feats["disease_feat"].numpy() @ bundle.dis_weights[0] + bundle.dis_weights[1]

    t_sp = float(bundle.calibration["temperature_species"])
    t_dis = float(bundle.calibration["temperature_disease"])
    sp_probs = apply_temperature_scaling(sp_logits, t_sp, is_logits=True)[0]
    dis_probs = apply_temperature_scaling(dis_logits, t_dis, is_logits=True)[0]

    sp_sig = compute_uncertainty_signals(sp_probs[None, ...], sp_logits, temperature=t_sp)
    sp_conf_th = float(bundle.calibration["species_conf_threshold"])
    sp_marg_th = float(bundle.calibration["species_margin_threshold"])
    dis_conf_th = float(bundle.calibration["disease_conf_threshold"])

    resolved = bundle.resolver.resolve_prediction(
        sp_probs,
        dis_probs if enable_disease else None,
        species_conf_threshold=sp_conf_th,
        disease_conf_threshold=dis_conf_th,
        margin_threshold=sp_marg_th,
    )

    sp_name = resolved["species"]
    sp_idx = bundle.species_classes.index(sp_name)
    tax_info = bundle.taxonomy.get(sp_name, {})
    supported_diseases = bundle.compatibility.get(sp_name, [])

    # Override message for species-only categories to exact required wording
    if resolved["status"] == "SPECIES_ONLY_NO_DISEASE_SUPPORT":
        resolved["message"] = (
            "Disease assessment is unavailable for this plant. "
            "The current model supports species identification only."
        )

    # Top-3 disease predictions (only meaningful when disease-supported and species accepted)
    top3_diseases = []
    if resolved["status"] in {"ACCEPTED_COMPATIBLE", "UNCERTAIN_DISEASE"} and enable_disease:
        dis_order = np.argsort(dis_probs)[::-1]
        for idx in dis_order[:3]:
            d_name = bundle.disease_classes[int(idx)]
            top3_diseases.append({
                "disease": d_name,
                "confidence": round(float(dis_probs[int(idx)]), 4),
                "compatible": d_name in supported_diseases,
            })

    gradcam_species_img = None
    gradcam_disease_img = None
    if enable_gradcam and resolved["status"] != "UNCERTAIN_SPECIES":
        hm_sp = compute_gradcam_heatmap(bundle.grad_model, x, "species", sp_idx)
        gradcam_species_img = (_overlay_heatmap(rgb_arr, hm_sp) * 255).astype(np.uint8)
        if resolved["status"] == "ACCEPTED_COMPATIBLE" and resolved.get("disease") in bundle.disease_classes:
            dis_idx = bundle.disease_classes.index(resolved["disease"])
            hm_dis = compute_gradcam_heatmap(bundle.grad_model, x, "disease", dis_idx)
            gradcam_disease_img = (_overlay_heatmap(rgb_arr, hm_dis) * 255).astype(np.uint8)

    return {
        "image_sha256": image_sha256,
        "status": resolved["status"],
        "species": sp_name,
        "scientific_name": tax_info.get("botanical_taxon"),
        "crop_category": tax_info.get("category"),
        "species_confidence": resolved["species_confidence"],
        "species_margin": resolved["species_margin"],
        "species_entropy": round(float(sp_sig["entropy"][0]), 4),
        "top3_species": resolved["top3_species"],
        "disease_supported": bool(supported_diseases),
        "compatible_diseases": supported_diseases,
        "disease": resolved.get("disease"),
        "disease_confidence": resolved.get("disease_confidence"),
        "health_status": resolved.get("health_status", "UNKNOWN"),
        "top3_diseases": top3_diseases,
        "message": resolved.get("message", ""),
        "gradcam_species": gradcam_species_img,
        "gradcam_disease": gradcam_disease_img,
    }


def run_v1_comparison(
    v1_model: tf.keras.Model,
    v1_classes: list[str],
    rgb_image: Image.Image,
) -> dict[str, Any]:
    """Run V1 ResNet50 prediction strictly for explicit research comparison."""
    resized = rgb_image.resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)[None, ...]
    x = tf.keras.applications.resnet50.preprocess_input(arr)
    probs = v1_model(x, training=False).numpy()[0]
    idx = int(np.argmax(probs))
    raw_label = v1_classes[idx]
    sp_name, dis_name = PLANTVILLAGE_CLASS_MAP[raw_label]
    return {
        "raw_label": raw_label,
        "species": sp_name,
        "disease": dis_name,
        "confidence": round(float(probs[idx]), 4),
    }
