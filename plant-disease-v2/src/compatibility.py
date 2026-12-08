"""Species-disease biological compatibility and abstention layer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class CompatibilityResolver:
    """Enforces verified species-disease compatibility without inventing diagnoses."""

    def __init__(self, v2_dir: Path):
        self.species_classes: list[str] = json.loads(
            (v2_dir / "species_classes.json").read_text(encoding="utf-8")
        )
        self.disease_classes: list[str] = json.loads(
            (v2_dir / "disease_classes.json").read_text(encoding="utf-8")
        )
        self.compat: dict[str, list[str]] = json.loads(
            (v2_dir / "species_disease_compatibility.json").read_text(encoding="utf-8")
        )
        self.disease_to_idx = {d: i for i, d in enumerate(self.disease_classes)}

    def resolve_prediction(
        self,
        species_probs: np.ndarray,
        disease_probs: np.ndarray | None,
        species_conf_threshold: float = 0.50,
        disease_conf_threshold: float = 0.50,
        margin_threshold: float = 0.10,
    ) -> dict[str, Any]:
        sp_probs = np.asarray(species_probs, dtype=np.float64)
        sp_order = np.argsort(sp_probs)[::-1]
        sp_idx = int(sp_order[0])
        sp_conf = float(sp_probs[sp_idx])
        sp_margin = float(sp_probs[sp_idx] - sp_probs[int(sp_order[1])]) if len(sp_order) > 1 else sp_conf
        sp_name = self.species_classes[sp_idx]

        top3_species = [
            {"species": self.species_classes[int(i)], "confidence": round(float(sp_probs[int(i)]), 4)}
            for i in sp_order[:3]
        ]

        if sp_conf < species_conf_threshold or sp_margin < margin_threshold:
            return {
                "status": "UNCERTAIN_SPECIES",
                "species": sp_name,
                "species_confidence": round(sp_conf, 4),
                "species_margin": round(sp_margin, 4),
                "top3_species": top3_species,
                "disease_supported": False,
                "disease": None,
                "disease_confidence": None,
                "health_status": "UNKNOWN",
                "is_compatible": None,
                "message": "Plant species uncertain; please upload a clearer leaf image.",
            }

        allowed_diseases = self.compat.get(sp_name, [])
        if len(allowed_diseases) == 0 or disease_probs is None:
            return {
                "status": "SPECIES_ONLY_NO_DISEASE_SUPPORT",
                "species": sp_name,
                "species_confidence": round(sp_conf, 4),
                "species_margin": round(sp_margin, 4),
                "top3_species": top3_species,
                "disease_supported": False,
                "disease": None,
                "disease_confidence": None,
                "health_status": "UNKNOWN",
                "is_compatible": None,
                "message": f"Supported plant detected ({sp_name}). Disease diagnosis is not available for this species.",
            }

        dis_probs = np.asarray(disease_probs, dtype=np.float64)
        dis_order = np.argsort(dis_probs)[::-1]
        raw_dis_idx = int(dis_order[0])
        raw_dis_name = self.disease_classes[raw_dis_idx]
        raw_dis_conf = float(dis_probs[raw_dis_idx])
        is_compatible = raw_dis_name in allowed_diseases

        top3_diseases = [
            {
                "disease": self.disease_classes[int(i)],
                "confidence": round(float(dis_probs[int(i)]), 4),
                "compatible": self.disease_classes[int(i)] in allowed_diseases,
            }
            for i in dis_order[:3]
        ]

        if not is_compatible:
            return {
                "status": "INCOMPATIBLE_SPECIES_DISEASE",
                "species": sp_name,
                "species_confidence": round(sp_conf, 4),
                "species_margin": round(sp_margin, 4),
                "top3_species": top3_species,
                "disease_supported": True,
                "disease": raw_dis_name,
                "disease_confidence": round(raw_dis_conf, 4),
                "top3_diseases": top3_diseases,
                "health_status": "UNKNOWN",
                "is_compatible": False,
                "message": f"Disease prediction ({raw_dis_name}) is incompatible with {sp_name}; abstaining rather than forcing a diagnosis.",
            }

        if raw_dis_conf < disease_conf_threshold:
            return {
                "status": "UNCERTAIN_DISEASE",
                "species": sp_name,
                "species_confidence": round(sp_conf, 4),
                "species_margin": round(sp_margin, 4),
                "top3_species": top3_species,
                "disease_supported": True,
                "disease": raw_dis_name,
                "disease_confidence": round(raw_dis_conf, 4),
                "top3_diseases": top3_diseases,
                "health_status": "UNKNOWN",
                "is_compatible": True,
                "message": "Disease prediction uncertain; please upload a clearer leaf image.",
            }

        health_status = "healthy" if raw_dis_name == "healthy" else "diseased"
        return {
            "status": "SUPPORTED_DIAGNOSIS",
            "species": sp_name,
            "species_confidence": round(sp_conf, 4),
            "species_margin": round(sp_margin, 4),
            "top3_species": top3_species,
            "disease_supported": True,
            "disease": raw_dis_name,
            "disease_confidence": round(raw_dis_conf, 4),
            "top3_diseases": top3_diseases,
            "health_status": health_status,
            "is_compatible": True,
            "message": f"Supported plant detected: {sp_name} — {raw_dis_name}.",
        }
