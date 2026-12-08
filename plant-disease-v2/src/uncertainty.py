"""Uncertainty estimation, temperature scaling, energy scoring, and OOD rejection utilities."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def apply_temperature_scaling(probs_or_logits: np.ndarray, temperature: float = 1.0, is_logits: bool = False) -> np.ndarray:
    """Apply temperature scaling to logits or softmax probabilities."""
    t = max(float(temperature), 1e-4)
    arr = np.asarray(probs_or_logits, dtype=np.float64)
    if not is_logits:
        arr = np.log(np.clip(arr, 1e-12, 1.0))
    scaled = arr / t
    scaled -= np.max(scaled, axis=-1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / np.sum(exp_s, axis=-1, keepdims=True)


def compute_energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute negative energy score (higher = more in-distribution)."""
    t = max(float(temperature), 1e-4)
    z = np.asarray(logits, dtype=np.float64) / t
    m = np.max(z, axis=-1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(z - m), axis=-1))
    return t * lse


def compute_uncertainty_signals(
    probs: np.ndarray,
    logits: np.ndarray | None = None,
    temperature: float = 1.0,
) -> dict[str, np.ndarray]:
    """Compute max confidence, top-2 margin, Shannon entropy, and optional energy score."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    sorted_p = np.sort(p, axis=-1)[:, ::-1]
    max_conf = sorted_p[:, 0]
    margin = sorted_p[:, 0] - sorted_p[:, 1] if p.shape[1] > 1 else max_conf
    entropy = -np.sum(p * np.log(p), axis=-1)
    out = {
        "max_confidence": max_conf,
        "margin": margin,
        "entropy": entropy,
    }
    if logits is not None:
        out["energy_score"] = compute_energy_score(logits, temperature=temperature)
    return out


def apply_rejection_thresholds(
    probs: np.ndarray,
    conf_threshold: float = 0.50,
    margin_threshold: float = 0.10,
    entropy_threshold: float | None = None,
) -> np.ndarray:
    """Return boolean mask (True = accepted, False = rejected/uncertain)."""
    sig = compute_uncertainty_signals(probs)
    mask = (sig["max_confidence"] >= conf_threshold) & (sig["margin"] >= margin_threshold)
    if entropy_threshold is not None:
        mask = mask & (sig["entropy"] <= entropy_threshold)
    return mask


def compute_ood_detection_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    """Compute AUROC and AUPRC where higher score = in-distribution (ID=1, OOD=0)."""
    y_true = np.concatenate([np.ones(len(id_scores), dtype=np.int32), np.zeros(len(ood_scores), dtype=np.int32)])
    y_score = np.concatenate([np.asarray(id_scores, dtype=np.float64), np.asarray(ood_scores, dtype=np.float64)])
    return {
        "auroc": round(float(roc_auc_score(y_true, y_score)), 4),
        "auprc": round(float(average_precision_score(y_true, y_score)), 4),
    }
