"""Full image quality, format, WebP conversion, SHA-256, and dHash duplicate audit for PlantHealth AI V2."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.taxonomy import (
    PLANTDOC_CLASS_MAP,
    PLANTVILLAGE_CLASS_MAP,
    SPECIES_ALIASES,
    UNKNOWN_LABEL,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_PV_DIR = REPO_ROOT / "plant-disease" / "data" / "plantvillage dataset" / "color"
V2_DIR = REPO_ROOT / "plant-disease-v2"
PLANTDOC_DIR = V2_DIR / "data" / "plantdoc"
CONVERTED_WEBP_DIR = V2_DIR / "data" / "converted_webp"
QUARANTINE_DIR = V2_DIR / "data" / "quarantined"

KNOWN_NON_PLANT_DIRS = {
    "backups",
    "customer-churn",
    "docs",
    "plant-disease",
    "plant-disease-v2",
    "submission",
}

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) hex string on an EXIF-transposed grayscale image."""
    gray = ImageOps.exif_transpose(img).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return f"{bits:016x}"


def _safe_rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


def _audit_single_image(
    src_path: Path,
    source_dataset: str,
    original_label: str,
    original_split: str,
    species_name: str,
    disease_name: str,
    health_status: str,
    image_type: str,
    license_name: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Decode, verify RGB conversion, hash, and optionally convert WebP."""
    try:
        raw_bytes = src_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        with Image.open(src_path) as im:
            im.verify()
        with Image.open(src_path) as im:
            im_rgb = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im_rgb.size
            dhash = compute_dhash(im_rgb)

        final_path = src_path
        converted_from = None
        if src_path.suffix.lower() == ".webp":
            CONVERTED_WEBP_DIR.mkdir(parents=True, exist_ok=True)
            rel_safe = f"{source_dataset}__{original_label}__{src_path.stem}.jpg"
            out_jpg = CONVERTED_WEBP_DIR / rel_safe
            im_rgb.save(out_jpg, format="JPEG", quality=95)
            final_path = out_jpg
            converted_from = _safe_rel(src_path)

        rec = {
            "image_path": _safe_rel(final_path),
            "source_dataset": source_dataset,
            "original_label": original_label,
            "species_name": species_name,
            "disease_name": disease_name,
            "health_status": health_status,
            "image_type": image_type,
            "original_split": original_split,
            "width": int(w),
            "height": int(h),
            "sha256": sha256,
            "perceptual_hash": dhash,
            "license": license_name,
            "converted_from": converted_from or "",
        }
        return rec, None
    except Exception as exc:
        return None, {
            "image_path": _safe_rel(src_path),
            "source_dataset": source_dataset,
            "original_label": original_label,
            "reason": f"corrupted_or_unreadable: {exc}",
        }


def run_full_audit() -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    converted: list[dict[str, str]] = []

    # 1. PlantVillage (54,305)
    for cls_dir in sorted(d for d in V1_PV_DIR.iterdir() if d.is_dir()):
        raw_cls = cls_dir.name
        sp, dis, hs = PLANTVILLAGE_CLASS_MAP[raw_cls]
        for f in sorted(cls_dir.iterdir()):
            if not f.is_file():
                continue
            rec, bad = _audit_single_image(
                f, "plantvillage", raw_cls, "pv_pool", sp, dis, hs, "leaf", "CC0-1.0"
            )
            if rec:
                records.append(rec)
            if bad:
                quarantined.append(bad)

    # 2. PlantDoc (2,573 -> train 2,336, test 236, root PlantDoc_Examples.png quarantined)
    for root_img in sorted(PLANTDOC_DIR.iterdir()):
        if root_img.is_file() and root_img.suffix.lower() in VALID_EXTS:
            quarantined.append(
                {
                    "image_path": str(root_img.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "source_dataset": "plantdoc",
                    "original_label": UNKNOWN_LABEL,
                    "reason": "unlabelled_root_collage_image",
                }
            )
    for sp_split in ["train", "test"]:
        sp_dir = PLANTDOC_DIR / sp_split
        for cls_dir in sorted(d for d in sp_dir.iterdir() if d.is_dir()):
            raw_cls = cls_dir.name
            sp, dis, hs = PLANTDOC_CLASS_MAP[raw_cls]
            for f in sorted(cls_dir.iterdir()):
                if not f.is_file():
                    continue
                if f.suffix.lower() not in VALID_EXTS:
                    quarantined.append(
                        {
                            "image_path": str(f.relative_to(REPO_ROOT)).replace("\\", "/"),
                            "source_dataset": "plantdoc",
                            "original_label": raw_cls,
                            "reason": f"unsupported_extension:{f.suffix.lower()}",
                        }
                    )
                    continue
                rec, bad = _audit_single_image(
                    f, "plantdoc", raw_cls, sp_split, sp, dis, hs, "leaf", "CC-BY-4.0"
                )
                if rec:
                    records.append(rec)
                if bad:
                    quarantined.append(bad)

    # 3. User-supplied 30-species folders (15,715)
    user_dirs = sorted(
        d
        for d in REPO_ROOT.iterdir()
        if d.is_dir() and d.name not in KNOWN_NON_PLANT_DIRS and not d.name.startswith(".")
    )
    for folder in user_dirs:
        sp = SPECIES_ALIASES[folder.name]
        for f in sorted(folder.rglob("*")):
            if not f.is_file():
                continue
            if f.suffix.lower() not in VALID_EXTS:
                quarantined.append(
                    {
                        "image_path": str(f.relative_to(REPO_ROOT)).replace("\\", "/"),
                        "source_dataset": "user_30_species",
                        "original_label": folder.name,
                        "reason": f"unsupported_extension:{f.suffix.lower()}",
                    }
                )
                continue
            rec, bad = _audit_single_image(
                f,
                "user_30_species",
                folder.name,
                "user_pool",
                sp,
                UNKNOWN_LABEL,
                UNKNOWN_LABEL,
                "leaf_or_plant_unverified_type",
                "user_supplied_internal_only",
            )
            if rec:
                if rec["converted_from"]:
                    converted.append({"from": rec["converted_from"], "to": rec["image_path"]})
                records.append(rec)
            if bad:
                quarantined.append(bad)

    df = pd.DataFrame(records)
    # Assign duplicate_group_id using connected components over (sha256, perceptual_hash)
    parent = list(range(len(df)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    sha_first: dict[str, int] = {}
    dhash_first: dict[str, int] = {}
    for idx, row in enumerate(df.itertuples(index=False)):
        if row.sha256 in sha_first:
            union(idx, sha_first[row.sha256])
        else:
            sha_first[row.sha256] = idx
        if row.perceptual_hash in dhash_first:
            union(idx, dhash_first[row.perceptual_hash])
        else:
            dhash_first[row.perceptual_hash] = idx

    roots = [find(i) for i in range(len(df))]
    root_to_gid = {r: f"dup_{i:06d}" for i, r in enumerate(sorted(set(roots)))}
    df["duplicate_group_id"] = [root_to_gid[r] for r in roots]

    # Duplicate & conflict statistics
    sha_counts = df["sha256"].value_counts()
    dhash_counts = df["perceptual_hash"].value_counts()
    grp_sizes = df["duplicate_group_id"].value_counts()
    multi_groups = grp_sizes[grp_sizes > 1].index

    cross_dataset_dups = 0
    conflicting_species_dups = 0
    conflicting_disease_dups = 0
    for gid, gdf in df[df["duplicate_group_id"].isin(multi_groups)].groupby("duplicate_group_id"):
        if gdf["source_dataset"].nunique() > 1:
            cross_dataset_dups += 1
        if gdf["species_name"].nunique() > 1:
            conflicting_species_dups += 1
        dis_known = [d for d in gdf["disease_name"].unique() if d != UNKNOWN_LABEL]
        if len(dis_known) > 1:
            conflicting_disease_dups += 1

    inv_path = V2_DIR / "reports" / "raw_image_inventory.csv"
    df.to_csv(inv_path, index=False)

    audit_summary = {
        "raw_total_inspected": len(df) + len(quarantined),
        "valid_images": len(df),
        "quarantined_count": len(quarantined),
        "quarantined_records": quarantined,
        "webp_converted_count": len(converted),
        "webp_conversions": converted,
        "by_source_dataset": df["source_dataset"].value_counts().to_dict(),
        "exact_sha256_duplicate_excess": int((sha_counts - 1).clip(lower=0).sum()),
        "exact_dhash_duplicate_excess": int((dhash_counts - 1).clip(lower=0).sum()),
        "multi_image_duplicate_groups": int(len(multi_groups)),
        "cross_dataset_duplicate_groups": int(cross_dataset_dups),
        "conflicting_species_duplicate_groups": int(conflicting_species_dups),
        "conflicting_disease_duplicate_groups": int(conflicting_disease_dups),
        "dimension_summary": {
            "min_width": int(df["width"].min()),
            "max_width": int(df["width"].max()),
            "min_height": int(df["height"].min()),
            "max_height": int(df["height"].max()),
        },
    }
    (V2_DIR / "reports" / "dataset_audit.json").write_text(
        json.dumps(audit_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in audit_summary.items() if k not in {"quarantined_records", "webp_conversions"}}, indent=2))
    return audit_summary


if __name__ == "__main__":
    run_full_audit()
