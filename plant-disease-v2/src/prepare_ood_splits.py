"""Build leakage-checked OOD calibration and held-out OOD test splits."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

V2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_DIR.parent
sys.path.insert(0, str(V2_DIR))


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _dhash(img: Image.Image, hash_size: int = 8) -> str:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def main() -> None:
    manifest = pd.read_csv(V2_DIR / "data" / "unified_manifest.csv")
    existing_sha = set(manifest["sha256"].dropna().astype(str))
    existing_dhash = set(manifest["perceptual_hash"].dropna().astype(str))

    ood_raw = V2_DIR / "data" / "ood_raw"
    rng = np.random.default_rng(42)

    cal_specs = [
        # (ood_type, subtype, dir_path, max_n, license)
        ("unknown_plant_species", "flower_daisy", ood_raw / "flower_photos" / "daisy", 150, "CC-BY-2.0 (TF Flowers)"),
        ("unknown_plant_species", "flower_dandelion", ood_raw / "flower_photos" / "dandelion", 150, "CC-BY-2.0 (TF Flowers)"),
        ("unknown_plant_species", "flower_roses", ood_raw / "flower_photos" / "roses", 150, "CC-BY-2.0 (TF Flowers)"),
        ("non_plant_object", "tench_fish", ood_raw / "imagenette2-160" / "val" / "n01440764", 90, "ImageNet / Imagenette"),
        ("non_plant_object", "english_springer_dog", ood_raw / "imagenette2-160" / "val" / "n02102040", 90, "ImageNet / Imagenette"),
        ("non_plant_object", "cassette_player", ood_raw / "imagenette2-160" / "val" / "n02979186", 90, "ImageNet / Imagenette"),
        ("non_plant_object", "chainsaw", ood_raw / "imagenette2-160" / "val" / "n03000684", 90, "ImageNet / Imagenette"),
        ("non_plant_object", "church", ood_raw / "imagenette2-160" / "val" / "n03028079", 90, "ImageNet / Imagenette"),
        ("agricultural_seed", "rice_grains", ood_raw / "wikimedia_seeds" / "rice_grains", 50, "CC0 / CC-BY (Wikimedia)"),
        ("agricultural_seed", "wheat_grains", ood_raw / "wikimedia_seeds" / "wheat_grains", 50, "CC0 / CC-BY (Wikimedia)"),
    ]
    test_specs = [
        ("unknown_plant_species", "flower_sunflowers", ood_raw / "flower_photos" / "sunflowers", 200, "CC-BY-2.0 (TF Flowers)"),
        ("unknown_plant_species", "flower_tulips", ood_raw / "flower_photos" / "tulips", 200, "CC-BY-2.0 (TF Flowers)"),
        ("non_plant_object", "french_horn", ood_raw / "imagenette2-160" / "val" / "n03394916", 100, "ImageNet / Imagenette"),
        ("non_plant_object", "garbage_truck", ood_raw / "imagenette2-160" / "val" / "n03417042", 100, "ImageNet / Imagenette"),
        ("non_plant_object", "gas_pump", ood_raw / "imagenette2-160" / "val" / "n03425413", 100, "ImageNet / Imagenette"),
        ("non_plant_object", "golf_ball", ood_raw / "imagenette2-160" / "val" / "n03445777", 100, "ImageNet / Imagenette"),
        ("non_plant_object", "parachute", ood_raw / "imagenette2-160" / "val" / "n03888257", 100, "ImageNet / Imagenette"),
        ("agricultural_seed", "corn_seeds", ood_raw / "wikimedia_seeds" / "corn_seeds", 50, "CC0 / CC-BY (Wikimedia)"),
        ("agricultural_seed", "soybean_seeds", ood_raw / "wikimedia_seeds" / "soybean_seeds", 50, "CC0 / CC-BY (Wikimedia)"),
    ]

    dup_excluded = 0
    seen_ood_sha: set[str] = set()

    def _collect(specs, split_name: str) -> pd.DataFrame:
        nonlocal dup_excluded
        rows = []
        for ood_type, subtype, folder, max_n, lic in specs:
            if not folder.exists():
                continue
            files = sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
            if len(files) > max_n:
                idx = sorted(rng.choice(len(files), size=max_n, replace=False))
                files = [files[i] for i in idx]
            for p in files:
                try:
                    with Image.open(p) as im:
                        im.verify()
                    with Image.open(p) as im:
                        dh = _dhash(im)
                    sh = _sha256(p)
                except Exception:
                    continue
                if sh in existing_sha or dh in existing_dhash or sh in seen_ood_sha:
                    dup_excluded += 1
                    continue
                seen_ood_sha.add(sh)
                rows.append({
                    "image_path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "ood_split": split_name,
                    "ood_type": ood_type,
                    "subtype": subtype,
                    "license": lic,
                    "sha256": sh,
                    "dhash": dh,
                })
        return pd.DataFrame(rows)

    cal_df = _collect(cal_specs, "ood_calibration")
    test_df = _collect(test_specs, "ood_test")
    cal_df.to_csv(V2_DIR / "splits" / "ood_calibration.csv", index=False)
    test_df.to_csv(V2_DIR / "splits" / "ood_test.csv", index=False)

    summary = {
        "dup_excluded": dup_excluded,
        "ood_calibration": {
            "total": int(len(cal_df)),
            "by_type": {k: int(v) for k, v in cal_df["ood_type"].value_counts().items()},
        },
        "ood_test": {
            "total": int(len(test_df)),
            "by_type": {k: int(v) for k, v in test_df["ood_type"].value_counts().items()},
        },
    }
    (V2_DIR / "reports" / "ood_splits_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
