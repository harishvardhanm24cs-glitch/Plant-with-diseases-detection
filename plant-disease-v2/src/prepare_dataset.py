"""Build unified V2 manifest, leakage-safe splits, and coverage reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.taxonomy import UNKNOWN_ID, UNKNOWN_LABEL

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_SPLITS_DIR = REPO_ROOT / "plant-disease" / "splits"
V2_DIR = REPO_ROOT / "plant-disease-v2"


def prepare_unified_dataset(seed: int = 42) -> dict[str, Any]:
    inv_path = V2_DIR / "reports" / "raw_image_inventory.csv"
    df = pd.read_csv(inv_path)

    species_list = json.loads((V2_DIR / "species_classes.json").read_text(encoding="utf-8"))
    disease_list = json.loads((V2_DIR / "disease_classes.json").read_text(encoding="utf-8"))
    sp_to_id = {s: i for i, s in enumerate(species_list)}
    dis_to_id = {d: i for i, d in enumerate(disease_list)}

    # Assign image_id and taxonomic IDs + supervision masks
    df = df.sort_values(["source_dataset", "image_path"]).reset_index(drop=True)
    df["image_id"] = [f"v2_{i:06d}" for i in range(len(df))]
    df["species_id"] = df["species_name"].map(sp_to_id).astype(int)
    df["disease_id"] = df["disease_name"].map(lambda d: UNKNOWN_ID if d == UNKNOWN_LABEL else dis_to_id[d]).astype(int)
    df["health_id"] = df["health_status"].map({"diseased": 0, "healthy": 1}).fillna(UNKNOWN_ID).astype(int)

    df["species_supervision_mask"] = 1
    df["disease_supervision_mask"] = (df["disease_id"] != UNKNOWN_ID).astype(int)
    df["health_supervision_mask"] = (df["health_id"] != UNKNOWN_ID).astype(int)
    df["image_type_supervision_mask"] = (df["image_type"] == "leaf").astype(int)
    df["source_group_id"] = df["source_dataset"] + "::" + df["original_label"]
    df["label_verification_status"] = np.where(
        df["source_dataset"] == "user_30_species",
        "species_verified_disease_unknown",
        np.where(df["source_dataset"] == "plantdoc", "web_scraped_verified_folder", "lab_verified"),
    )

    # Identify protected evaluation partitions
    v1_val_paths = set(
        ("plant-disease/data/plantvillage dataset/color/" + pd.read_csv(V1_SPLITS_DIR / "val.csv")["rel_path"]).str.replace("\\", "/", regex=False)
    )
    v1_test_paths = set(
        ("plant-disease/data/plantvillage dataset/color/" + pd.read_csv(V1_SPLITS_DIR / "test.csv")["rel_path"]).str.replace("\\", "/", regex=False)
    )
    reg_audit = json.loads((V2_DIR / "reports" / "phase10a_root_cause_audit.json").read_text(encoding="utf-8"))
    # Reconstruct exact 150 sampled regression paths from Phase 10A seed=42? Or match by (folder, file)
    # Note: sample_records only stored first 30 in JSON; let's re-derive or load from raw_image_inventory using same deterministic sample
    import random
    known_non_plant = {"backups", "customer-churn", "docs", "plant-disease", "plant-disease-v2", "submission"}
    rng = random.Random(42)
    reg_paths = set()
    for d in sorted(d for d in REPO_ROOT.iterdir() if d.is_dir() and d.name not in known_non_plant and not d.name.startswith(".")):
        files = sorted(f for f in d.rglob("*") if f.is_file())
        for f in rng.sample(files, min(5, len(files))):
            if f.suffix.lower() == ".webp":
                reg_paths.add(f"plant-disease-v2/data/converted_webp/user_30_species__{d.name}__{f.stem}.jpg")
            else:
                reg_paths.add(str(f.relative_to(REPO_ROOT)).replace("\\", "/"))

    # Quarantine conflicting duplicate groups
    grp_sizes = df["duplicate_group_id"].value_counts()
    multi_gids = grp_sizes[grp_sizes > 1].index
    conflict_gids = set()
    for gid, gdf in df[df["duplicate_group_id"].isin(multi_gids)].groupby("duplicate_group_id"):
        if gdf["species_name"].nunique() > 1:
            conflict_gids.add(gid)
        dis_known = [d for d in gdf["disease_name"].unique() if d != UNKNOWN_LABEL]
        if len(dis_known) > 1:
            conflict_gids.add(gid)

    final_split = pd.Series("unassigned", index=df.index, dtype="object")
    final_split[df["image_path"].isin(v1_val_paths)] = "protected_v1_val"
    final_split[df["image_path"].isin(v1_test_paths)] = "protected_v1_test"
    final_split[(df["source_dataset"] == "plantdoc") & (df["original_split"] == "test")] = "protected_plantdoc_test"
    final_split[df["image_path"].isin(reg_paths)] = "protected_regression_eval"

    # Protect duplicate groups of any protected eval image
    protected_gids = set(df.loc[final_split != "unassigned", "duplicate_group_id"])
    dup_leak_mask = (final_split == "unassigned") & (df["duplicate_group_id"].isin(protected_gids))
    final_split[dup_leak_mask] = "excluded_duplicate_of_protected"

    # Quarantine conflicting duplicate groups (unless already protected V1 test)
    conflict_mask = (final_split == "unassigned") & (df["duplicate_group_id"].isin(conflict_gids))
    final_split[conflict_mask] = "quarantined_conflicting_label"

    # StratifiedGroupKFold on remaining unassigned pool
    pool_idx = df.index[final_split == "unassigned"].to_numpy()
    pool_df = df.loc[pool_idx].copy()
    strata = pool_df["source_dataset"] + "::" + pool_df["species_name"]
    # Merge rare strata (<3 groups) into source_dataset fallback so StratifiedGroupKFold never fails
    strata_grp_counts = pool_df.groupby(strata)["duplicate_group_id"].nunique()
    rare_strata = set(strata_grp_counts[strata_grp_counts < 7].index)
    strata = strata.where(~strata.isin(rare_strata), pool_df["source_dataset"])

    sgkf_test = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    trainval_rel, test_rel = next(sgkf_test.split(pool_df, strata, pool_df["duplicate_group_id"]))
    test_idx = pool_idx[test_rel]
    final_split.iloc[test_idx] = "test"

    tv_idx = pool_idx[trainval_rel]
    tv_df = df.loc[tv_idx].copy()
    tv_strata = tv_df["source_dataset"] + "::" + tv_df["species_name"]
    tv_grp_counts = tv_df.groupby(tv_strata)["duplicate_group_id"].nunique()
    tv_rare = set(tv_grp_counts[tv_grp_counts < 6].index)
    tv_strata = tv_strata.where(~tv_strata.isin(tv_rare), tv_df["source_dataset"])

    sgkf_val = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed + 1)
    tr_rel, val_rel = next(sgkf_val.split(tv_df, tv_strata, tv_df["duplicate_group_id"]))
    final_split.iloc[tv_idx[val_rel]] = "val"
    final_split.iloc[tv_idx[tr_rel]] = "train"

    df["final_split"] = final_split

    # Verify zero duplicate_group_id overlap between train and any eval/test/val split
    train_gids = set(df.loc[df["final_split"] == "train", "duplicate_group_id"])
    eval_splits = ["val", "test", "protected_v1_val", "protected_v1_test", "protected_plantdoc_test", "protected_regression_eval"]
    for es in eval_splits:
        es_gids = set(df.loc[df["final_split"] == es, "duplicate_group_id"])
        overlap = train_gids & es_gids
        assert len(overlap) == 0, f"Leakage detected between train and {es}: {len(overlap)} groups!"

    manifest_cols = [
        "image_id", "image_path", "source_dataset", "original_label",
        "species_id", "species_name", "disease_id", "disease_name",
        "health_status", "health_id", "image_type",
        "species_supervision_mask", "disease_supervision_mask",
        "health_supervision_mask", "image_type_supervision_mask",
        "label_verification_status", "original_split", "final_split",
        "duplicate_group_id", "source_group_id", "sha256", "perceptual_hash", "license",
    ]
    manifest = df[manifest_cols]
    manifest.to_csv(V2_DIR / "data" / "unified_manifest.csv", index=False)

    splits_dir = V2_DIR / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for sp_name in ["train", "val", "test", "protected_v1_val", "protected_v1_test", "protected_plantdoc_test", "protected_regression_eval"]:
        manifest[manifest["final_split"] == sp_name].to_csv(splits_dir / f"{sp_name}.csv", index=False)

    # Class distribution CSV
    dist = (
        manifest.groupby(["species_name", "source_dataset", "final_split"])
        .agg(
            total_images=("image_id", "count"),
            disease_labelled=("disease_supervision_mask", "sum"),
            healthy_labelled=("health_id", lambda s: int((s == 1).sum())),
        )
        .reset_index()
    )
    dist.to_csv(V2_DIR / "reports" / "class_distribution.csv", index=False)

    # Visualizations
    fig_dir = V2_DIR / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    src_counts = manifest["source_dataset"].value_counts()
    bars = ax.bar(src_counts.index, src_counts.values, color=["#174D35", "#397653", "#6BA383"])
    ax.set_title("V2 Dataset Source Distribution")
    ax.set_ylabel("Images")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height()):,}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "01_v2_source_distribution.png", dpi=150)
    plt.close(fig)

    sp_counts = manifest["species_name"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 10))
    ax.barh(sp_counts.index, sp_counts.values, color="#2D6A4F")
    ax.set_title("V2 Images per Canonical Plant Species (40 Species)")
    ax.set_xlabel("Images")
    fig.tight_layout()
    fig.savefig(fig_dir / "02_v2_species_distribution.png", dpi=150)
    plt.close(fig)

    # Coverage markdown
    sp_cov = (
        manifest.groupby("species_name")
        .agg(
            total=("image_id", "count"),
            disease_labelled=("disease_supervision_mask", "sum"),
            species_only=("disease_supervision_mask", lambda s: int((s == 0).sum())),
            train=("final_split", lambda s: int((s == "train").sum())),
            val=("final_split", lambda s: int((s == "val").sum())),
            test=("final_split", lambda s: int((s == "test").sum())),
        )
        .reset_index()
    )
    split_counts = manifest["final_split"].value_counts().to_dict()
    cov_lines = [
        "# PlantHealth AI V2 — Dataset Coverage & Balance Report\n",
        f"- **Total Valid Images**: `{len(manifest):,}`",
        f"- **Canonical Species**: `{len(species_list)}` (`14` with disease annotations, `26` species-only)",
        f"- **Canonical Disease/Health Conditions**: `{len(disease_list)}` (`healthy` + `20` diseases)",
        f"- **Species-Only Images (Disease Masked = 0)**: `{int((manifest['disease_supervision_mask'] == 0).sum()):,}`",
        f"- **Disease-Labelled Images (Disease Masked = 1)**: `{int((manifest['disease_supervision_mask'] == 1).sum()):,}`",
        f"- **Explicitly Healthy Images**: `{int((manifest['health_id'] == 1).sum()):,}`\n",
        "## Split Counts\n",
    ]
    for k, v in sorted(split_counts.items()):
        cov_lines.append(f"- `{k}`: `{v:,}`")
    cov_lines.append("\n## Per-Species Disease Coverage\n")
    cov_lines.append("| Species | Total | Disease-Labelled | Species-Only | Train | Val | Test |")
    cov_lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in sp_cov.itertuples(index=False):
        cov_lines.append(f"| {r.species_name} | {r.total:,} | {r.disease_labelled:,} | {r.species_only:,} | {r.train:,} | {r.val:,} | {r.test:,} |")
    (V2_DIR / "reports" / "dataset_coverage_report.md").write_text("\n".join(cov_lines), encoding="utf-8")

    summary = {
        "total_manifest_rows": len(manifest),
        "split_counts": split_counts,
        "species_only_count": int((manifest["disease_supervision_mask"] == 0).sum()),
        "disease_labelled_count": int((manifest["disease_supervision_mask"] == 1).sum()),
        "explicit_healthy_count": int((manifest["health_id"] == 1).sum()),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    prepare_unified_dataset()
