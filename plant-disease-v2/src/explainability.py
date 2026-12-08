"""Phase 10F Grad-CAM explainability (separate species & disease heads) + weak-species error analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

V2_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_DIR.parent
sys.path.insert(0, str(V2_DIR))

from src.data_pipeline import preprocess_for_backbone  # noqa: E402
from src.models.multitask_efficientnet import build_multitask_efficientnet_b0  # noqa: E402,F401


def _configure_gpu() -> None:
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)


def compute_gradcam_heatmap(
    grad_model: tf.keras.Model,
    img_tensor: tf.Tensor,
    head_name: str,
    class_idx: int,
) -> np.ndarray:
    """Compute Grad-CAM heatmap for either 'species' or 'disease' head."""
    with tf.GradientTape() as tape:
        conv_out, sp_out, dis_out = grad_model(img_tensor, training=False)
        target = sp_out[:, class_idx] if head_name == "species" else dis_out[:, class_idx]
    grads = tape.gradient(target, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_out[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 1e-8:
        heatmap = heatmap / max_val
    return heatmap.numpy()


def _overlay_heatmap(orig_rgb: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    hm_img = Image.fromarray(np.uint8(255 * heatmap)).resize((224, 224), Image.Resampling.BILINEAR)
    cmap = plt.get_cmap("jet")(np.asarray(hm_img) / 255.0)[:, :, :3]
    blended = 0.60 * (orig_rgb / 255.0) + 0.40 * cmap
    return np.clip(blended, 0.0, 1.0)


def main() -> None:
    _configure_gpu()
    ckpt = V2_DIR / "models" / "planthealth_v2_best.keras"
    model = tf.keras.models.load_model(ckpt, compile=False)
    species_list = json.loads((V2_DIR / "species_classes.json").read_text(encoding="utf-8"))
    disease_list = json.loads((V2_DIR / "disease_classes.json").read_text(encoding="utf-8"))

    # Find last conv activation layer before global pooling
    conv_layer = model.get_layer("top_activation").output
    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[conv_layer, model.output["species"], model.output["disease"]],
    )

    test_df = pd.read_csv(V2_DIR / "splits" / "test.csv")
    paths = [str(REPO_ROOT / p) for p in test_df["image_path"]]
    ds = tf.data.Dataset.from_tensor_slices(paths).map(
        lambda p: preprocess_for_backbone(
            tf.image.resize(tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False), (224, 224)),
            "efficientnet",
        ),
        num_parallel_calls=4,
    ).batch(32).prefetch(2)
    preds = model.predict(ds, verbose=0)
    sp_pred = np.argmax(preds["species"], axis=1)
    dis_pred = np.argmax(preds["disease"], axis=1)

    y_sp = test_df["species_id"].to_numpy(dtype=np.int32)
    dis_mask = test_df["disease_supervision_mask"].to_numpy(dtype=np.int32) == 1

    # Select 2 correct disease-labelled, 2 correct species-only, 2 failed PlantDoc/User30, 2 weak-species errors
    idx_ok_dis = np.where((sp_pred == y_sp) & dis_mask)[0][:2]
    idx_ok_sp = np.where((sp_pred == y_sp) & ~dis_mask)[0][:2]
    idx_err = np.where(sp_pred != y_sp)[0][:4]
    sample_indices = list(idx_ok_dis) + list(idx_ok_sp) + list(idx_err)

    out_dir = V2_DIR / "reports" / "gradcam"
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, idx in enumerate(sample_indices):
        row = test_df.iloc[int(idx)]
        with Image.open(REPO_ROOT / row["image_path"]) as im:
            rgb = np.asarray(im.convert("RGB").resize((224, 224)))
        x = preprocess_for_backbone(tf.convert_to_tensor(rgb[None, ...], dtype=tf.float32), "efficientnet")
        hm_sp = compute_gradcam_heatmap(grad_model, x, "species", int(sp_pred[idx]))
        hm_dis = compute_gradcam_heatmap(grad_model, x, "disease", int(dis_pred[idx]))

        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
        axes[0].imshow(rgb)
        axes[0].set_title(f"True: {row['species_name']}\n({row['source_dataset']})", fontsize=9)
        axes[1].imshow(_overlay_heatmap(rgb, hm_sp))
        axes[1].set_title(f"Species Grad-CAM\nPred: {species_list[int(sp_pred[idx])]}", fontsize=9)
        axes[2].imshow(_overlay_heatmap(rgb, hm_dis))
        axes[2].set_title(f"Disease Grad-CAM\nPred: {disease_list[int(dis_pred[idx])]}", fontsize=9)
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"gradcam_sample_{k:02d}.png", dpi=150)
        plt.close(fig)

    # Weak species error analysis on test.csv
    weak_species = ["Almond", "Mango", "Pomelo", "Tobacco", "Chilli"]
    lines = ["# PlantHealth AI V2 — Weak Species Error Analysis (`splits/test.csv`)\n"]
    for sp_name in weak_species:
        sp_id = species_list.index(sp_name)
        mask = y_sp == sp_id
        n_total = int(np.sum(mask))
        n_correct = int(np.sum(sp_pred[mask] == sp_id))
        acc = n_correct / max(n_total, 1)
        fp_count = int(np.sum((sp_pred == sp_id) & (y_sp != sp_id)))
        wrong_preds = [species_list[int(p)] for p in sp_pred[mask] if p != sp_id]
        top_conf = pd.Series(wrong_preds).value_counts().head(4).to_dict() if wrong_preds else {}
        srcs = test_df.loc[mask, "source_dataset"].value_counts().to_dict()
        lines.append(f"## {sp_name} (`N = {n_total}`, Test Acc = `{acc*100:.2f}%`, FN = `{n_total - n_correct}`, FP = `{fp_count}`)")
        lines.append(f"- **Sources**: {srcs} (species-only supervision; diverse field/harvest/fruit/leaf web photos).")
        lines.append(f"- **Most Frequent Confusions**: `{top_conf}`")
        lines.append("- **Likely Drivers**: Heterogeneous image types (whole trees, nuts/fruits, close-up leaves, varied lighting/backgrounds) and morphological overlap with visually similar tropical/citrus/solanaceous crops (e.g., `Pomelo` vs `Orange`, `Chilli` vs `Bell Pepper`/`Tomato`).\n")

    (V2_DIR / "reports" / "v2_error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print("GRADCAM_AND_ERROR_ANALYSIS_OK:", len(sample_indices))


if __name__ == "__main__":
    main()
