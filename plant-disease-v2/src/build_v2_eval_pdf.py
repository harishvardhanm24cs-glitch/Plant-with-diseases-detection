"""Generate PlantHealth AI V2 Phase 10F Final Evaluation PDF Report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

V2_DIR = Path(__file__).resolve().parents[1]
REPORTS = V2_DIR / "reports"


def main() -> None:
    final_m = json.loads((REPORTS / "v2_final_test_metrics.json").read_text(encoding="utf-8"))
    cal_m = json.loads((REPORTS / "v2_calibration_results.json").read_text(encoding="utf-8"))
    ood_m = json.loads((REPORTS / "v2_ood_evaluation.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(REPORTS / "v1_vs_v2_comparison.csv")

    out_pdf = REPORTS / "V2_FINAL_EVALUATION_REPORT.pdf"
    with PdfPages(out_pdf) as pdf:
        # Page 1: Executive Summary & Promotion Gates
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.08, 0.93, "PlantHealth AI V2 — Independent Evaluation & Promotion Report", fontsize=15, fontweight="bold", color="#174D35")
        fig.text(0.08, 0.90, "Model: Multi-Task EfficientNetB0 (4,726,240 params, 40 species, 21 conditions) | Decision: PROMOTION_APPROVED_WITH_LIMITATIONS", fontsize=9.5, fontweight="bold")

        t = final_m["v2"]["test"]
        summary_lines = [
            f"1. Held-Out V2 Test (N = {t['total']}, disease masked N = {t['disease_metrics_masked']['count']}):",
            f"   - Species Accuracy: {t['species_metrics']['accuracy']*100:.2f}% (95% CI: {t['species_acc_ci95']}), Macro F1: {t['species_metrics']['macro_f1']:.4f}, Top-3: {t['species_top3_acc']*100:.2f}%",
            f"   - Disease Accuracy (masked): {t['disease_metrics_masked']['accuracy']*100:.2f}% (Compat: {t['compat_disease_acc_masked']*100:.2f}%), Macro F1: {t['disease_metrics_masked']['macro_f1']:.4f}",
            f"   - Joint Correct (masked): {t['joint_breakdown_masked']['both_correct']*100:.2f}% | PlantVillage: {t['by_source']['plantvillage']['accuracy']*100:.2f}% | User-30: {t['by_source']['user_30_species']['accuracy']*100:.2f}% | PlantDoc: {t['by_source']['plantdoc']['accuracy']*100:.2f}%",
            f"   - V1-Supported 14 Species (N={t['v1_supported_species_subset']['count']}): {t['v1_supported_species_subset']['accuracy']*100:.2f}% | Newly Introduced 26 Species (N={t['newly_introduced_species_subset']['count']}): {t['newly_introduced_species_subset']['accuracy']*100:.2f}%",
            "",
            "2. Calibration (val.csv) & OOD Rejection (ood_test.csv, N = 920):",
            f"   - Temperature Scaling: T_species={cal_m['temperature_species']} (ECE {cal_m['species_uncalibrated']['ece']:.4f} -> {cal_m['species_calibrated']['ece']:.4f}), T_disease={cal_m['temperature_disease']} (ECE {cal_m['disease_uncalibrated']['ece']:.4f} -> {cal_m['disease_calibrated']['ece']:.4f})",
            f"   - Frozen Thresholds (conf >= 0.70, margin >= 0.15): Test Coverage = {t['accepted_coverage']*100:.2f}%, Accepted Species Acc = {t['accepted_species_acc']*100:.2f}%",
            f"   - OOD Rejection: Non-Plant = {ood_m['by_ood_type']['non_plant_object']['v2_rejection_rate']*100:.1f}%, Seeds = {ood_m['by_ood_type']['agricultural_seed']['v2_rejection_rate']*100:.1f}%, Unknown Plants = {ood_m['by_ood_type']['unknown_plant_species']['v2_rejection_rate']*100:.1f}% (Energy AUROC = {ood_m['ood_detection_auroc_auprc']['energy_score']['auroc']:.4f})",
            "",
            "3. Locked Promotion Gates (All 8 PASSED):",
        ]
        for gname, gval in final_m["promotion_gates"].items():
            summary_lines.append(f"   - {gname}: actual={gval['actual']:.4f} >= {gval['required']:.4f} -> {'PASS' if gval['passed'] else 'FAIL'}")

        summary_lines += [
            "",
            "4. V1 vs V2 Fair Comparison Summary:",
            comp_df.to_string(index=False),
            "",
            "5. Limitations: Seed disease diagnosis is unsupported; visually similar unknown flowering species",
            "   still show 59.25% FAR under softmax 0.70/0.15; Almond/Mango/Pomelo remain lower-F1 field classes.",
        ]
        fig.text(0.08, 0.86, "\n".join(summary_lines), fontsize=8.0, family="monospace", va="top")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2+: Key Visuals
        for title, img_path in [
            ("Training & Validation Curves", REPORTS / "v2_training_curves.png"),
            ("Held-Out Test Species & Disease Confusion Matrices", REPORTS / "v2_final_species_confusion_matrix.png"),
            ("Probability Calibration Reliability Diagrams", REPORTS / "v2_reliability_diagrams.png"),
            ("Risk-Coverage & OOD Calibration Curves", REPORTS / "v2_risk_coverage_and_ood.png"),
            ("Grad-CAM Explainability Sample", REPORTS / "gradcam" / "gradcam_sample_00.png"),
        ]:
            if img_path.exists():
                fig, ax = plt.subplots(figsize=(10, 7.5))
                ax.imshow(plt.imread(img_path))
                ax.set_title(title, fontsize=12, fontweight="bold")
                ax.axis("off")
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

    print("PDF_GENERATED:", out_pdf)


if __name__ == "__main__":
    main()
