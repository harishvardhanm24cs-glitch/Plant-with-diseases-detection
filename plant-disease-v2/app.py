"""PlantHealth AI V2 — Multi-Task Plant Species & Leaf Disease Streamlit Application."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

V2_DIR = Path(__file__).resolve().parent
if str(V2_DIR) not in sys.path:
    sys.path.insert(0, str(V2_DIR))

from src.inference_v2 import (  # noqa: E402
    InvalidImageError,
    run_v1_comparison,
    run_v2_inference,
    validate_and_load_image,
)
from src.model_loader import V2Bundle, is_v1_available, load_v1_comparison_bundle, load_v2_bundle  # noqa: E402
from src.ui_components import build_catalogue_dataframe, inject_v2_styles  # noqa: E402


st.set_page_config(
    page_title="PlantHealth AI V2",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_v2_styles()


@st.cache_resource(show_spinner="Loading PlantHealth AI V2 model and calibration...")
def get_v2_bundle() -> V2Bundle:
    return load_v2_bundle(V2_DIR)


@st.cache_resource(show_spinner="Loading V1 benchmark model for research comparison...")
def get_v1_bundle():
    return load_v1_comparison_bundle(V2_DIR.parent)


def _init_state() -> None:
    defaults = {
        "uploader_nonce": 0,
        "last_result": None,
        "last_v1_result": None,
        "last_cache_key": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_analysis() -> None:
    st.session_state["uploader_nonce"] += 1
    st.session_state["last_result"] = None
    st.session_state["last_v1_result"] = None
    st.session_state["last_cache_key"] = None


def _render_prediction_view(mode: str, bundle: V2Bundle) -> None:
    is_disease_mode = mode == "Leaf Disease Analysis"
    st.markdown(
        f"""
        <div class="v2-card">
            <strong>{mode}</strong><br>
            <span style="color:#64748B;">
            {"Upload a clear photograph of a single plant leaf for species identification and compatible disease screening."
             if is_disease_mode else
             "Upload a clear photograph of a supported plant (leaf or plant part) to identify the crop species across 40 categories."}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Image Guidance & Scope", expanded=False):
        st.markdown(
            "- **Supported**: Clear, well-lit photographs of a single plant or leaf from the 40 supported crops.\n"
            "- **Disease analysis**: Requires a clear **leaf** photograph and is available only for the **14 disease-annotated crops**.\n"
            "- **Unsupported**: Seed disease diagnosis is unavailable; multiple plants, blurry photos, or unknown species may be rejected or misclassified."
        )

    col_up, col_ctrl = st.columns([3, 1])
    with col_up:
        uploaded = st.file_uploader(
            "Upload plant or leaf image (JPG, JPEG, PNG — max 15 MB)",
            type=["jpg", "jpeg", "png"],
            key=f"uploader_{mode}_{st.session_state['uploader_nonce']}",
        )
    with col_ctrl:
        st.write("")
        st.write("")
        if st.button("Reset", use_container_width=True):
            _reset_analysis()
            st.rerun()

    if uploaded is None:
        st.session_state["last_result"] = None
        st.session_state["last_v1_result"] = None
        st.session_state["last_cache_key"] = None
        st.info("Upload a JPG, JPEG, or PNG image to begin.")
        return

    try:
        raw_bytes = uploaded.getvalue()
        rgb_img, img_hash = validate_and_load_image(raw_bytes, uploaded.name)
    except InvalidImageError as exc:
        st.session_state["last_result"] = None
        st.session_state["last_v1_result"] = None
        st.error(f"Invalid or corrupted image: {exc}")
        return

    # Clear stale results whenever a different image or mode is active
    if st.session_state.get("last_result") and st.session_state["last_result"].get("image_sha256") != img_hash:
        st.session_state["last_result"] = None
        st.session_state["last_v1_result"] = None

    col_img, col_res = st.columns([1, 1.35], gap="large")
    with col_img:
        st.image(rgb_img, caption=f"Uploaded: {uploaded.name} ({rgb_img.size[0]}x{rgb_img.size[1]}px)", use_container_width=True)

    with col_res:
        leaf_confirmed = True
        if is_disease_mode:
            leaf_confirmed = st.checkbox(
                "I confirm this image shows a plant leaf (required safeguard before disease analysis)",
                value=False,
                key=f"leaf_confirm_{img_hash}",
            )
            if not leaf_confirmed:
                st.warning("Confirm that the uploaded image is a leaf to enable disease analysis, or switch to **Plant Identification**.")

        opt_col1, opt_col2 = st.columns(2)
        with opt_col1:
            enable_gradcam = st.checkbox("Show Grad-CAM attention", value=False, key=f"gradcam_{mode}_{img_hash}")
        with opt_col2:
            if is_v1_available(V2_DIR.parent):
                compare_v1 = st.checkbox("Research comparison: also run V1", value=False, key=f"v1cmp_{mode}_{img_hash}")
            else:
                compare_v1 = False
                st.caption("Standalone V2 mode (V1 benchmark not bundled)")

        analyze_disabled = is_disease_mode and not leaf_confirmed
        if st.button("Analyze Image", type="primary", disabled=analyze_disabled, use_container_width=True):
            cache_key = f"{img_hash}|{is_disease_mode}|{enable_gradcam}|{compare_v1}"
            with st.spinner("Running calibrated V2 inference..."):
                res = run_v2_inference(
                    bundle,
                    rgb_img,
                    image_sha256=img_hash,
                    enable_disease=is_disease_mode,
                    enable_gradcam=enable_gradcam,
                )
                st.session_state["last_result"] = res
                st.session_state["last_cache_key"] = cache_key
                if compare_v1:
                    v1_model, v1_classes, _ = get_v1_bundle()
                    st.session_state["last_v1_result"] = run_v1_comparison(v1_model, v1_classes, rgb_img)
                else:
                    st.session_state["last_v1_result"] = None

        res = st.session_state.get("last_result")
        if res is None or res.get("image_sha256") != img_hash:
            st.caption("Awaiting analysis — click **Analyze Image** above.")
            return

        status = res["status"]
        if status == "UNCERTAIN_SPECIES":
            st.markdown('<span class="v2-badge-warn">Uncertain / Rejected Input</span>', unsafe_allow_html=True)
            st.warning(
                f"{res['message']} "
                f"(Top candidate: {res['species']} at {res['species_confidence']*100:.1f}% calibrated confidence, "
                f"margin {res['species_margin']*100:.1f}%)."
            )
            st.caption("Definitive plant identification and disease diagnosis are withheld under frozen thresholds (conf >= 0.70, margin >= 0.15).")
        else:
            st.markdown('<span class="v2-badge-ok">Species Identified</span>', unsafe_allow_html=True)
            sci = f" (*{res['scientific_name']}*)" if res.get("scientific_name") else ""
            st.subheader(f"{res['species']}{sci}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Calibrated Confidence", f"{res['species_confidence']*100:.1f}%")
            m2.metric("Top-2 Margin", f"{res['species_margin']*100:.1f}%")
            m3.metric("Disease Support", "Supported (14 crops)" if res["disease_supported"] else "Species-only")

            st.markdown("**Top-3 Species Predictions**")
            st.dataframe(
                pd.DataFrame([
                    {"Species": r["species"], "Calibrated Confidence": f"{r['confidence']*100:.1f}%"}
                    for r in res["top3_species"]
                ]),
                hide_index=True,
                use_container_width=True,
            )

            if is_disease_mode:
                if not res["disease_supported"]:
                    st.info(
                        "Disease assessment is unavailable for this plant. "
                        "The current model supports species identification only."
                    )
                elif status == "ACCEPTED_COMPATIBLE":
                    badge = "v2-badge-ok" if res["health_status"] == "HEALTHY" else "v2-badge-err"
                    st.markdown(f'<span class="{badge}">Health Status: {res["health_status"]}</span>', unsafe_allow_html=True)
                    st.metric("Predicted Condition", res["disease"], delta=f"{res['disease_confidence']*100:.1f}% calibrated conf")
                    if res["top3_diseases"]:
                        st.markdown("**Top-3 Disease Candidates**")
                        st.dataframe(
                            pd.DataFrame([
                                {
                                    "Condition": d["disease"],
                                    "Calibrated Confidence": f"{d['confidence']*100:.1f}%",
                                    "Compatible with Species": "Yes" if d["compatible"] else "No",
                                }
                                for d in res["top3_diseases"]
                            ]),
                            hide_index=True,
                            use_container_width=True,
                        )
                else:
                    st.warning(res["message"])
            else:
                if res["disease_supported"]:
                    st.caption(
                        f"Disease screening is available for **{res['species']}** "
                        f"({len(res['compatible_diseases'])} conditions) — switch to **Leaf Disease Analysis** with a leaf photo."
                    )
                else:
                    st.caption("Note: This crop is species-only in V2; disease assessment is unavailable.")

        if enable_gradcam and res.get("gradcam_species") is not None:
            st.markdown("---")
            st.markdown("**Model Attention Visualization (Grad-CAM)**")
            st.caption("Visualizes regions driving the model's score; this is not a confirmed biological diagnosis of lesion location.")
            g_cols = st.columns(2 if res.get("gradcam_disease") is not None else 1)
            g_cols[0].image(res["gradcam_species"], caption=f"Species Attention ({res['species']})", use_container_width=True)
            if res.get("gradcam_disease") is not None:
                g_cols[1].image(res["gradcam_disease"], caption=f"Disease Attention ({res['disease']})", use_container_width=True)

        v1_res = st.session_state.get("last_v1_result")
        if v1_res is not None:
            st.markdown("---")
            st.markdown("**Research Comparison: PlantHealth AI V1 (38-Class PlantVillage ResNet50)**")
            st.caption("V1 covers 14 PlantVillage crops only and does not support the 26 new crops or calibrated OOD rejection.")
            st.write(
                f"V1 Raw Output: `{v1_res['raw_label']}` -> **{v1_res['species']} / {v1_res['disease']}** "
                f"(uncalibrated softmax `{v1_res['confidence']*100:.1f}%`)."
            )


def _render_performance_view() -> None:
    reports_dir = V2_DIR / "reports"
    final_m = json.loads((reports_dir / "v2_final_test_metrics.json").read_text(encoding="utf-8"))
    cal_m = json.loads((reports_dir / "v2_calibration_results.json").read_text(encoding="utf-8"))
    ood_corr_path = reports_dir / "v2_ood_evaluation_corrected.json"
    ood_corr = json.loads(ood_corr_path.read_text(encoding="utf-8")) if ood_corr_path.exists() else None
    comp_df = pd.read_csv(reports_dir / "v1_vs_v2_comparison.csv")

    t = final_m["v2"]["test"]
    st.subheader("Independent Held-Out Test Performance (`splits/test.csv`, N = 7,982)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Species Test Accuracy", f"{t['species_metrics']['accuracy']*100:.2f}%", f"Macro F1: {t['species_metrics']['macro_f1']:.4f}")
    c2.metric("Disease Test Accuracy (Masked)", f"{t['disease_metrics_masked']['accuracy']*100:.2f}%", f"N = {t['disease_metrics_masked']['count']}")
    c3.metric("Joint Test Accuracy (Masked)", f"{t['joint_breakdown_masked']['both_correct']*100:.2f}%", f"Top-3 Species: {t['species_top3_acc']*100:.2f}%")
    c4.metric("Accepted Species Accuracy", f"{t['accepted_species_acc']*100:.2f}%", f"Coverage: {t['accepted_coverage']*100:.2f}%")
    st.caption(
        f"End-to-end correct accepted rate: {t['end_to_end_species_correct_rate']*100:.2f}% | "
        f"Species 95% CI: {t['species_acc_ci95']}. "
        "Note: Conditional accepted accuracy excludes rejected low-confidence samples and is reported alongside coverage."
    )

    st.subheader("V1 vs. V2 Fair Comparison Across Partitions")
    st.dataframe(comp_df, hide_index=True, use_container_width=True)
    st.caption(
        "Partitions: `test` (independent V2 split), `protected_v1_test` (PlantVillage V1 holdout), "
        "`protected_plantdoc_test` (official PlantDoc test), `protected_regression_eval` (150-image regression check, not pristine)."
    )

    if ood_corr is not None:
        st.subheader("Calibration & Corrected OOD Rejection Summary")
        st.write(
            f"- **Temperature Scaling (`splits/val.csv`)**: Species `T={cal_m['temperature_species']}` (ECE `{cal_m['species_uncalibrated']['ece']:.4f}` -> `{cal_m['species_calibrated']['ece']:.4f}`), "
            f"Disease `T={cal_m['temperature_disease']}` (ECE `{cal_m['disease_uncalibrated']['ece']:.4f}` -> `{cal_m['disease_calibrated']['ece']:.4f}`).\n"
            f"- **Corrected OOD Test (`N = {ood_corr['corrected_ood_test_total']}`, excluding 200 supported `Sunflower` images)**: "
            f"Overall rejection **`{ood_corr['v2_corrected_overall_rejection_rate']*100:.1f}%`** (`FAR {ood_corr['v2_corrected_overall_far']*100:.1f}%`), "
            f"Non-plant **`{ood_corr['by_ood_type_corrected']['non_plant_object']['v2_rejection_rate']*100:.1f}%`**, "
            f"Seeds **`{ood_corr['by_ood_type_corrected']['agricultural_seed']['v2_rejection_rate']*100:.1f}%`**, "
            f"Unknown flowers (`tulips`) **`{ood_corr['by_ood_type_corrected']['unknown_plant_species']['v2_rejection_rate']*100:.1f}%`** "
            f"(Energy AUROC `{ood_corr['ood_detection_auroc_auprc_corrected']['energy_score']['auroc']:.4f}`)."
        )

    tab1, tab2, tab3, tab4 = st.tabs(["Confusion Matrices", "Training Curves", "Calibration Reliability", "Per-Source Comparison"])
    with tab1:
        cm1, cm2 = st.columns(2)
        cm1.image(str(reports_dir / "v2_final_species_confusion_matrix.png"), use_container_width=True)
        cm2.image(str(reports_dir / "v2_final_disease_confusion_matrix.png"), use_container_width=True)
    with tab2:
        st.image(str(reports_dir / "v2_training_curves.png"), use_container_width=True)
    with tab3:
        st.image(str(reports_dir / "v2_reliability_diagrams.png"), use_container_width=True)
    with tab4:
        st.image(str(reports_dir / "v2_per_source_comparison.png"), use_container_width=True)


def _render_catalogue_view(bundle: V2Bundle) -> None:
    st.subheader("Supported Plants and Diseases (40 Crops, 21 Conditions)")
    df = build_catalogue_dataframe(bundle.species_classes, bundle.taxonomy, bundle.compatibility)
    f1, f2 = st.columns([2, 1])
    q = f1.text_input("Search plant, scientific name, or disease", "")
    filt = f2.selectbox("Filter by Disease Support", ["All (40)", "Disease-Supported (14)", "Species-Only (26)"])
    if filt == "Disease-Supported (14)":
        df = df[df["Disease Assessment"] == "Supported"]
    elif filt == "Species-Only (26)":
        df = df[df["Disease Assessment"] != "Supported"]
    if q.strip():
        ql = q.strip().lower()
        df = df[df.apply(lambda r: ql in " ".join(r.astype(str)).lower(), axis=1)]
    st.dataframe(df, hide_index=True, use_container_width=True)


def _render_about_view(bundle: V2Bundle) -> None:
    st.subheader("About PlantHealth AI V2 & Verified Limitations")
    st.markdown(
        f"""
        - **Promotion Status**: `PROMOTION_APPROVED_WITH_LIMITATIONS` (all 8 locked quantitative gates passed on held-out test sets).
        - **Architecture**: Multi-Task `EfficientNetB0` (`4,726,240` parameters), source-balanced training, masked disease supervision.
        - **Model Checksum (SHA-256)**: `{bundle.model_sha256}`
        - **Calibration & Thresholds**: `T_species = {bundle.calibration['temperature_species']}`, `T_disease = {bundle.calibration['temperature_disease']}`, `conf >= {bundle.calibration['species_conf_threshold']}`, `margin >= {bundle.calibration['species_margin_threshold']}`.
        - **Verified Limitations**:
          1. **26 species-only crops** (e.g., Mango, Coconut, Almond, Chilli, Tobacco, Sunflower) have no disease annotations; disease assessment is disabled for them.
          2. **Seed disease diagnosis is unsupported**; seed images are not diagnosed for pathology.
          3. **Unknown plant species** outside the 40-crop taxonomy are not guaranteed to be rejected (`69.5%` rejection on held-out `tulips` in corrected OOD test).
          4. **Field generalization variance**: Lower test F1 on mixed-imagery field crops such as `Almond` (`44.4%` test acc) and `Chilli` (`57.3%`).
          5. **Not a clinical/agronomic substitute**: Lab-to-field domain shift and calibrated softmax scores do not replace expert agricultural inspection.
        """
    )


def main() -> None:
    _init_state()
    st.markdown(
        """
        <div class="v2-header">
            <h1>🌿 PlantHealth AI V2</h1>
            <p>Multi-Task Agricultural Plant Identification (40 Crops) &amp; Compatible Leaf Disease Screening (21 Conditions)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        bundle = get_v2_bundle()
    except Exception as exc:
        st.error(f"Failed to load PlantHealth AI V2 model bundle: {exc}")
        return

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select Section",
            [
                "Plant Identification",
                "Leaf Disease Analysis",
                "Model Performance",
                "Supported Plants and Diseases",
                "About and Limitations",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.caption("V2 Default: Multi-Task EfficientNetB0")
        st.caption(f"Checkpoint: `{bundle.model_sha256[:12]}...`")

    if page in {"Plant Identification", "Leaf Disease Analysis"}:
        _render_prediction_view(page, bundle)
    elif page == "Model Performance":
        _render_performance_view()
    elif page == "Supported Plants and Diseases":
        _render_catalogue_view(bundle)
    else:
        _render_about_view(bundle)


if __name__ == "__main__":
    main()
