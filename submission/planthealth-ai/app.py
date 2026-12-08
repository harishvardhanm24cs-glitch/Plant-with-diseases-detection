"""PlantHealth AI — Streamlit Plant Disease Classification Demo."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image
import streamlit as st

from src.inference import (
    load_image_from_source,
    load_plant_artifacts,
    predict_plant_disease,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "plantdiseasemodel.h5"
CLASS_NAMES_PATH = ROOT / "class_names.json"
SUMMARY_PATH = ROOT / "reports" / "final_evaluation_summary.json"

VERIFIED_TEST_ACCURACY = "98.33%"
SUPPORTED_CLASSES_COUNT = 38


@st.cache_resource
def _cached_load(model_path_str: str, class_names_str: str, summary_str: str):
    return load_plant_artifacts(
        Path(model_path_str),
        Path(class_names_str),
        Path(summary_str),
    )


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F5F7F4;
        }
        .block-container {
            max-width: 1080px;
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        .ph-header {
            background-color: #FFFFFF;
            border: 1px solid #DDE5DD;
            border-left: 6px solid #174D35;
            border-radius: 12px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .ph-eyebrow {
            color: #397653;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }
        .ph-subtitle {
            color: #3D4B42;
            font-size: 0.98rem;
            line-height: 1.5;
            margin-top: 0.35rem;
            margin-bottom: 0.85rem;
        }
        .ph-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .ph-pill {
            background-color: #EEF4EF;
            color: #174D35;
            border: 1px solid #CFE0D4;
            border-radius: 999px;
            padding: 0.25rem 0.75rem;
            font-size: 0.82rem;
            font-weight: 600;
        }
        .ph-card {
            background-color: #FFFFFF;
            border: 1px solid #DDE5DD;
            border-radius: 12px;
            padding: 1.25rem 1.35rem;
            margin-bottom: 1rem;
        }
        .ph-card-title {
            color: #174D35;
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }
        .ph-status-healthy {
            display: inline-block;
            background-color: #E6F4EC;
            color: #174D35;
            border: 1px solid #B7DFC5;
            border-radius: 999px;
            padding: 0.25rem 0.8rem;
            font-size: 0.85rem;
            font-weight: 700;
        }
        .ph-status-diseased {
            display: inline-block;
            background-color: #FEF2F2;
            color: #991B1B;
            border: 1px solid #FECACA;
            border-radius: 999px;
            padding: 0.25rem 0.8rem;
            font-size: 0.85rem;
            font-weight: 700;
        }
        .ph-empty {
            background-color: #FFFFFF;
            border: 1px dashed #B9C9BE;
            border-radius: 12px;
            padding: 1.75rem 1.25rem;
            text-align: center;
            color: #4A5A50;
        }
        .ph-footer {
            text-align: center;
            color: #55665B;
            font-size: 0.82rem;
            margin-top: 1.5rem;
            padding-top: 0.75rem;
            border-top: 1px solid #DDE5DD;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0
    if "prediction_result" not in st.session_state:
        st.session_state["prediction_result"] = None
    if "prediction_file_digest" not in st.session_state:
        st.session_state["prediction_file_digest"] = None


def _reset_analysis() -> None:
    st.session_state["uploader_key"] += 1
    st.session_state["prediction_result"] = None
    st.session_state["prediction_file_digest"] = None


def main() -> None:
    st.set_page_config(
        page_title="PlantHealth AI | Plant Disease Classification",
        page_icon="🌿",
        layout="wide",
    )
    _inject_styles()
    _init_session_state()

    st.markdown('<div class="ph-header">', unsafe_allow_html=True)
    st.markdown(
        '<div class="ph-eyebrow">Agricultural Computer Vision · ResNet50 Transfer Learning</div>',
        unsafe_allow_html=True,
    )
    st.title("PlantHealth AI")
    st.markdown(
        '<p class="ph-subtitle">'
        "Upload a plant leaf photograph (JPG, JPEG, or PNG) to identify the crop species "
        "and detect disease symptoms across 38 PlantVillage categories."
        "</p>"
        f'<div class="ph-pill-row">'
        f'<span class="ph-pill">Model: ResNet50 (ImageNet Transfer Learning)</span>'
        f'<span class="ph-pill">PlantVillage Test Accuracy: {VERIFIED_TEST_ACCURACY}</span>'
        f'<span class="ph-pill">Supported Classes: {SUPPORTED_CLASSES_COUNT}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    try:
        model, class_names, mode = _cached_load(
            str(MODEL_PATH), str(CLASS_NAMES_PATH), str(SUMMARY_PATH)
        )
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Model artifact unavailable: {exc}")
        st.info(
            "Ensure `models/plantdiseasemodel.h5` and `class_names.json` are present, "
            "or run `python -m src.evaluate_models` after training."
        )
        return

    left_col, right_col = st.columns([1.0, 1.15], gap="large")

    img_arr = None
    file_digest = None
    upload_error = None

    with left_col:
        st.markdown('<div class="ph-card">', unsafe_allow_html=True)
        st.markdown('<div class="ph-card-title">1. Leaf Image Upload</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Choose a leaf image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            key=f"leaf_uploader_{st.session_state['uploader_key']}",
            help="Use a clear, well-lit photograph of a single plant leaf.",
        )

        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            file_digest = hashlib.sha256(raw_bytes).hexdigest()
            if st.session_state["prediction_file_digest"] != file_digest:
                st.session_state["prediction_result"] = None
                st.session_state["prediction_file_digest"] = file_digest

            try:
                img_arr = load_image_from_source(raw_bytes, filename=uploaded.name)
                st.image(
                    Image.fromarray(img_arr.astype("uint8")),
                    caption=f"Preprocessed preview (224x224 RGB) · {uploaded.name}",
                    use_container_width=True,
                )
            except ValueError as exc:
                upload_error = str(exc)
                st.error(f"Invalid or corrupted image file: {exc}")
        else:
            st.info("Supported formats: JPG, JPEG, PNG. Images are resized to 224x224 RGB.")

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            analyze_clicked = st.button(
                "Analyze Leaf",
                type="primary",
                use_container_width=True,
                disabled=(img_arr is None or upload_error is not None),
            )
        with btn_col2:
            st.button(
                "Reset",
                use_container_width=True,
                on_click=_reset_analysis,
                disabled=(uploaded is None and st.session_state["prediction_result"] is None),
            )
        st.markdown("</div>", unsafe_allow_html=True)

    if analyze_clicked and img_arr is not None:
        with st.spinner("Running ResNet50 inference on leaf image..."):
            st.session_state["prediction_result"] = predict_plant_disease(
                model, class_names, mode, img_arr
            )

    with right_col:
        result = st.session_state["prediction_result"]
        if upload_error is not None:
            st.markdown(
                '<div class="ph-empty">'
                "<strong>Unable to analyze file</strong><br/>"
                "Please upload a valid, uncorrupted JPG, JPEG, or PNG leaf image."
                "</div>",
                unsafe_allow_html=True,
            )
        elif result is None:
            prompt_msg = (
                "Click <strong>Analyze Leaf</strong> to run disease classification on your uploaded image."
                if img_arr is not None
                else "Upload a leaf image on the left to view species identification, health status, and model confidence."
            )
            st.markdown(
                f'<div class="ph-empty">'
                f"<strong>Ready for Leaf Analysis</strong><br/>{prompt_msg}"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            is_healthy = bool(result["is_healthy"])
            status_text = "Healthy" if is_healthy else "Diseased"
            status_cls = "ph-status-healthy" if is_healthy else "ph-status-diseased"
            conf_float = float(result["confidence"])

            st.markdown('<div class="ph-card">', unsafe_allow_html=True)
            st.markdown('<div class="ph-card-title">2. Analysis Results</div>', unsafe_allow_html=True)
            st.markdown(f'<span class="{status_cls}">Status: {status_text}</span>', unsafe_allow_html=True)
            st.subheader(f"{result['plant']} — {result['disease']}")

            m1, m2 = st.columns(2)
            m1.metric("Predicted Species", result["plant"])
            m2.metric("Prediction Confidence", f"{conf_float * 100:.2f}%")

            st.progress(
                min(max(conf_float, 0.0), 1.0),
                text=f"Softmax prediction confidence for this image: {conf_float * 100:.2f}%",
            )
            st.caption(
                f"Note: {conf_float * 100:.2f}% is the model's uncalibrated softmax score for this single image, "
                f"distinct from the {VERIFIED_TEST_ACCURACY} overall accuracy on the held-out PlantVillage test set."
            )

            st.markdown("**Top 3 Class Scores**")
            for idx, item in enumerate(result["top_3"], start=1):
                st.write(f"{idx}. `{item['class']}` — **{item['confidence'] * 100:.2f}%**")
            st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Model Information & Limitations", expanded=False):
        st.markdown(
            f"""
            - **Architecture & Weights**: ImageNet-pretrained `ResNet50` fine-tuned on PlantVillage (`38` classes, `224x224` RGB, `{mode}` preprocessing).
            - **Evaluated Performance**: **{VERIFIED_TEST_ACCURACY}** accuracy (`0.9807` macro F1) on the untouched held-out PlantVillage test split (`N = 8,145`).
            - **Lab-to-Field Domain Shift**: PlantVillage images were captured under controlled laboratory lighting with uniform backgrounds. Real-world field photos with variable lighting, shadows, occlusion, or cluttered backgrounds may reduce accuracy.
            - **No Treatment Advice**: Softmax confidence is not calibrated diagnostic certainty, and this tool does not provide agronomic or chemical treatment recommendations.
            """
        )

    st.markdown(
        '<div class="ph-footer">'
        "PlantHealth AI · Persevex AI Internship Project · ResNet50 Plant Disease Classification"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
