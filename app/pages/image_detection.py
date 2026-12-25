"""Image Detection page for VisionX AI."""

from __future__ import annotations

import json

import streamlit as st

from app.components.security import (
    ALLOWED_IMAGE_EXTENSIONS,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_DIMENSION,
    decode_uploaded_image,
    encode_rgb_image_png,
    get_dashboard_detector,
    report_processing_error,
    sanitize_filename,
)
from app.components.state import (
    get_last_result,
    record_detection_results,
    set_last_result,
)
from app.components.theme import (
    render_empty_state,
    render_kpi_row,
    render_page_header,
)
from src.analytics import compute_summary_metrics, detections_to_dataframe
from src.contracts import VisionXError
from src.image_processor import ImageProcessor


def render() -> None:
    """Render the Image Detection workflow page."""
    render_page_header(
        "Image Detection",
        "Compare the original with detected objects, then export the image or its data.",
        badges=[("Single frame", "info")],
    )

    selected_model = st.session_state.get("visionx_selected_model")
    conf_threshold = float(st.session_state.get("visionx_conf_threshold", 0.25))

    if not selected_model:
        st.warning(
            "No trusted model weights found in `models/`. Place a local `.pt` or `.onnx` weight file "
            "inside `models/` before running detection (automatic downloads are disabled)."
        )
        return

    uploaded_file = st.file_uploader(
        "Upload an image",
        max_upload_size=MAX_IMAGE_BYTES // (1024 * 1024),
        type=[ext.lstrip(".") for ext in ALLOWED_IMAGE_EXTENSIONS],
        on_change=set_last_result,
        args=("image", None),
        help=(
            f"Supported: {', '.join(ALLOWED_IMAGE_EXTENSIONS)} | "
            f"Max size: {MAX_IMAGE_BYTES // (1024 * 1024)} MB | "
            f"Max resolution: {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION} px."
        ),
    )

    if uploaded_file is not None:
        safe_name = sanitize_filename(uploaded_file.name, fallback="uploaded_image.png")
        try:
            rgb_image = decode_uploaded_image(safe_name, uploaded_file.getvalue())
        except VisionXError as exc:
            st.error(f"Invalid image upload: {exc}")
            return

        h, w = int(rgb_image.shape[0]), int(rgb_image.shape[1])
        st.caption(f"Loaded `{safe_name}` · {w}×{h} px · RGB uint8 · {uploaded_file.size / 1024:.1f} KB")

        run_col, _ = st.columns([1, 2])
        with run_col:
            run_clicked = st.button("Run Detection", type="primary", width="stretch")

        if run_clicked:
            with st.spinner(f"Loading '{selected_model}' and running detection..."):
                try:
                    detector = get_dashboard_detector(selected_model)
                    processor = ImageProcessor(detector)
                    processed = processor.process_image(
                        rgb_image,
                        input_color_space="RGB",
                        conf_threshold=conf_threshold,
                        source_name=safe_name,
                        annotate=True,
                    )
                    if processed.annotated_frame is None:
                        st.error("Annotation output was not generated.")
                        return
                    png_bytes = encode_rgb_image_png(processed.annotated_frame)
                    record_detection_results(processed.result)
                    set_last_result(
                        "image",
                        {
                            "filename": safe_name,
                            "model_name": selected_model,
                            "conf_threshold": conf_threshold,
                            "original_rgb": rgb_image,
                            "annotated_rgb": processed.annotated_frame,
                            "png_bytes": png_bytes,
                            "result": processed.result,
                        },
                    )
                except Exception as exc:
                    report_processing_error("Image detection", exc)
                    return
        elif get_last_result("image") is None:
            st.image(rgb_image, caption=f"Original Preview — {safe_name}", width="stretch")

    last = get_last_result("image")
    if last is None:
        if uploaded_file is None:
            render_empty_state(
                "Original and detection preview",
                "Choose an image up to 15 MB. Run Detection to see the two views side by side.",
            )
        return

    result = last["result"]
    metrics = compute_summary_metrics([result])
    avg_conf = f"{metrics['avg_confidence']:.1%}" if metrics["avg_confidence"] is not None else "—"
    render_kpi_row(
        [
            ("Total Objects", str(result["total_objects"]), f"Model: {last['model_name']}"),
            ("Unique Classes", str(metrics["unique_classes"]), "Distinct labels"),
            ("Avg Confidence", avg_conf, f"Threshold ≥ {last['conf_threshold']:.2f}"),
            ("Inference Time", f"{result['inference_time'] * 1000:.1f} ms", "Single-frame latency"),
        ]
    )

    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.markdown("**Original image**")
        st.image(last["original_rgb"], width="stretch")
    with col_ann:
        st.markdown("**Detection result**")
        st.image(last["annotated_rgb"], width="stretch")

    stem = last["filename"].rsplit(".", 1)[0]
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Download Annotated Image (PNG)",
            data=last["png_bytes"],
            file_name=f"{stem}_detected.png",
            mime="image/png",
            width="stretch",
        )
    with dl_col2:
        json_bytes = json.dumps(result, indent=2).encode("utf-8")
        st.download_button(
            label="Download Detection JSON",
            data=json_bytes,
            file_name=f"{stem}_detections.json",
            mime="application/json",
            width="stretch",
        )

    if result["total_objects"] == 0:
        st.info("No objects were detected at the threshold used for this run.")
    else:
        st.markdown('<div class="vx-section-title">Detected Objects</div>', unsafe_allow_html=True)
        df = detections_to_dataframe([result])
        st.dataframe(df, width="stretch", hide_index=True)

    with st.expander("Detection data (JSON)"):
        st.json(result)


render()
