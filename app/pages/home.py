"""Dashboard Home page for VisionX AI."""

from __future__ import annotations

import streamlit as st

from app.components.cloud_model import CLOUD_MODEL
from app.components.security import list_available_models
from app.components.state import get_detection_history
from app.components.theme import (
    render_empty_state,
    render_kpi_row,
    render_page_header,
    style_plotly_figure,
)
from src.analytics import (
    build_class_distribution_chart,
    compute_summary_metrics,
    detections_to_dataframe,
)


def _nav_link(page_key: str, label: str, icon: str) -> None:
    pages = st.session_state.get("visionx_pages", {})
    page = pages.get(page_key)
    if page is not None:
        st.page_link(page, label=label, icon=icon, width="stretch")


def render() -> None:
    """Render the VisionX AI Dashboard Home page."""
    selected_model = st.session_state.get("visionx_selected_model")
    conf_threshold = float(st.session_state.get("visionx_conf_threshold", 0.25))
    count = len(list_available_models())
    source = CLOUD_MODEL if selected_model == CLOUD_MODEL else f"{count} local model{'s' if count != 1 else ''}"
    status = f"{source} · Confidence ≥ {conf_threshold:.2f}" if selected_model else "No model configured"
    render_page_header(
        "Welcome to VisionX AI",
        "Monitor a live camera or inspect saved media. Review detections across this session.",
        badges=[("Dashboard Home", "info"), (status, "ok" if selected_model else "warn")],
    )
    history = get_detection_history()
    metrics = compute_summary_metrics(history)

    avg_conf_str = f"{metrics['avg_confidence']:.1%}" if metrics["avg_confidence"] is not None else "—"
    avg_ms_str = (
        f"{metrics['avg_inference_time'] * 1000:.1f} ms"
        if metrics["avg_inference_time"] is not None
        else "—"
    )
    fps_str = f"{metrics['estimated_fps']:.1f}" if metrics["estimated_fps"] is not None else "—"

    st.markdown('<div class="vx-section-title">Session overview</div>', unsafe_allow_html=True)
    render_kpi_row(
        [
            ("Frames Processed", str(metrics["total_frames"]), "In session history"),
            ("Total Objects", str(metrics["total_detections"]), "Sum across frames"),
            ("Unique Classes", str(metrics["unique_classes"]), "Distinct detected labels"),
            ("Avg Confidence", avg_conf_str, "Mean score [0–100%]"),
            ("Avg Latency", avg_ms_str, "Inference time per frame"),
            ("Estimated FPS", fps_str, "From avg inference time"),
        ]
    )

    st.markdown('<div class="vx-section-title">Start working</div>', unsafe_allow_html=True)
    cards = [
        ("webcam", "Live Webcam", "videocam", "Track objects and watch detections as they happen.", "Open camera"),
        ("image", "Image Detection", "image", "Compare a photo with its annotated result.", "Inspect image"),
        ("video", "Video Detection", "movie", "Process a clip and export the annotated frames.", "Analyze video"),
        ("analytics", "Analytics", "monitoring", "Filter session results and export detection history.", "View analytics"),
    ]
    with st.container(key="vx_shortcuts"):
        for col, (key, title, icon, desc, label) in zip(st.columns(4), cards):
            with col:
                st.markdown(
                    f'<div class="vx-action-card"><p class="vx-action-title">{title}</p>'
                    f'<p class="vx-action-desc">{desc}</p></div>', unsafe_allow_html=True,
                )
                _nav_link(key, label, f":material/{icon}:")

    st.markdown('<div class="vx-section-title">Recent activity</div>', unsafe_allow_html=True)
    if not history:
        render_empty_state(
            "No detections recorded yet",
            "Start a detection to see class counts and your latest 15 results.",
        )
    else:
        df = detections_to_dataframe(history)
        left, right = st.columns([1.2, 1.0])
        with left:
            fig = style_plotly_figure(build_class_distribution_chart(df), height=320)
            st.plotly_chart(fig, width="stretch")
        with right:
            if df.empty:
                render_empty_state(
                    "Frames processed with 0 objects",
                    "Try lowering the confidence threshold in Settings or testing another image/video.",
                )
            else:
                st.dataframe(
                    df.tail(15).iloc[::-1],
                    width="stretch",
                    hide_index=True,
                )

    with st.expander("Server processing and data handling"):
        st.markdown(
            "- **Server inference:** The Streamlit host processes uploads and camera frames. "
            "Hugging Face supplies only the private checkpoint.\n"
            "- **Trusted models only:** Choose weights inside `models/` or the configured private "
            "YOLO11n checkpoint. Cloud weights are verified against the pinned SHA-256 before loading.\n"
            "- **Thread-safe caching:** Shared detectors serialize predictions. Each live stream owns its tracker.\n"
            "- **Color-space contract:** `ObjectDetector`, `VideoProcessor`, and `WebcamStreamProcessor` operate in "
            "**BGR `uint8`**; `ImageProcessor.process_image()` defaults to **RGB** and `ProcessedFrame.annotated_frame` "
            "is always **RGB `uint8`** for direct `st.image()` rendering.\n"
            "- **Temporary storage:** Video uploads live only in `tempfile.TemporaryDirectory` during processing and "
            "are deleted automatically afterward."
        )


render()
