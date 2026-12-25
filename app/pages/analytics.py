"""Analytics dashboard page for VisionX AI."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app.components.security import detections_csv
from app.components.state import clear_detection_history, get_detection_history
from app.components.theme import (
    render_empty_state,
    render_kpi_row,
    render_page_header,
    style_plotly_figure,
)
from src.analytics import (
    build_class_distribution_chart,
    build_confidence_histogram,
    build_detection_timeline,
    compute_summary_metrics,
    detections_to_dataframe,
)
from src.contracts import DetectionResult


def render() -> None:
    """Render the Analytics page driven strictly by actual session detections."""
    render_page_header(
        "Detection Analytics",
        "Filter detections by source, class and confidence. Exports use the same filters.",
        badges=[("Session history", "info")],
    )

    history = get_detection_history()
    if not history:
        render_empty_state(
            "No detection data available yet",
            "Inspect an image, process a video or start the camera to populate this session.",
        )
        pages = st.session_state.get("visionx_pages", {})
        c1, c2, c3 = st.columns(3)
        if "image" in pages:
            with c1:
                st.page_link(pages["image"], label="Go to Image Detection", icon=":material/image:", width="stretch")
        if "video" in pages:
            with c2:
                st.page_link(pages["video"], label="Go to Video Detection", icon=":material/movie:", width="stretch")
        if "webcam" in pages:
            with c3:
                st.page_link(pages["webcam"], label="Go to Live Webcam", icon=":material/videocam:", width="stretch")
        return

    all_df = detections_to_dataframe(history)
    source_options = sorted({r.get("source", {}).get("source_type") for r in history if r.get("source", {}).get("source_type")})
    class_options = sorted(all_df["class_name"].dropna().unique().tolist()) if not all_df.empty else []

    f1, f2, f3 = st.columns([1.2, 1.8, 1.2])
    with f1:
        selected_sources = st.multiselect(
            "Filter Source Type",
            options=source_options,
            default=source_options,
        )
    with f2:
        selected_classes = st.multiselect(
            "Filter Classes",
            options=class_options,
            default=class_options,
        )
    with f3:
        min_conf = st.slider(
            "Minimum Confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
        )

    # Filter DetectionResult list to match selected sources, classes, and confidence
    filtered_results: list[DetectionResult] = []
    for res in history:
        src_type = res.get("source", {}).get("source_type")
        if selected_sources and src_type not in selected_sources:
            continue
        if not selected_sources and source_options:
            continue
        kept_dets = [
            det
            for det in res["detections"]
            if det["confidence"] >= min_conf
            and (not class_options or det["class_name"] in selected_classes)
        ]
        filtered_results.append(
            {
                **res,
                "detections": kept_dets,
                "total_objects": len(kept_dets),
            }
        )

    metrics = compute_summary_metrics(filtered_results)
    df = detections_to_dataframe(filtered_results)

    avg_conf_str = f"{metrics['avg_confidence']:.1%}" if metrics["avg_confidence"] is not None else "—"
    avg_ms_str = (
        f"{metrics['avg_inference_time'] * 1000:.1f} ms"
        if metrics["avg_inference_time"] is not None
        else "—"
    )
    fps_str = f"{metrics['estimated_fps']:.1f}" if metrics["estimated_fps"] is not None else "—"

    render_kpi_row(
        [
            ("Frames Analyzed", str(metrics["total_frames"]), "After active filters"),
            ("Total Objects", str(metrics["total_detections"]), "Filtered detections"),
            ("Unique Classes", str(metrics["unique_classes"]), "Distinct labels"),
            ("Avg Confidence", avg_conf_str, f"Min ≥ {min_conf:.2f}"),
            ("Avg Inference Time", avg_ms_str, "Per frame latency"),
            ("Estimated FPS", fps_str, "1 / avg inference time"),
        ]
    )

    st.subheader("Distribution and timeline")
    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(
            style_plotly_figure(build_class_distribution_chart(df), height=350),
            width="stretch",
        )
    with c_right:
        st.plotly_chart(
            style_plotly_figure(build_confidence_histogram(df), height=350),
            width="stretch",
        )

    st.plotly_chart(
        style_plotly_figure(build_detection_timeline(filtered_results), height=320),
        width="stretch",
    )

    if metrics["class_counts"]:
        st.markdown('<div class="vx-section-title">Detections by class</div>', unsafe_allow_html=True)
        class_summary_df = pd.DataFrame(
            [
                {
                    "class_name": name,
                    "count": count,
                    "share_pct": round(100.0 * count / metrics["total_detections"], 1),
                }
                for name, count in metrics["class_counts"].items()
            ]
        )
        st.dataframe(class_summary_df, width="stretch", hide_index=True)

    st.markdown('<div class="vx-section-title">Detection history</div>', unsafe_allow_html=True)
    if df.empty:
        st.info("No detections match the current filters.")
    else:
        st.dataframe(df, width="stretch", hide_index=True)

    dl1, dl2, dl3 = st.columns([1.2, 1.2, 1.6])
    with dl1:
        st.download_button(
            "Export Filtered CSV",
            data=detections_csv(df),
            file_name="visionx_analytics.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "Export Filtered JSON",
            data=json.dumps(filtered_results, indent=2).encode("utf-8"),
            file_name="visionx_analytics.json",
            mime="application/json",
            width="stretch",
        )
    with dl3:
        if st.button("Clear Session History", width="stretch"):
            clear_detection_history()
            st.rerun()


render()
