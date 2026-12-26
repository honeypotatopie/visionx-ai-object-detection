"""Live Webcam Detection page for VisionX AI."""

from __future__ import annotations

import json
import os
from html import escape

import streamlit as st

from app.components.controls import render_settings
from app.components.live_dashboard import render_browser_stream
from app.components.cloud_model import NO_MODEL
from app.components.security import (
    list_available_models,
    decode_uploaded_image,
    encode_rgb_image_png,
    get_dashboard_detector,
    report_processing_error,
)
from app.components.state import (
    clear_detection_history,
    get_last_result,
    record_detection_results,
    set_last_result,
    stop_live_processor,
)
from app.components.theme import (
    render_empty_state,
    render_kpi_row,
)
from src.analytics import compute_summary_metrics, detections_to_dataframe
from src.contracts import DetectionResult
from src.image_processor import ImageProcessor
from src.webcam import WebcamStreamProcessor


def _snapshot_changed() -> None:
    st.session_state["vx_new_snapshot"] = True


def _render_browser_camera_tab(selected_model: str, conf_threshold: float) -> None:

    enable_browser_cam = st.checkbox(
        "Enable browser camera capture (requires your browser permission)",
        value=False,
        key="vx_enable_browser_cam",
    )
    if not enable_browser_cam:
        render_empty_state(
            "Browser camera is disabled",
            "Check the box above only when you want to grant browser camera access and take a snapshot.",
        )
        return

    snapshot = st.camera_input(
        "Capture a frame to run YOLO detection", key="vx_browser_snapshot", on_change=_snapshot_changed,
    )
    if st.session_state.pop("vx_new_snapshot", False) and snapshot is not None:
        try:
            rgb_image = decode_uploaded_image("browser_webcam.jpg", snapshot.getvalue())
            with st.spinner(f"Running '{selected_model}' on snapshot..."):
                detector = get_dashboard_detector(selected_model)
                processor = ImageProcessor(detector)
                processed = processor.process_image(
                    rgb_image,
                    input_color_space="RGB",
                    conf_threshold=conf_threshold,
                    source_name="browser_webcam_snapshot",
                    annotate=True,
                )
            if processed.annotated_frame is None:
                st.error("Failed to generate annotated snapshot.")
                return
            png_bytes = encode_rgb_image_png(processed.annotated_frame)
            processed.result["source"]["source_type"] = "webcam"
            record_detection_results(processed.result)
            set_last_result(
                "webcam",
                {
                    "mode": "Browser Snapshot",
                    "model_name": selected_model,
                    "original_rgb": rgb_image,
                    "annotated_rgb": processed.annotated_frame,
                    "png_bytes": png_bytes,
                    "results": [processed.result],
                },
            )
        except Exception as exc:
            report_processing_error("Snapshot detection", exc)


def _render_server_camera_tab(selected_model: str, conf_threshold: float) -> None:
    st.warning(
        "**Local Host Server Only:** `WebcamStreamProcessor` uses `cv2.VideoCapture(index)`, which opens the "
        "camera attached to the **machine running the Streamlit Python server** — **NOT** a remote user's browser webcam."
    )

    confirm_local = st.checkbox(
        "I confirm I am running VisionX AI locally and want to access the host computer's camera.",
        value=False,
        key="vx_confirm_local_cam",
    )

    c1, c2 = st.columns(2)
    with c1:
        camera_index = st.number_input(
            "Host Camera Index",
            min_value=0,
            max_value=4,
            value=0,
            step=1,
            disabled=not confirm_local,
        )
    with c2:
        max_frames = st.slider(
            "Max Capture Frames",
            min_value=1,
            max_value=60,
            value=10,
            step=1,
            disabled=not confirm_local,
        )

    if st.button("Start Local Capture", type="primary", disabled=not confirm_local):
        frame_slot = st.empty()
        progress = st.progress(0.0, text="Opening local host camera...")
        captured_results: list[DetectionResult] = []
        last_annotated = None

        try:
            detector = get_dashboard_detector(selected_model)
            webcam = WebcamStreamProcessor(detector, camera_index=int(camera_index))
            for idx, processed in enumerate(
                webcam.stream_frames(
                    conf_threshold=conf_threshold,
                    max_frames=int(max_frames),
                    annotate=True,
                ),
                start=1,
            ):
                captured_results.append(processed.result)
                last_annotated = processed.annotated_frame
                if last_annotated is not None:
                    frame_slot.image(
                        last_annotated,
                        caption=f"Local camera {camera_index} — frame {idx}/{max_frames} "
                        f"({processed.result['total_objects']} objects)",
                        width="stretch",
                    )
                progress.progress(idx / int(max_frames), text=f"Captured {idx}/{max_frames} frame(s)")

            progress.progress(1.0, text=f"Finished local capture ({len(captured_results)} frames). Camera released.")
            if captured_results and last_annotated is not None:
                record_detection_results(captured_results)
                set_last_result(
                    "webcam",
                    {
                        "mode": f"Local Host Camera {int(camera_index)}",
                        "model_name": selected_model,
                        "original_rgb": None,
                        "annotated_rgb": last_annotated,
                        "png_bytes": encode_rgb_image_png(last_annotated),
                        "results": captured_results,
                    },
                )
        except Exception as exc:
            progress.empty()
            report_processing_error("Local camera capture", exc)


def render() -> None:
    """Render the Live Webcam Detection page."""
    modes = {"Live browser stream": "Live stream", "Browser snapshot": "Snapshot"}
    if os.environ.get("VISIONX_ALLOW_HOST_CAMERA") == "1":
        modes["Local host camera"] = "Host camera"
    with st.container(key="vx_workspace"):
        left, right = st.columns([2, 1])
    with left:
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="bottom",
                          key="vx_titlebar"):
            heading = st.empty()
            mode = st.radio("Camera mode", list(modes), format_func=modes.get, horizontal=True,
                            label_visibility="collapsed", key="vx_camera_mode")
    streaming = mode == "Live browser stream"
    if not streaming:
        stop_live_processor()
    ctx = st.session_state.get("visionx_browser_stream") if streaming else None
    locked = bool(ctx and (ctx.state.playing or ctx.state.signalling))
    with right:
        analytics = st.empty()
        settings = st.container(key="vx_config")
        with settings:
            model = st.empty()
            render_settings(list_available_models(), locked=locked)
    selected_model = st.session_state.get("visionx_selected_model")
    if not selected_model:
        stop_live_processor()
        model.markdown("**Model & Inference**")
        heading.title("Live Webcam Detection")
        left.warning(NO_MODEL)
        return
    conf_threshold = float(st.session_state["visionx_conf_threshold"])
    heading.markdown(
        '<div class="vx-header"><div><h1>Live Webcam Detection</h1>'
        f'<p>{"Real-time server inference without recording." if streaming else "Capture and inspect individual frames."}</p>'
        f'</div><div class="vx-header-badges">{escape(selected_model)} · {st.session_state["visionx_imgsz"]}px</div></div>', unsafe_allow_html=True,
    )
    if streaming:
        render_browser_stream(selected_model, conf_threshold, left, analytics, settings, model, locked)
        return
    model.markdown("**Model & Inference**")
    settings.button("Reset Session Data", on_click=clear_detection_history, width="stretch")
    with left:
        _capture(mode, selected_model, conf_threshold)


def _capture(mode: str, selected_model: str, conf_threshold: float) -> None:
    if mode == "Browser snapshot":
        _render_browser_camera_tab(selected_model, conf_threshold)
    else:
        _render_server_camera_tab(selected_model, conf_threshold)

    last = get_last_result("webcam")
    if last is not None:
        st.markdown('<div class="vx-section-title">Latest Webcam Result</div>', unsafe_allow_html=True)
        results: list[DetectionResult] = last["results"]
        metrics = compute_summary_metrics(results)
        avg_conf = f"{metrics['avg_confidence']:.1%}" if metrics["avg_confidence"] is not None else "—"
        avg_ms = (
            f"{metrics['avg_inference_time'] * 1000:.1f} ms"
            if metrics["avg_inference_time"] is not None
            else "—"
        )
        render_kpi_row(
            [
                ("Capture Mode", last["mode"], f"Model: {last['model_name']}"),
                ("Frames", str(metrics["total_frames"]), "Captured"),
                ("Total Objects", str(metrics["total_detections"]), "Detected"),
                ("Avg Confidence", avg_conf, "Mean score"),
                ("Avg Latency", avg_ms, "Per frame"),
            ]
        )

        if last["original_rgb"] is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Original Snapshot (RGB)**")
                st.image(last["original_rgb"], width="stretch")
            with col2:
                st.markdown("**Annotated Result (RGB)**")
                st.image(last["annotated_rgb"], width="stretch")
        else:
            st.image(last["annotated_rgb"], caption="Last Captured Frame (RGB)", width="stretch")

        dl1, dl2, _ = st.columns([1.2, 1.2, 2.6])
        with dl1:
            st.download_button(
                "Download Frame (PNG)",
                data=last["png_bytes"],
                file_name="webcam_detected.png",
                mime="image/png",
                width="stretch",
            )
        with dl2:
            st.download_button(
                "Download Results (JSON)",
                data=json.dumps(results, indent=2).encode("utf-8"),
                file_name="webcam_detections.json",
                mime="application/json",
                width="stretch",
            )

        df = detections_to_dataframe(results)
        if not df.empty:
            st.dataframe(df, width="stretch", hide_index=True)


with st.container(key="vx_camera_page"):
    render()
