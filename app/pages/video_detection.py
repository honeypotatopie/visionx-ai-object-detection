"""Video Detection page for VisionX AI."""

from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from time import perf_counter

import cv2
import streamlit as st

from app.components.security import (
    ALLOWED_VIDEO_EXTENSIONS,
    MAX_PROCESSED_FRAMES_CAP,
    MAX_VIDEO_BYTES,
    MAX_VIDEO_DURATION_SEC,
    MAX_VIDEO_HEIGHT,
    MAX_VIDEO_WIDTH,
    detections_csv,
    get_dashboard_detector,
    report_processing_error,
    inspect_video_metadata,
    open_output_video_writer,
    sanitize_filename,
    validate_video_upload,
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
    style_plotly_figure,
)
from src.analytics import (
    build_class_distribution_chart,
    build_detection_timeline,
    compute_summary_metrics,
    detections_to_dataframe,
)
from src.contracts import DetectionResult, VisionXError
from src.video_processor import VideoProcessor


def render() -> None:
    """Render the Video Detection workflow page."""
    render_page_header(
        "Video Detection",
        "Choose a sampling interval, follow detection progress and export an annotated clip.",
        badges=[("Frame sampling", "info")],
    )

    selected_model = st.session_state.get("visionx_selected_model")
    conf_threshold = float(st.session_state.get("visionx_conf_threshold", 0.25))

    if not selected_model:
        st.warning(
            "No trusted model weights found in `models/`. Place a local `.pt` or `.onnx` weight file "
            "inside `models/` before running detection."
        )
        return

    uploaded_video = st.file_uploader(
        "Upload a video file",
        max_upload_size=MAX_VIDEO_BYTES // (1024 * 1024),
        type=[ext.lstrip(".") for ext in ALLOWED_VIDEO_EXTENSIONS],
        on_change=set_last_result,
        args=("video", None),
        help=(
            f"Supported: {', '.join(ALLOWED_VIDEO_EXTENSIONS)} | "
            f"Max size: {MAX_VIDEO_BYTES // (1024 * 1024)} MB | "
            f"Max duration: {MAX_VIDEO_DURATION_SEC:.0f}s | "
            f"Max resolution: {MAX_VIDEO_WIDTH}x{MAX_VIDEO_HEIGHT} px."
        ),
    )

    ctrl1, ctrl2 = st.columns(2)
    with ctrl1:
        frame_stride = st.slider(
            "Frame Stride (process every N-th frame)",
            min_value=1,
            max_value=15,
            value=2,
            step=1,
        )
    with ctrl2:
        max_frames = st.slider(
            "Max Processed Frames",
            min_value=10,
            max_value=MAX_PROCESSED_FRAMES_CAP,
            value=120,
            step=10,
        )

    if uploaded_video is not None:
        safe_name = sanitize_filename(uploaded_video.name, fallback="uploaded_video.mp4")
        try:
            suffix = validate_video_upload(safe_name, uploaded_video.size)
        except VisionXError as exc:
            st.error(f"Invalid video upload: {exc}")
            return
        st.caption(
            f"Selected `{safe_name}` · {uploaded_video.size / (1024 * 1024):.2f} MB · "
            "Stored only in a temporary folder deleted immediately after processing."
        )

        if safe_name.lower().endswith((".mp4", ".webm")):
            with st.expander("Source video preview"):
                mime = "video/webm" if suffix == ".webm" else "video/mp4"
                st.video(uploaded_video.getvalue(), format=mime)
                st.caption("Playback depends on browser codec support.")
        if st.button("Process Video", type="primary"):
            progress_bar = st.progress(0.0, text="Validating video metadata...")
            preview_slot = st.empty()
            status_slot = st.empty()

            frame_results: list[DetectionResult] = []

            try:
                with tempfile.TemporaryDirectory(prefix="visionx_video_") as tmp_dir_str, ExitStack() as media:
                    tmp_dir = Path(tmp_dir_str)
                    input_path = tmp_dir / f"input{suffix}"
                    input_path.write_bytes(uploaded_video.getvalue())

                    meta = inspect_video_metadata(input_path)
                    estimated_total = max_frames
                    if meta.frame_count is not None:
                        estimated_total = min(
                            max_frames,
                            max(1, (meta.frame_count + frame_stride - 1) // frame_stride),
                        )

                    effective_fps = (
                        (meta.fps / frame_stride) if (meta.fps is not None and meta.fps > 0) else 10.0
                    )
                    detector = get_dashboard_detector(selected_model)
                    processor = VideoProcessor(detector)

                    writer, out_path, output_mime = open_output_video_writer(
                        tmp_dir,
                        width=meta.width,
                        height=meta.height,
                        fps=effective_fps,
                    )
                    media.callback(writer.release)
                    output_name = f"{Path(safe_name).stem}_detected{out_path.suffix}"

                    last_frame = None
                    processing_start = perf_counter()
                    for idx, processed in enumerate(
                        processor.process_video(
                            input_path,
                            conf_threshold=conf_threshold,
                            frame_stride=frame_stride,
                            max_frames=max_frames,
                            annotate=True,
                        ),
                        start=1,
                    ):
                        res = processed.result
                        # Preserve original uploaded basename instead of temp filename
                        if "source" in res:
                            res = {
                                **res,
                                "source": {**res["source"], "source_name": safe_name},
                            }
                        frame_results.append(res)

                        if processed.annotated_frame is not None:
                            last_frame = processed.annotated_frame
                            ann_bgr = cv2.cvtColor(processed.annotated_frame, cv2.COLOR_RGB2BGR)
                            writer.write(ann_bgr)
                            preview_slot.image(
                                processed.annotated_frame,
                                caption=f"Processing frame {res['source'].get('frame_index')} "
                                f"({idx}/{estimated_total}) — {res['total_objects']} object(s)",
                                width="stretch",
                            )

                        ratio = min(1.0, idx / estimated_total)
                        progress_bar.progress(
                            ratio,
                            text=f"Processed {idx} frame(s) ({res['total_objects']} objects on current frame)",
                        )

                    media.close()
                    processing_seconds = perf_counter() - processing_start
                    output_bytes = out_path.read_bytes()
                    if last_frame is None or not output_bytes:
                        raise VisionXError("No annotated video was produced.")

                    # Keep one small preview for browsers without an MP4V or MJPG decoder.
                    height, width = last_frame.shape[:2]
                    if max(height, width) > 960:
                        scale = 960 / max(height, width)
                        last_frame = cv2.resize(
                            last_frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                            interpolation=cv2.INTER_AREA,
                        )

                    record_detection_results(frame_results)
                    set_last_result(
                        "video",
                        {
                            "filename": safe_name,
                            "model_name": selected_model,
                            "output_name": output_name,
                            "output_mime": output_mime,
                            "video_bytes": output_bytes,
                            "preview_rgb": last_frame,
                            "results": frame_results,
                            "meta": {
                                "width": meta.width,
                                "height": meta.height,
                                "fps": meta.fps,
                                "processing_seconds": processing_seconds,
                                "duration_sec": meta.duration_sec,
                                "frame_stride": frame_stride,
                                "max_frames": max_frames,
                            },
                        },
                    )
                    preview_slot.empty()
                    progress_bar.progress(1.0, text=f"Completed: {len(frame_results)} frame(s) processed.")
                    status_slot.success(f"Finished processing `{safe_name}` ({len(frame_results)} frames).")
            except Exception as exc:
                progress_bar.empty()
                preview_slot.empty()
                report_processing_error("Video processing", exc)
                return

    last = get_last_result("video")
    if last is None:
        if uploaded_video is None:
            render_empty_state(
                "Video preview and results",
                "Choose a clip up to 100 MB and two minutes. Process Video shows the sampled frames as they are analyzed.",
            )
        return

    results: list[DetectionResult] = last["results"]
    metrics = compute_summary_metrics(results)
    df = detections_to_dataframe(results)
    meta_info = last["meta"]

    avg_conf = f"{metrics['avg_confidence']:.1%}" if metrics["avg_confidence"] is not None else "—"
    avg_ms = (
        f"{metrics['avg_inference_time'] * 1000:.1f} ms"
        if metrics["avg_inference_time"] is not None
        else "—"
    )
    elapsed = meta_info["processing_seconds"]
    processing_fps = f"{len(results) / elapsed:.1f}" if elapsed > 0 else "—"

    render_kpi_row(
        [
            ("Frames Processed", str(metrics["total_frames"]), f"Stride {meta_info['frame_stride']}"),
            ("Total Detections", str(metrics["total_detections"]), f"Model: {last['model_name']}"),
            ("Unique Classes", str(metrics["unique_classes"]), "Across video"),
            ("Avg Confidence", avg_conf, "Mean score"),
            ("Avg Inference Time", avg_ms, "Per processed frame"),
            ("Processing FPS", processing_fps, "Includes decoding, preview and encoding"),
        ]
    )
    if metrics["estimated_fps"] is not None:
        st.caption(f"Estimated inference throughput: {metrics['estimated_fps']:.1f} FPS (model calls only).")

    st.markdown('<div class="vx-section-title">Annotated Video Output</div>', unsafe_allow_html=True)
    with st.expander("Preview the last annotated frame"):
        st.image(last["preview_rgb"], width="stretch")
    if last["output_mime"] == "video/mp4":
        st.video(last["video_bytes"], format="video/mp4")
        st.caption(
            "If your browser cannot play MPEG-4 (`mp4v`), use the frame preview or download the video."
        )
    else:
        st.info(
            "Output was encoded with MJPG (`.avi`) fallback. Use the Download button below to view it locally."
        )

    stem = Path(last["filename"]).stem
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label=f"Download Video ({Path(last['output_name']).suffix.upper().lstrip('.')})",
            data=last["video_bytes"],
            file_name=last["output_name"],
            mime=last["output_mime"],
            width="stretch",
        )
    with dl2:
        st.download_button(
            label="Download Detections (CSV)",
            data=detections_csv(df),
            file_name=f"{stem}_detections.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl3:
        st.download_button(
            label="Download Results (JSON)",
            data=json.dumps(results, indent=2).encode("utf-8"),
            file_name=f"{stem}_detections.json",
            mime="application/json",
            width="stretch",
        )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(
            style_plotly_figure(build_class_distribution_chart(df), height=320),
            width="stretch",
        )
    with chart_col2:
        st.plotly_chart(
            style_plotly_figure(build_detection_timeline(results), height=320),
            width="stretch",
        )

    if not df.empty:
        with st.expander("Frame-Level Detections Table"):
            st.dataframe(df, width="stretch", hide_index=True)


render()
