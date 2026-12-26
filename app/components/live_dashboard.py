"""Browser camera controls and live analytics. All Streamlit work stays on the UI thread."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from html import escape
from typing import Any
from functools import partial
import json
import os
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer

from app.components.cloud_model import CLOUD_MODEL, CloudModelError
from app.components.security import (
    cloud_model_ready, get_cloud_detector, report_processing_error, resolve_trusted_model_path,
)
from app.components.state import (
    clear_detection_history, get_live_registry, stop_live_processor, sync_live_history,
)
from app.components.theme import (
    render_object_cards_grid, style_plotly_figure,
)
from app.components.tracker import (
    DEFAULT_TRACK_THRESHOLD, TRACK_THRESHOLDS, LiveMetricsSnapshot, ObjectRegistry, TrackedObjectDetector,
)
from app.components.webrtc_processor import REQUESTED_CAMERA_FPS, LiveConfig, LiveDetectionVideoProcessor
from src.detector import ObjectDetector


def _camera_state_changed() -> None:
    # Runs on the Streamlit thread before the configuration widgets are rendered.
    state = st.session_state["visionx_browser_stream"].state
    if not state.playing and not state.signalling:
        stop_live_processor()


def _new_processor(
    source: Path | ObjectDetector, registry: ObjectRegistry, config: LiveConfig, track_threshold: float, tracking: bool,
) -> LiveDetectionVideoProcessor:
    # Only the verified cloud predictor and its lock can be shared across streams.
    detector = ObjectDetector(source) if isinstance(source, Path) else source
    tracker = TrackedObjectDetector(detector, track_threshold=track_threshold, tracking_enabled=tracking)
    return LiveDetectionVideoProcessor(tracker, registry, config, warm_up=True)


def _rtc_configuration() -> RTCConfiguration:
    servers = json.loads(os.environ.get("VISIONX_ICE_SERVERS", "[]"))
    if not isinstance(servers, list) or any(not isinstance(s, dict) or "urls" not in s for s in servers):
        raise ValueError("Invalid ICE server configuration")
    return RTCConfiguration(iceServers=servers)


_SERIES = (
    ("Detection timeline", (("Detections", "detections"), ("Active IDs", "active"))),
    ("Frames per second", (("Incoming", "incoming_fps"), ("Processing", "processing_fps"))),
    ("Latency (ms)", (("YOLO", "inference_ms"), ("Processing", "processing_ms"))),
)


def _charts(s: LiveMetricsSnapshot) -> None:
    # Construct and style the figures once per session. Only replace the bounded data arrays.
    figures = st.session_state.get("visionx_live_figures")
    if figures is None:
        figures = [
            go.Figure(go.Bar()).update_layout(title="Detections by class"),
            go.Figure(go.Histogram(xbins=dict(start=0, end=1, size=0.05))).update_layout(
                title="Confidence · last 500 detections", xaxis_range=[0, 1]
            ),
        ]
        for title, series in _SERIES:
            fig = go.Figure()
            for label, _ in series:
                fig.add_scatter(name=label, mode="lines+markers")
            fig.update_layout(title=title, xaxis_title="Incoming frame", legend_orientation="h")
            figures.append(fig)
        for figure in figures:
            style_plotly_figure(figure, height=285)
            if len(figure.data) > 1:
                # Reserve a dedicated row below ticks for the two series labels.
                figure.update_layout(margin_b=84, legend_y=-0.34, legend_yanchor="top")
                figure.data[1].line.color = "#FBBF24"
        st.session_state["visionx_live_figures"] = figures

    figures[0].data[0].x = list(s.class_counts)
    figures[0].data[0].y = list(s.class_counts.values())
    figures[1].data[0].x = s.confidences
    frames = [point.frame for point in s.timeline]
    for figure, (_, series) in zip(figures[2:], _SERIES):
        for trace, (_, attr) in zip(figure.data, series):
            trace.x = frames
            trace.y = [getattr(point, attr) for point in s.timeline]
    for i, figure in enumerate(figures):
        if i % 2 == 0:
            columns = st.columns(2)
        columns[i % 2].plotly_chart(figure, key=f"live_chart_{i}", width="stretch")


def _number(value: float | None, unit: str = "") -> str:
    return f"{value:.1f}{unit}" if value is not None else "—"


def _render_performance(s: LiveMetricsSnapshot) -> None:
    median, p95 = s.latency_percentiles
    if median is None:
        return
    tail = _number(p95, " ms") if p95 is not None else "waiting for 20 samples"
    st.caption(f"Last {len(s.timeline)} YOLO calls · Median {median:.1f} ms · P95 {tail}")
    mean, middle, high = s.processing_summary
    st.caption(f"Same callbacks · Mean {mean:.1f} ms · Median {middle:.1f} ms · P95 {_number(high, ' ms')}")
    if s.status != "live" or len(s.timeline) < 10:
        return
    if s.processing_fps is not None and s.processing_fps < 5:
        st.warning("Processing below 5 FPS. Check frame skip and incoming FPS, or try a smaller inference size.")
    elif (high is not None and high > 100) or (p95 is not None and p95 > 100):
        st.warning("P95 latency exceeds 100 ms. Check CPU load or try a smaller inference size.")


@dataclass
class LivePanels:
    analytics: Any
    model: Any
    readings: Any
    tracking: bool
    cloud: bool


def _tile(label: str, value: str | int, color: str = "") -> str:
    return (f'<div class="vx-tile"><span>{label}</span>'
            f'<b class="{color}">{value}</b></div>')


def _active_classes(s: LiveMetricsSnapshot) -> str:
    """Use current detections, including those beyond the gallery limit."""
    classes = {}
    for item in (s.latest_result or {}).get("detections", []):
        name = item["class_name"]
        score, count = classes.get(name, (0.0, 0))
        classes[name] = max(score, item["confidence"]), count + int(item.get("track_id") is not None)
    chips = []
    for name, (score, count) in sorted(classes.items(), key=lambda pair: -pair[1][0]):
        ids = f" · {count} ID{'s' if count > 1 else ''}" if count else ""
        chips.append(f'<span class="vx-chip">{escape(name)} · {score:.2f}{ids}</span>')
    return "".join(chips) or ("No detections" if s.status == "live" else "Waiting for a live frame")


def _render_metrics(registry: ObjectRegistry, connecting: bool, panels: LivePanels) -> None:
    sync_live_history()
    s = registry.get_snapshot()
    total = _tile("Total detections", s.total_detections)
    ids = _tile("Unique tracked IDs", s.unique_tracked_count if s.unique_tracked_count or panels.tracking else "Off", "vx-cyan")
    current = _tile("Current", s.current_object_count)
    active = _tile("Active IDs", s.active_tracked_count if panels.tracking else "Off", "vx-green")
    classes = _tile("Classes", s.unique_classes)
    panels.analytics.markdown(
        '<div class="vx-panel"><div class="vx-between">Live Analytics'
        f'<small>{s.frames_processed:,} frames</small></div>'
        f'<div class="vx-stats">{total}{ids}</div>'
        f'<div class="vx-stats">{current}{active}{classes}</div></div>',
        unsafe_allow_html=True,
    )
    if s.status == "error":
        status = "Error", "danger"
    elif s.status == "live":
        status = "Loaded", "success"
    elif connecting or s.status == "connecting":
        status = "Loading", "warning"
    elif panels.cloud and cloud_model_ready():
        status = "Model Ready", "success"
    else:
        status = "On start", "text_secondary"
    panels.model.markdown(
        '<div class="vx-between">Model &amp; Inference'
        f'<small style="color:var(--{status[1]})">{status[0]}</small></div>',
        unsafe_allow_html=True,
    )
    processing = s.processing_summary
    readings = (
        _tile("Incoming FPS", _number(s.incoming_fps)),
        _tile("Processing FPS", _number(s.processing_fps), "vx-cyan"),
        _tile("Avg inference", _number(s.avg_inference_ms, " ms")),
        _tile("P95 inference", _number(s.latency_percentiles[1], " ms")),
        _tile("Processing latency", _number(processing[0] if processing else None, " ms")),
    )
    panels.readings.markdown(
        '<div class="vx-panel vx-readings"><div class="vx-strip" title="Highest confidence and confirmed IDs per class">'
        f'<strong>Active classes</strong>{_active_classes(s)}</div>'
        f'<div class="vx-perf">{"".join(readings)}</div></div>', unsafe_allow_html=True,
    )
    if s.last_error:
        st.error(s.last_error)
    if s.status == "live" and panels.tracking and s.cards:
        st.subheader("Detected objects")
        st.caption("Up to 24 tracks · UTC · Recently lost objects remain visible for 5 seconds.")
        render_object_cards_grid(s.cards)
    if s.frames_received:
        with st.expander("Stream performance and frame counts"):
            dimensions = " × ".join(map(str, s.input_size)) if s.input_size else "—"
            st.caption(
                f"Camera request 640 × 480 at {REQUESTED_CAMERA_FPS} FPS · Received {dimensions} · "
                f"{s.frames_received} received · {s.frames_processed} processed · {s.warmup_frames} warm-up · "
                f"{s.skipped_frames} skipped · {s.dropped_frames} dropped"
            )
            _render_performance(s)
            st.caption("Rates cover 3 seconds. Video may hold the last annotated frame between callbacks. "
                       "Encoding and display time are outside the callback.")


def _render_history(registry: ObjectRegistry) -> None:
    """Serialize charts and the activity table less often than the live cards."""
    s = registry.get_snapshot()
    if s.events:
        st.subheader("Activity log")
        st.dataframe([asdict(e) for e in s.events], hide_index=True, width="stretch", height=250)
    if s.timeline:
        _charts(s)
        with st.expander("Callback stage timings"):
            st.caption(f"Latest callback {_number(s.processing_ms, ' ms')} · "
                       f"Last batch interval per delivered frame {_number(s.arrival_interval_ms, ' ms')}")
            buckets: dict[str, list[float]] = {}
            for point in s.timeline:
                for name, value in point.stages:
                    buckets.setdefault(name, []).append(value)
            st.caption(f"Last {len(s.timeline)} processed frames · Mean milliseconds per stage. "
                       "YOLO breakdown is included in inference time.")
            st.table([{"Stage": k.replace("_", " "), "Mean (ms)": round(sum(v) / len(v), 3)}
                      for k, v in buckets.items()])


def _reset_live() -> None:
    """Restart live counters without discarding results already saved in Analytics."""
    sync_live_history()
    processor = st.session_state.get("visionx_processor")
    if processor is not None:
        processor.reset_session()
    else:
        get_live_registry().clear_history()
    st.session_state.pop("visionx_live_figures", None)


def render_browser_stream(model_name: str, confidence: float, left, analytics, settings, model, locked: bool) -> None:
    registry = get_live_registry()
    with left:
        preview = st.container(key="vx_preview")
        with st.container(key="vx_controls", horizontal=True, vertical_alignment="center",
                          horizontal_alignment="right"):
            tracking = st.toggle("ByteTrack", value=True, key="vx_track_enabled", disabled=locked,
                                 help="Match detections across frames and show tracked crops. Stop Camera to change.")
            st.button("Reset live session", on_click=_reset_live, icon=":material/restart_alt:",
                      help="Restart counters, tracking and events. Saved session history is retained.")
        readings = st.empty()
    with settings:
        track_col, skip_col = st.columns(2)
        track_threshold = track_col.selectbox(
            "ByteTrack threshold", TRACK_THRESHOLDS, index=TRACK_THRESHOLDS.index(DEFAULT_TRACK_THRESHOLD),
            format_func=lambda x: f"{x:.2f}", key="visionx_track_threshold", disabled=locked or not tracking,
            help="Minimum score for a new ID. Weaker matches may maintain an existing ID.",
        )
        skip = skip_col.selectbox("Frame skip", list(range(6)), key="vx_skip",
                                  help="Pass this many frames without inference after each prediction.")
        if locked:
            st.caption("Stop Camera to change weights, ByteTrack or its threshold.")
        if tracking and confidence >= track_threshold:
            st.caption("Lower confidence below the ByteTrack threshold to allow second-pass matching.")
        if not tracking:
            st.caption("Tracking is off. Detection continues without IDs, crops or tracking events.")
        st.button("Reset Session Data", on_click=clear_detection_history, width="stretch",
                  help="Clear results from all sources, including the live session.", key="vx_clear_all")
    panels = LivePanels(analytics, model, readings, tracking, model_name == CLOUD_MODEL)
    config = LiveConfig(confidence, st.session_state.get("visionx_iou", 0.45),
                        st.session_state.get("visionx_imgsz", 640), skip)
    try:
        with preview:
            if model_name == CLOUD_MODEL:
                if not cloud_model_ready() and not st.button("Load YOLO11n", type="primary"):
                    model.markdown("**Model & Inference**")
                    st.info("Load the private model before starting the camera.")
                    return
                source = get_cloud_detector()
            else:
                source = resolve_trusted_model_path(model_name)
            ctx = webrtc_streamer(
                key="visionx_browser_stream", mode=WebRtcMode.SENDRECV,
                rtc_configuration=_rtc_configuration(),
                media_stream_constraints={"audio": False, "video": {
                    "width": {"ideal": 640, "max": 1280}, "height": {"ideal": 480, "max": 960},
                    "frameRate": {"ideal": REQUESTED_CAMERA_FPS, "max": REQUESTED_CAMERA_FPS},
                }},
                video_processor_factory=partial(_new_processor, source, registry, config, track_threshold, tracking),
                on_change=_camera_state_changed,
                async_processing=True, sendback_audio=False, media_toggle_controls=False,
                video_html_attrs={
                    "autoPlay": True, "muted": True, "playsInline": True, "controls": False,
                    "style": {
                        "display": "block", "width": "100%", "height": "100%", "maxWidth": "100%",
                        "aspectRatio": "16 / 9", "objectFit": "contain", "margin": "0 auto",
                        "backgroundColor": "#090F11", "borderRadius": "16px", "minWidth": 0,
                    },
                },
                translations={"start": "Start Camera", "stop": "Stop Camera",
                              "device_access_denied": "Camera permission denied. Allow camera access and try again."},
            )
    except CloudModelError as exc:
        stop_live_processor()
        model.markdown("**Model & Inference**")
        with preview:
            report_processing_error("Camera setup", exc)
        return
    except Exception as exc:
        stop_live_processor()
        _render_metrics(registry, False, panels)
        st.error(f"Camera setup failed ({type(exc).__name__}). Check model weights, HTTPS and ICE configuration.")
        if st.button("Retry camera connection"):
            st.rerun()
        return

    # Static local presentation only. No camera, session or user data is interpolated.
    st.html(Path(__file__).with_name("live_camera.html"), unsafe_allow_javascript=True)
    processor = ctx.video_processor
    active = ctx.state.playing or ctx.state.signalling
    if processor is not None and active:
        st.session_state["visionx_processor"] = processor
        processor.update_config(config)
    elif not active:
        stop_live_processor()
    # Timers never execute the camera widget or YOLO.
    refresh = st.fragment(run_every=1.0 if active else None)(_render_metrics)
    refresh(registry, ctx.state.signalling, panels)
    history = st.fragment(run_every=5.0 if active else None)(_render_history)
    history(registry)
