"""Streamlit session-state management for actual VisionX AI detection results.

Ownership: Developer B (Application and Analytics).

Guarantee:
    Session history and live tracking registries are isolated per user session
    in ``st.session_state``, start strictly empty, and store only real
    :class:`src.contracts.DetectionResult` payloads from the CV pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import streamlit as st

from app.components.tracker import ObjectRegistry
from src.contracts import DetectionResult, validate_detection_result

MAX_SESSION_HISTORY: int = 2000

_HISTORY_KEY = "visionx_detection_history"
_LAST_IMAGE_KEY = "visionx_last_image_output"
_LAST_VIDEO_KEY = "visionx_last_video_output"
_LAST_WEBCAM_KEY = "visionx_last_webcam_output"
_LIVE_REGISTRY_KEY = "visionx_live_registry"


def init_session_state() -> None:
    """Initialize required VisionX AI keys in ``st.session_state``."""
    if _HISTORY_KEY not in st.session_state:
        st.session_state[_HISTORY_KEY] = []
    if _LAST_IMAGE_KEY not in st.session_state:
        st.session_state[_LAST_IMAGE_KEY] = None
    if _LAST_VIDEO_KEY not in st.session_state:
        st.session_state[_LAST_VIDEO_KEY] = None
    if _LAST_WEBCAM_KEY not in st.session_state:
        st.session_state[_LAST_WEBCAM_KEY] = None
    if _LIVE_REGISTRY_KEY not in st.session_state:
        st.session_state[_LIVE_REGISTRY_KEY] = ObjectRegistry()


def get_live_registry() -> ObjectRegistry:
    """Return the session-isolated thread-safe :class:`ObjectRegistry`."""
    init_session_state()
    return st.session_state[_LIVE_REGISTRY_KEY]


def get_detection_history() -> list[DetectionResult]:
    """Return actual recorded ``DetectionResult`` items for the current session."""
    sync_live_history()
    return list(st.session_state[_HISTORY_KEY])


def sync_live_history() -> None:
    """Transfer metadata exactly once from the worker to the Streamlit session."""
    pending = get_live_registry().drain_results()
    if pending:
        record_detection_results(pending)


def stop_live_processor() -> None:
    processor = st.session_state.pop("visionx_processor", None)
    if processor is not None:
        processor.on_ended()
        sync_live_history()


def record_detection_results(
    results: DetectionResult | Sequence[DetectionResult],
    *,
    max_history: int = MAX_SESSION_HISTORY,
) -> None:
    """Validate and append real detection results to the bounded session history."""
    init_session_state()
    items = [results] if isinstance(results, Mapping) else list(results)
    validated = [validate_detection_result(item) for item in items]

    history: list[DetectionResult] = st.session_state[_HISTORY_KEY]
    history.extend(validated)
    if len(history) > max_history:
        st.session_state[_HISTORY_KEY] = history[-max_history:]


def clear_detection_history() -> None:
    """Clear all recorded session detection history, live registry, and cached views."""
    init_session_state()
    st.session_state.pop("visionx_live_figures", None)
    st.session_state[_HISTORY_KEY] = []
    st.session_state[_LAST_IMAGE_KEY] = None
    st.session_state[_LAST_VIDEO_KEY] = None
    st.session_state[_LAST_WEBCAM_KEY] = None
    processor = st.session_state.get("visionx_processor")
    if processor is None:
        st.session_state[_LIVE_REGISTRY_KEY].clear_history()
    else:
        processor.reset_session()


def set_last_result(channel: str, payload: dict[str, Any] | None) -> None:
    """Store the latest processed output bundle for a specific dashboard page."""
    init_session_state()
    key_map = {
        "image": _LAST_IMAGE_KEY,
        "video": _LAST_VIDEO_KEY,
        "webcam": _LAST_WEBCAM_KEY,
    }
    st.session_state[key_map[channel]] = payload


def get_last_result(channel: str) -> dict[str, Any] | None:
    """Retrieve the latest processed output bundle for ``channel``."""
    init_session_state()
    key_map = {
        "image": _LAST_IMAGE_KEY,
        "video": _LAST_VIDEO_KEY,
        "webcam": _LAST_WEBCAM_KEY,
    }
    return st.session_state[key_map[channel]]
