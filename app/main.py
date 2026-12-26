"""VisionX AI Streamlit dashboard entry point.

Ownership: Developer B (Application and Analytics).

Color-Space Convention:
    Streamlit ``st.image()`` renders **RGB** ``uint8`` arrays directly from
    ``ProcessedFrame.annotated_frame`` without performing BGR/RGB conversion
    in the UI layer.

Run with:
    streamlit run app/main.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

# The Hub snapshots transport settings on first import, including indirect imports.
os.environ["HF_HUB_DISABLE_XET"] = "1"

import streamlit as st  # noqa: E402
from streamlit.delta_generator import DeltaGenerator  # noqa: E402

# Ensure repository root is importable when running `streamlit run app/main.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.security import list_available_models  # noqa: E402
from app.components.controls import render_settings  # noqa: E402
from app.components.state import (  # noqa: E402
    clear_detection_history, get_detection_history, init_session_state, stop_live_processor,
)
from app.components.theme import inject_custom_css, render_brand, render_nav_status  # noqa: E402

PAGES_DIR = Path(__file__).resolve().parent / "pages"


def _settings_drawer() -> tuple[DeltaGenerator, DeltaGenerator]:
    """Reserve session indicators for results generated later in this run."""
    with st.sidebar:
        st.subheader("Model & Inference")
        render_settings(list_available_models())
        st.divider()
        st.subheader("Session activity")
        activity = st.empty()
        reset = st.empty()
    return activity, reset


def main() -> None:
    st.set_page_config(
        page_title="VisionX AI — Object Detection & Analytics", layout="wide",
        initial_sidebar_state="collapsed",
    )
    init_session_state()
    inject_custom_css()
    routes = (
        ("home", "Home", "home", "home"),
        ("image", "Image", "image_detection", "image-detection"),
        ("video", "Video", "video_detection", "video-detection"),
        ("webcam", "Live Webcam", "webcam_detection", "live-webcam"),
        ("analytics", "Analytics", "analytics", "analytics"),
    )
    pages = {
        key: st.Page(str(PAGES_DIR / f"{file}.py"), title=title, url_path=url, default=key == "home")
        for key, title, file, url in routes
    }
    st.session_state["visionx_pages"] = pages
    active = st.navigation(list(pages.values()), position="hidden")
    webcam = active.url_path == pages["webcam"].url_path
    if not webcam:
        stop_live_processor()
        activity, reset = _settings_drawer()

    with st.container(key="vx_nav", horizontal=True, vertical_alignment="center", gap="small"):
        render_brand()
        with st.container(key="vx_links", horizontal=True, width="content", gap=None):
            for page in pages.values():
                if page.url_path == active.url_path:
                    st.markdown(f'<span class="vx-current" aria-current="page">{page.title}</span>',
                                unsafe_allow_html=True, width="content")
                else:
                    st.page_link(page, label=page.title, width="content")
        status = st.empty()

    active.run()
    render_nav_status(status, webcam)
    if not webcam:
        history = get_detection_history()
        detections = sum(frame["total_objects"] for frame in history)
        activity.caption(f"**{len(history)}** frame(s) · **{detections}** object(s)")
        if history:
            reset.button("Reset Session Data", on_click=clear_detection_history, width="stretch")


if __name__ == "__main__":
    main()
