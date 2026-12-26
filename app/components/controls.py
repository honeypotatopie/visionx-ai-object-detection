"""Shared inference controls for the settings drawer and webcam panel."""
from pathlib import Path

import streamlit as st

from app.components.cloud_model import CLOUD_MODEL, NO_MODEL, configuration_issue
from app.components.security import cloud_model_ready


def render_settings(models: list[Path], *, locked: bool = False) -> None:
    state = st.session_state
    names = [p.name for p in models]
    issue = configuration_issue()
    if issue is None:
        names.append(CLOUD_MODEL)
    current = state.get("visionx_selected_model")
    if current == CLOUD_MODEL and issue:
        # Never redirect an outstanding cloud request to same-named local weights.
        state["visionx_reselect_model"] = True
    if names:
        default = current if current in names else "yolo11n.pt" if "yolo11n.pt" in names else names[0]
        index = None if state.get("visionx_reselect_model") else names.index(default)
        state["visionx_selected_model"] = st.selectbox(
            "Model weights" if not issue else "Local weights", names,
            index=index, key="vx_weights", disabled=locked,
            help=issue or "Trusted local files and the pinned private Hugging Face checkpoint.",
        )
        if state["visionx_selected_model"]:
            state.pop("visionx_reselect_model", None)
        else:
            st.warning("Model configuration changed. Select weights to continue.")
        if state["visionx_selected_model"] == CLOUD_MODEL:
            st.caption("Model Ready" if cloud_model_ready() else "Cloud Model Available")
    else:
        state["visionx_selected_model"] = None
        st.warning(issue or NO_MODEL)

    # Save the values independently of widgets moving between pages and containers.
    state["visionx_conf_threshold"] = st.slider(
        "Confidence threshold", 0.10, 0.95, state.get("visionx_conf_threshold", 0.25),
        0.05, key="visionx_conf_slider",
    )
    state["visionx_iou"] = st.slider(
        "NMS IoU threshold", 0.10, 0.95, state.get("visionx_iou", 0.45), 0.05,
        key="vx_iou_input", help="Lower values suppress more overlapping boxes.",
    )
    sizes = [320, 480, 640, 960]
    state["visionx_imgsz"] = st.selectbox(
        "Inference image size", sizes, index=sizes.index(state.get("visionx_imgsz", 640)),
        format_func=lambda n: f"{n} px", key="vx_size_input",
        help="Smaller inputs can increase throughput but may lose fine details.",
    )
