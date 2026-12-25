"""Shared inference controls for the settings drawer and webcam panel."""
from pathlib import Path

import streamlit as st


def render_settings(models: list[Path], *, locked: bool = False) -> None:
    state = st.session_state
    names = [p.name for p in models]
    current = state.get("visionx_selected_model")
    if names:
        default = current if current in names else "yolo11n.pt" if "yolo11n.pt" in names else names[0]
        state["visionx_selected_model"] = st.selectbox(
            "Local weights", names, index=names.index(default), key="vx_weights", disabled=locked,
            help="Trusted local files in models/ only. Downloads are disabled.",
        )
    else:
        state["visionx_selected_model"] = None
        st.warning("Add a trusted .pt or .onnx file to models/ to run inference.")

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
