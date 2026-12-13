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

import sys
from pathlib import Path

import streamlit as st

# Ensure repository root is importable when running `streamlit run app/main.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (  # noqa: E402
    build_class_distribution_chart,
    compute_summary_metrics,
    detections_to_dataframe,
)
from src.detector import ObjectDetector  # noqa: E402


def render_sidebar() -> dict[str, object]:
    """Render sidebar controls and return current UI configuration."""
    st.sidebar.header("VisionX AI Configuration")
    source_mode = st.sidebar.selectbox(
        "Input Source",
        options=("Image", "Video", "Webcam"),
        index=0,
    )
    model_path = st.sidebar.text_input(
        "Model Weights Path",
        value="models/yolo11n.pt",
        help="Local YOLO weights file inside models/ (not auto-downloaded during setup).",
    )
    conf_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.25,
        step=0.05,
    )
    return {
        "source_mode": source_mode,
        "model_path": model_path,
        "conf_threshold": conf_threshold,
    }


def main() -> None:
    """Render the initial VisionX AI foundation dashboard."""
    st.set_page_config(
        page_title="VisionX AI — Object Detection & Analytics",
        page_icon="🎯",
        layout="wide",
    )

    config = render_sidebar()

    st.title("VisionX AI — Real-Time Object Detection & Analytics")
    st.caption("Project foundation initialized. Ready for Computer Vision & Dashboard feature branches.")

    detector = ObjectDetector(
        model_path=str(config["model_path"]),
        conf_threshold=float(config["conf_threshold"]),
    )

    st.info(
        f"Selected source: **{config['source_mode']}** | "
        f"Model path: `{detector.model_path}` | "
        f"Model loaded: `{detector.is_loaded}` (inference awaiting Developer A integration)."
    )

    empty_metrics = compute_summary_metrics([])
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Frames Processed", empty_metrics["total_frames"])
    col2.metric("Total Detections", empty_metrics["total_detections"])
    col3.metric("Unique Classes", empty_metrics["unique_classes"])
    col4.metric("Avg Confidence", "—")

    df = detections_to_dataframe([])
    st.plotly_chart(build_class_distribution_chart(df), width="stretch")

    with st.expander("Shared Detection Contract (src/contracts.py)"):
        st.json(
            {
                "detections": [
                    {
                        "class_id": 0,
                        "class_name": "person",
                        "confidence": 0.95,
                        "bbox": [100, 120, 250, 400],
                    }
                ],
                "total_objects": 1,
                "inference_time": 0.025,
                "timestamp": "2026-01-01T00:00:00+00:00",
                "source": {
                    "source_type": "image",
                    "source_name": "sample.jpg",
                    "frame_index": None,
                },
            }
        )


if __name__ == "__main__":
    main()
