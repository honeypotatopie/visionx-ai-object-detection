"""Detection analytics and visualization helpers for VisionX AI.

Ownership: Developer B (Application and Analytics).

This module consumes :class:`src.contracts.DetectionResult` payloads produced by
any :class:`src.contracts.DetectorProtocol` implementation and computes Pandas
DataFrames, summary metrics, and Plotly visualizations.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

import pandas as pd
import plotly.graph_objects as go

from src.contracts import DetectionResult, InvalidInputError, validate_detection_result

DETECTION_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "source_type",
    "source_name",
    "frame_index",
    "track_id",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "inference_time",
)


class SummaryMetrics(TypedDict):
    """Aggregate detection and latency metrics computed from DetectionResult items."""

    total_frames: int
    total_detections: int
    unique_classes: int
    class_counts: dict[str, int]
    avg_confidence: float | None
    avg_inference_time: float | None
    estimated_fps: float | None


def _normalize_results(
    results: DetectionResult | Sequence[DetectionResult],
) -> list[DetectionResult]:
    """Normalize a single DetectionResult or sequence into a validated list."""
    if isinstance(results, Mapping):
        return [validate_detection_result(results)]
    if isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
        return [validate_detection_result(item) for item in results]
    raise InvalidInputError(
        "results must be a DetectionResult mapping or a sequence of DetectionResult mappings."
    )


def _validate_analytics_dataframe(
    df: Any,
    required_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Validate that ``df`` is a pandas DataFrame containing ``required_columns``."""
    if not isinstance(df, pd.DataFrame):
        raise InvalidInputError(f"Expected a pandas.DataFrame, got {type(df).__name__}.")
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise InvalidInputError(
            f"DataFrame missing required columns: {missing}. "
            f"Expected columns from detections_to_dataframe() ({list(DETECTION_COLUMNS)})."
        )
    return df


def detections_to_dataframe(
    results: DetectionResult | Sequence[DetectionResult],
) -> pd.DataFrame:
    """Convert one or more :class:`DetectionResult` payloads into a flat DataFrame.

    Args:
        results: Single ``DetectionResult`` or sequence of ``DetectionResult`` dicts.

    Returns:
        DataFrame with columns defined in :data:`DETECTION_COLUMNS`. Returns an empty
        DataFrame with those exact columns when no detections are present.
    """
    normalized = _normalize_results(results)
    rows: list[dict[str, Any]] = []

    for res in normalized:
        source = res.get("source", {})
        for det in res["detections"]:
            x1, y1, x2, y2 = det["bbox"]
            rows.append(
                {
                    "timestamp": res["timestamp"],
                    "source_type": source.get("source_type"),
                    "source_name": source.get("source_name"),
                    "frame_index": source.get("frame_index"),
                    "track_id": det.get("track_id"),
                    "class_id": det["class_id"],
                    "class_name": det["class_name"],
                    "confidence": det["confidence"],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "inference_time": res["inference_time"],
                }
            )

    if not rows:
        return pd.DataFrame(columns=list(DETECTION_COLUMNS))
    return pd.DataFrame(rows, columns=list(DETECTION_COLUMNS)).astype({"track_id": "Int64"})


def compute_summary_metrics(
    results: DetectionResult | Sequence[DetectionResult],
) -> SummaryMetrics:
    """Compute aggregate detection and latency metrics across one or more frames.

    Args:
        results: Single ``DetectionResult`` or sequence of ``DetectionResult`` dicts.

    Returns:
        :class:`SummaryMetrics` dictionary with frame counts, detection counts,
        per-class totals, mean confidence, mean inference time, and estimated FPS.
    """
    normalized = _normalize_results(results)
    total_frames = len(normalized)
    if total_frames == 0:
        return {
            "total_frames": 0,
            "total_detections": 0,
            "unique_classes": 0,
            "class_counts": {},
            "avg_confidence": None,
            "avg_inference_time": None,
            "estimated_fps": None,
        }

    class_counter: Counter[str] = Counter()
    confidences: list[float] = []
    inference_times: list[float] = []

    for res in normalized:
        inference_times.append(res["inference_time"])
        for det in res["detections"]:
            class_counter[det["class_name"]] += 1
            confidences.append(det["confidence"])

    avg_confidence = sum(confidences) / len(confidences) if confidences else None
    avg_inference_time = sum(inference_times) / len(inference_times)
    estimated_fps = (1.0 / avg_inference_time) if avg_inference_time > 0 else None

    return {
        "total_frames": total_frames,
        "total_detections": len(confidences),
        "unique_classes": len(class_counter),
        "class_counts": dict(sorted(class_counter.items(), key=lambda kv: (-kv[1], kv[0]))),
        "avg_confidence": avg_confidence,
        "avg_inference_time": avg_inference_time,
        "estimated_fps": estimated_fps,
    }


def _empty_figure(title: str, message: str) -> go.Figure:
    """Create a styled placeholder Plotly figure when no detection data exists."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14},
    )
    fig.update_layout(
        title=title,
        xaxis={"visible": False},
        yaxis={"visible": False},
        template="plotly_dark",
    )
    return fig


def build_class_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Build a Plotly bar chart showing object counts per detected class.

    Requires ``class_name`` column (e.g., from :func:`detections_to_dataframe`).
    """
    validated_df = _validate_analytics_dataframe(df, ("class_name",))
    if validated_df.empty:
        return _empty_figure("Class Distribution", "No detections available.")

    counts = validated_df["class_name"].value_counts().reset_index()
    counts.columns = ["class_name", "count"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=counts["class_name"].tolist(),
                y=counts["count"].tolist(),
                marker_color="#00C2FF",
            )
        ]
    )
    fig.update_layout(
        title="Detections by Class",
        xaxis_title="Class",
        yaxis_title="Count",
        template="plotly_dark",
    )
    return fig


def build_confidence_histogram(df: pd.DataFrame) -> go.Figure:
    """Build a Plotly histogram of detection confidence scores.

    Requires ``confidence`` column (e.g., from :func:`detections_to_dataframe`).
    """
    validated_df = _validate_analytics_dataframe(df, ("confidence",))
    if validated_df.empty:
        return _empty_figure("Confidence Distribution", "No detections available.")

    fig = go.Figure(
        data=[
            go.Histogram(
                x=validated_df["confidence"].tolist(),
                nbinsx=10,
                marker_color="#00C2FF",
            )
        ]
    )
    fig.update_layout(
        title="Confidence Score Distribution",
        xaxis_title="Confidence",
        yaxis_title="Frequency",
        xaxis={"range": [0.0, 1.0]},
        template="plotly_dark",
    )
    return fig


def build_detection_timeline(
    results: DetectionResult | Sequence[DetectionResult],
) -> go.Figure:
    """Build a Plotly line chart tracking total detected objects across frames.

    Args:
        results: Single ``DetectionResult`` or sequence of ``DetectionResult`` dicts.
    """
    normalized = _normalize_results(results)
    if not normalized:
        return _empty_figure("Detection Timeline", "No frame results available.")

    x_values: list[int | str] = []
    y_values: list[int] = []
    for idx, res in enumerate(normalized):
        frame_idx = res.get("source", {}).get("frame_index")
        x_values.append(frame_idx if frame_idx is not None else idx)
        y_values.append(res["total_objects"])

    fig = go.Figure(
        data=[
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines+markers",
                line={"color": "#00C2FF"},
            )
        ]
    )
    fig.update_layout(
        title="Detected Objects Over Frames",
        xaxis_title="Frame",
        yaxis_title="Total Objects",
        template="plotly_dark",
    )
    return fig
