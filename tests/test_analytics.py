"""Unit tests for the VisionX AI analytics module."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.analytics import (
    DETECTION_COLUMNS,
    build_class_distribution_chart,
    build_confidence_histogram,
    build_detection_timeline,
    compute_summary_metrics,
    detections_to_dataframe,
)
from src.contracts import DetectionResult, InvalidInputError, build_detection_result


def _sample_results() -> list[DetectionResult]:
    """Create deterministic, contract-compliant DetectionResult fixtures."""
    frame_0 = build_detection_result(
        detections=[
            {
                "class_id": 0,
                "class_name": "person",
                "confidence": 0.90,
                "bbox": [10, 20, 100, 200],
            },
            {
                "class_id": 2,
                "class_name": "car",
                "confidence": 0.80,
                "bbox": [150, 50, 300, 180],
            },
        ],
        inference_time=0.02,
        source={"source_type": "video", "source_name": "demo.mp4", "frame_index": 0},
        timestamp="2026-01-01T00:00:00+00:00",
    )
    frame_1 = build_detection_result(
        detections=[
            {
                "class_id": 0,
                "class_name": "person",
                "confidence": 0.70,
                "bbox": [15, 25, 110, 205],
            }
        ],
        inference_time=0.03,
        source={"source_type": "video", "source_name": "demo.mp4", "frame_index": 1},
        timestamp="2026-01-01T00:00:01+00:00",
    )
    return [frame_0, frame_1]


def test_detections_to_dataframe_empty() -> None:
    """Empty results and zero-detection frames produce empty DataFrames with exact schema."""
    df_empty = detections_to_dataframe([])
    assert isinstance(df_empty, pd.DataFrame)
    assert df_empty.empty
    assert tuple(df_empty.columns) == DETECTION_COLUMNS

    zero_obj_frame = build_detection_result(detections=[], inference_time=0.01)
    df_zero = detections_to_dataframe(zero_obj_frame)
    assert df_zero.empty
    assert tuple(df_zero.columns) == DETECTION_COLUMNS


def test_detections_to_dataframe_populated() -> None:
    """Single and multiple DetectionResult payloads flatten accurately."""
    results = _sample_results()
    df_multi = detections_to_dataframe(results)
    assert len(df_multi) == 3
    assert tuple(df_multi.columns) == DETECTION_COLUMNS
    assert list(df_multi["class_name"]) == ["person", "car", "person"]

    df_single = detections_to_dataframe(results[0])
    assert len(df_single) == 2


def test_compute_summary_metrics_empty_and_populated() -> None:
    """Summary metrics handle empty lists, zero-object frames, and multi-frame detections."""
    empty_metrics = compute_summary_metrics([])
    assert empty_metrics["total_frames"] == 0
    assert empty_metrics["total_detections"] == 0
    assert empty_metrics["avg_confidence"] is None
    assert empty_metrics["estimated_fps"] is None

    zero_obj_frame = build_detection_result(detections=[], inference_time=0.01)
    zero_metrics = compute_summary_metrics([zero_obj_frame])
    assert zero_metrics["total_frames"] == 1
    assert zero_metrics["total_detections"] == 0
    assert zero_metrics["avg_confidence"] is None
    assert zero_metrics["estimated_fps"] == pytest.approx(100.0)

    metrics = compute_summary_metrics(_sample_results())
    assert metrics["total_frames"] == 2
    assert metrics["total_detections"] == 3
    assert metrics["unique_classes"] == 2
    assert metrics["class_counts"] == {"person": 2, "car": 1}
    assert metrics["avg_confidence"] == pytest.approx(0.80)
    assert metrics["avg_inference_time"] == pytest.approx(0.025)
    assert metrics["estimated_fps"] == pytest.approx(40.0)


def test_plotly_chart_builders_handle_empty_and_populated_data() -> None:
    """All chart builders accept expected empty and populated inputs cleanly."""
    empty_df = detections_to_dataframe([])
    assert isinstance(build_class_distribution_chart(empty_df), go.Figure)
    assert isinstance(build_confidence_histogram(empty_df), go.Figure)
    assert isinstance(build_detection_timeline([]), go.Figure)

    results = _sample_results()
    df = detections_to_dataframe(results)
    class_fig = build_class_distribution_chart(df)
    conf_fig = build_confidence_histogram(df)
    timeline_fig = build_detection_timeline(results)
    single_timeline_fig = build_detection_timeline(results[0])

    assert isinstance(class_fig, go.Figure) and len(class_fig.data) == 1
    assert isinstance(conf_fig, go.Figure) and len(conf_fig.data) == 1
    assert isinstance(timeline_fig, go.Figure) and len(timeline_fig.data) == 1
    assert isinstance(single_timeline_fig, go.Figure) and len(single_timeline_fig.data) == 1


def test_analytics_rejects_invalid_inputs() -> None:
    """Analytics functions reject invalid payloads, types, and incomplete DataFrames."""
    with pytest.raises(InvalidInputError):
        compute_summary_metrics([{"detections": [], "total_objects": 99, "inference_time": 0.1}])  # type: ignore[list-item]

    with pytest.raises(InvalidInputError):
        detections_to_dataframe("not_a_result")  # type: ignore[arg-type]

    with pytest.raises(InvalidInputError):
        build_detection_timeline(123)  # type: ignore[arg-type]

    with pytest.raises(InvalidInputError):
        build_class_distribution_chart("not_a_dataframe")  # type: ignore[arg-type]

    with pytest.raises(InvalidInputError):
        build_class_distribution_chart(pd.DataFrame({"confidence": [0.9]}))

    with pytest.raises(InvalidInputError):
        build_confidence_histogram(pd.DataFrame({"class_name": ["person"]}))
