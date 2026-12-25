"""Unit tests for VideoProcessor streaming, metadata, annotation, and cleanup."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from src.contracts import (
    DetectionResult,
    InferenceError,
    InvalidInputError,
    ProcessedFrame,
    SourceMetadata,
    StreamError,
    build_detection_result,
    validate_detection_result,
)
from src.video_processor import VideoProcessor


class _StubDetector:
    """Mock DetectorProtocol tracking received BGR frames and metadata."""

    def __init__(
        self,
        detections: list[dict[str, Any]] | None = None,
        *,
        fail_on_call: int | None = None,
    ) -> None:
        self._loaded = True
        self._detections = (
            detections
            if detections is not None
            else [
                {
                    "class_id": 0,
                    "class_name": "person",
                    "confidence": 0.9,
                    "bbox": [5, 5, 35, 35],
                }
            ]
        )
        self._fail_on_call = fail_on_call
        self.call_count = 0
        self.received_frames: list[np.ndarray] = []
        self.received_sources: list[SourceMetadata | None] = []
        self.received_thresholds: list[float | None] = []

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load_model(self) -> None:
        self._loaded = True

    def detect(
        self,
        frame: Any,
        *,
        conf_threshold: float | None = None,
        source: SourceMetadata | None = None,
    ) -> DetectionResult:
        self.call_count += 1
        self.received_frames.append(frame.copy())
        self.received_sources.append(source)
        self.received_thresholds.append(conf_threshold)
        if self._fail_on_call is not None and self.call_count == self._fail_on_call:
            raise InferenceError("Simulated mid-video inference failure")
        return build_detection_result(
            detections=self._detections,
            inference_time=0.01,
            source=source,
            timestamp="2026-01-01T00:00:00+00:00",
        )

    def get_class_names(self) -> dict[int, str]:
        return {0: "person"}


def _make_bgr_frame(height: int, width: int, bgr: tuple[int, int, int]) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = list(bgr)
    return frame


def test_video_processor_streams_frames_preserves_bgr_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VideoProcessor streams BGR frames sequentially, annotates RGB output, and releases capture."""
    video_file = tmp_path / "traffic.mp4"
    video_file.write_bytes(b"mock-video")

    frames = [
        _make_bgr_frame(48, 64, (20, 40, 200)),
        _make_bgr_frame(48, 64, (30, 50, 210)),
        _make_bgr_frame(48, 64, (40, 60, 220)),
    ]
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.get.return_value = 25.0
    mock_cap.read.side_effect = [(True, f) for f in frames] + [(False, None)]
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=mock_cap))

    detector = _StubDetector()
    processor = VideoProcessor(detector)

    results = list(processor.process_video(video_file, conf_threshold=0.45, annotate=True))

    assert len(results) == 3
    assert detector.call_count == 3
    assert all(t == pytest.approx(0.45) for t in detector.received_thresholds)

    for idx, item in enumerate(results):
        assert isinstance(item, ProcessedFrame)
        validate_detection_result(item.result)
        assert item.result["source"] == {
            "source_type": "video",
            "source_name": "traffic.mp4",
            "frame_index": idx,
            "frame_width": 64,
            "frame_height": 48,
            "fps": 25.0,
        }
        # Detector received native BGR frame without conversion
        assert np.array_equal(detector.received_frames[idx][47, 63], frames[idx][47, 63])

        # Annotated frame is RGB uint8 with exact dimensions
        assert item.annotated_frame is not None
        assert item.annotated_frame.shape == (48, 64, 3)
        assert item.annotated_frame.dtype == np.uint8
        expected_rgb_corner = frames[idx][47, 63][::-1]
        assert np.array_equal(item.annotated_frame[47, 63], expected_rgb_corner)
        # Bounding box border pixel drawn
        assert not np.array_equal(item.annotated_frame[5, 20], expected_rgb_corner)

    mock_cap.release.assert_called_once()


def test_video_processor_stride_max_frames_and_unannotated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """frame_stride and max_frames sample frames lazily without loading entire video."""
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"mock-video")

    frames = [_make_bgr_frame(32, 32, (i * 10, 0, 0)) for i in range(6)]
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.get.return_value = 30.0
    mock_cap.read.side_effect = [(True, f) for f in frames] + [(False, None)]
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=mock_cap))

    detector = _StubDetector(detections=[])
    processor = VideoProcessor(detector)

    results = list(
        processor.process_video(
            video_file,
            frame_stride=2,
            max_frames=2,
            annotate=False,
        )
    )

    assert len(results) == 2
    assert [r.result["source"]["frame_index"] for r in results] == [0, 2]
    assert all(r.annotated_frame is None for r in results)
    assert detector.call_count == 2
    # Stopped reading immediately after max_frames=2 was satisfied (frames 0, 1, 2 read)
    assert mock_cap.read.call_count == 3
    mock_cap.release.assert_called_once()


def test_video_processor_handles_unknown_fps_and_empty_detections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid/zero OpenCV FPS normalizes to None and empty detections yield valid frames."""
    video_file = tmp_path / "no_fps.mp4"
    video_file.write_bytes(b"mock-video")

    bgr_frame = _make_bgr_frame(40, 50, (10, 20, 30))
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.get.return_value = 0.0
    mock_cap.read.side_effect = [(True, bgr_frame), (False, None)]
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=mock_cap))

    detector = _StubDetector(detections=[])
    processor = VideoProcessor(detector)

    results = list(processor.process_video(video_file, annotate=True))
    assert len(results) == 1
    assert results[0].result["detections"] == []
    assert results[0].result["total_objects"] == 0
    assert results[0].result["source"]["fps"] is None
    assert results[0].annotated_frame is not None
    assert np.array_equal(results[0].annotated_frame[0, 0], np.array([30, 20, 10], dtype=np.uint8))
    mock_cap.release.assert_called_once()


def test_video_processor_releases_capture_on_error_and_generator_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VideoCapture is always released on inference exceptions or early generator close."""
    video_file = tmp_path / "stream.mp4"
    video_file.write_bytes(b"mock-video")

    frames = [_make_bgr_frame(32, 32, (0, 0, 0)) for _ in range(4)]

    # Case 1: Mid-stream InferenceError
    mock_cap_err = MagicMock()
    mock_cap_err.isOpened.return_value = True
    mock_cap_err.get.return_value = 24.0
    mock_cap_err.read.side_effect = [(True, f) for f in frames]
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=mock_cap_err))

    failing_processor = VideoProcessor(_StubDetector(fail_on_call=2))
    stream = failing_processor.process_video(video_file)
    first = next(stream)
    assert first.result["source"]["frame_index"] == 0
    with pytest.raises(InferenceError):
        next(stream)
    mock_cap_err.release.assert_called_once()

    # Case 2: Early generator close after consuming 1 frame
    mock_cap_close = MagicMock()
    mock_cap_close.isOpened.return_value = True
    mock_cap_close.get.return_value = 24.0
    mock_cap_close.read.side_effect = [(True, f) for f in frames]
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=mock_cap_close))

    ok_processor = VideoProcessor(_StubDetector())
    gen = ok_processor.process_video(video_file)
    _ = next(gen)
    gen.close()
    mock_cap_close.release.assert_called_once()


def test_video_processor_invalid_inputs_and_stream_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid parameters raise InvalidInputError eagerly; corrupt streams raise StreamError."""
    processor = VideoProcessor(_StubDetector())

    # Eager validation before iterating
    with pytest.raises(InvalidInputError):
        processor.process_video("   ")
    with pytest.raises(InvalidInputError):
        processor.process_video(tmp_path / "missing.mp4")

    video_file = tmp_path / "corrupt.mp4"
    video_file.write_bytes(b"bad")

    with pytest.raises(InvalidInputError):
        processor.process_video(video_file, frame_stride=0)
    with pytest.raises(InvalidInputError):
        processor.process_video(video_file, max_frames=0)
    with pytest.raises(InvalidInputError):
        processor.process_video(video_file, conf_threshold=-0.5)

    # Unopenable video file -> StreamError + release
    unopened_cap = MagicMock()
    unopened_cap.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=unopened_cap))
    with pytest.raises(StreamError):
        list(processor.process_video(video_file))
    unopened_cap.release.assert_called_once()

    # Opened video yielding 0 readable frames -> StreamError + release
    empty_cap = MagicMock()
    empty_cap.isOpened.return_value = True
    empty_cap.get.return_value = 30.0
    empty_cap.read.return_value = (False, None)
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=empty_cap))
    with pytest.raises(StreamError):
        list(processor.process_video(video_file))
    empty_cap.release.assert_called_once()

    # Read throwing unexpected exception -> StreamError + release
    broken_cap = MagicMock()
    broken_cap.isOpened.return_value = True
    broken_cap.get.return_value = 30.0
    broken_cap.read.side_effect = RuntimeError("decode crash")
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=broken_cap))
    with pytest.raises(StreamError):
        list(processor.process_video(video_file))
    broken_cap.release.assert_called_once()
