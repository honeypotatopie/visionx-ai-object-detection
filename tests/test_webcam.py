"""Unit tests for WebcamStreamProcessor capture, detection, metadata, and cleanup."""

from __future__ import annotations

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
from src.webcam import WebcamStreamProcessor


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
                    "confidence": 0.88,
                    "bbox": [4, 6, 36, 40],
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
            raise InferenceError("Simulated webcam inference failure")
        return build_detection_result(
            detections=self._detections,
            inference_time=0.008,
            source=source,
            timestamp="2026-01-01T00:00:00+00:00",
        )

    def get_class_names(self) -> dict[int, str]:
        return {0: "person"}


def _make_bgr_frame(height: int, width: int, bgr: tuple[int, int, int]) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = list(bgr)
    return frame


def test_webcam_open_default_and_custom_camera_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """WebcamStreamProcessor supports default (0) and custom camera indexes idempotently."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.get.return_value = 30.0
    video_capture_cls = MagicMock(return_value=mock_cap)
    monkeypatch.setattr(cv2, "VideoCapture", video_capture_cls)

    default_cam = WebcamStreamProcessor(_StubDetector())
    assert default_cam.camera_index == 0
    assert default_cam.source_name == "webcam_0"
    assert default_cam.is_open is False

    default_cam.open()
    assert default_cam.is_open is True
    # Calling open() again reuses existing handle
    default_cam.open()
    video_capture_cls.assert_called_once_with(0)
    default_cam.close()
    assert default_cam.is_open is False
    mock_cap.release.assert_called_once()

    custom_cap = MagicMock()
    custom_cap.isOpened.return_value = True
    custom_cap.get.return_value = 0.0
    custom_cls = MagicMock(return_value=custom_cap)
    monkeypatch.setattr(cv2, "VideoCapture", custom_cls)

    custom_cam = WebcamStreamProcessor(_StubDetector(), camera_index=2, source_name="front_cam")
    assert custom_cam.camera_index == 2
    assert custom_cam.source_name == "front_cam"
    with custom_cam as stream:
        assert stream.is_open is True
    custom_cls.assert_called_once_with(2)
    custom_cap.release.assert_called_once()
    assert custom_cam.is_open is False


def test_webcam_sequential_capture_bgr_metadata_and_rgb_annotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sequential webcam frames preserve BGR for detector, populate metadata, and output RGB."""
    frames = [
        _make_bgr_frame(48, 64, (10, 50, 200)),
        _make_bgr_frame(48, 64, (20, 60, 210)),
        _make_bgr_frame(48, 64, (30, 70, 220)),
    ]
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.get.return_value = 30.0
    mock_cap.read.side_effect = [(True, f) for f in frames]
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=mock_cap))

    detector = _StubDetector()
    webcam = WebcamStreamProcessor(detector, camera_index=1)

    outputs = list(webcam.stream_frames(conf_threshold=0.5, max_frames=3, annotate=True))

    assert len(outputs) == 3
    assert detector.call_count == 3
    assert all(t == pytest.approx(0.5) for t in detector.received_thresholds)

    for idx, processed in enumerate(outputs):
        assert isinstance(processed, ProcessedFrame)
        validate_detection_result(processed.result)
        assert processed.result["source"] == {
            "source_type": "webcam",
            "source_name": "webcam_1",
            "frame_index": idx,
            "frame_width": 64,
            "frame_height": 48,
            "fps": 30.0,
        }
        # Detector received native BGR pixels
        assert np.array_equal(detector.received_frames[idx][47, 63], frames[idx][47, 63])

        # Annotated frame is RGB uint8 with drawn bounding box
        assert processed.annotated_frame is not None
        assert processed.annotated_frame.shape == (48, 64, 3)
        assert processed.annotated_frame.dtype == np.uint8
        expected_rgb = frames[idx][47, 63][::-1]
        assert np.array_equal(processed.annotated_frame[47, 63], expected_rgb)
        assert not np.array_equal(processed.annotated_frame[6, 20], expected_rgb)

    mock_cap.release.assert_called_once()
    assert webcam.is_open is False


def test_webcam_empty_detections_and_unknown_fps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty detections preserve RGB frame output and unknown FPS maps to None."""
    bgr_frame = _make_bgr_frame(32, 40, (15, 25, 35))
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.get.return_value = float("nan")
    mock_cap.read.return_value = (True, bgr_frame)
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=mock_cap))

    detector = _StubDetector(detections=[])
    webcam = WebcamStreamProcessor(detector)

    results = list(webcam.stream_frames(max_frames=1, annotate=True))
    assert len(results) == 1
    assert results[0].result["detections"] == []
    assert results[0].result["total_objects"] == 0
    assert results[0].result["source"]["fps"] is None
    assert results[0].annotated_frame is not None
    assert np.array_equal(results[0].annotated_frame[0, 0], np.array([35, 25, 15], dtype=np.uint8))
    mock_cap.release.assert_called_once()


def test_webcam_frame_limit_and_early_generator_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """stream_frames respects max_frames and releases capture on early close."""
    frames = [_make_bgr_frame(32, 32, (i, 0, 0)) for i in range(10)]

    # Frame limit behavior
    cap_limit = MagicMock()
    cap_limit.isOpened.return_value = True
    cap_limit.get.return_value = 30.0
    cap_limit.read.side_effect = [(True, f) for f in frames]
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=cap_limit))

    detector = _StubDetector(detections=[])
    limited = list(WebcamStreamProcessor(detector).stream_frames(max_frames=2, annotate=False))
    assert len(limited) == 2
    assert [r.result["source"]["frame_index"] for r in limited] == [0, 1]
    assert all(r.annotated_frame is None for r in limited)
    assert cap_limit.read.call_count == 2
    cap_limit.release.assert_called_once()

    # Early generator close
    cap_early = MagicMock()
    cap_early.isOpened.return_value = True
    cap_early.get.return_value = 30.0
    cap_early.read.side_effect = [(True, f) for f in frames]
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=cap_early))

    webcam = WebcamStreamProcessor(_StubDetector())
    gen = webcam.stream_frames()
    first = next(gen)
    assert first.result["source"]["frame_index"] == 0
    assert webcam.is_open is True
    gen.close()
    cap_early.release.assert_called_once()
    assert webcam.is_open is False


def test_webcam_initialization_read_and_inference_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Camera open failures, failed reads, and inference errors raise properly and release."""
    # Init failure: isOpened() -> False
    unopened_cap = MagicMock()
    unopened_cap.isOpened.return_value = False
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=unopened_cap))
    webcam = WebcamStreamProcessor(_StubDetector())
    with pytest.raises(StreamError):
        webcam.open()
    unopened_cap.release.assert_called_once()
    assert webcam.is_open is False

    # Init failure: VideoCapture raises
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(side_effect=RuntimeError("no device")))
    with pytest.raises(StreamError):
        webcam.open()

    # Failed frame read -> StreamError + release in stream_frames
    bad_read_cap = MagicMock()
    bad_read_cap.isOpened.return_value = True
    bad_read_cap.get.return_value = 30.0
    bad_read_cap.read.return_value = (False, None)
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=bad_read_cap))
    with pytest.raises(StreamError):
        list(WebcamStreamProcessor(_StubDetector()).stream_frames(max_frames=2))
    bad_read_cap.release.assert_called_once()

    # Read throwing exception -> StreamError + release
    crash_read_cap = MagicMock()
    crash_read_cap.isOpened.return_value = True
    crash_read_cap.get.return_value = 30.0
    crash_read_cap.read.side_effect = OSError("camera disconnected")
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=crash_read_cap))
    with pytest.raises(StreamError):
        list(WebcamStreamProcessor(_StubDetector()).stream_frames())
    crash_read_cap.release.assert_called_once()

    # Detector inference error -> InferenceError + release
    ok_frame = _make_bgr_frame(32, 32, (0, 0, 0))
    inf_err_cap = MagicMock()
    inf_err_cap.isOpened.return_value = True
    inf_err_cap.get.return_value = 30.0
    inf_err_cap.read.side_effect = [(True, ok_frame), (True, ok_frame)]
    monkeypatch.setattr(cv2, "VideoCapture", MagicMock(return_value=inf_err_cap))

    failing_cam = WebcamStreamProcessor(_StubDetector(fail_on_call=2))
    with pytest.raises(InferenceError):
        list(failing_cam.stream_frames(max_frames=5))
    inf_err_cap.release.assert_called_once()
    assert failing_cam.is_open is False


def test_webcam_invalid_configuration() -> None:
    """Invalid detector, camera_index, source_name, max_frames, or conf_threshold raise."""
    with pytest.raises(InvalidInputError):
        WebcamStreamProcessor("not_a_detector")  # type: ignore[arg-type]

    detector = _StubDetector()
    with pytest.raises(InvalidInputError):
        WebcamStreamProcessor(detector, camera_index=-1)
    with pytest.raises(InvalidInputError):
        WebcamStreamProcessor(detector, camera_index=True)
    with pytest.raises(InvalidInputError):
        WebcamStreamProcessor(detector, source_name="   ")

    webcam = WebcamStreamProcessor(detector)
    with pytest.raises(InvalidInputError):
        webcam.stream_frames(max_frames=0)
    with pytest.raises(InvalidInputError):
        webcam.stream_frames(max_frames=True)
    with pytest.raises(InvalidInputError):
        webcam.stream_frames(conf_threshold=1.5)
    with pytest.raises(StreamError):
        webcam.read_and_detect()
