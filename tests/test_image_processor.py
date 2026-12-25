"""Unit tests for ImageProcessor workflow, color-space conversion, and annotations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from src.contracts import (
    DetectionResult,
    InferenceError,
    InvalidInputError,
    ModelLoadError,
    ProcessedFrame,
    SourceMetadata,
    build_detection_result,
    validate_detection_result,
)
from src.image_processor import ImageProcessor, bgr_to_rgb, rgb_to_bgr, validate_image_array


class _StubDetector:
    """Mock DetectorProtocol returning deterministic detections and tracking calls."""

    def __init__(
        self,
        detections: list[dict[str, Any]] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._loaded = True
        self._detections = detections if detections is not None else [
            {
                "class_id": 0,
                "class_name": "person",
                "confidence": 0.91,
                "bbox": [10, 15, 60, 75],
            }
        ]
        self._error = error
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
        if self._error is not None:
            raise self._error
        return build_detection_result(
            detections=self._detections,
            inference_time=0.012,
            source=source,
            timestamp="2026-01-01T00:00:00+00:00",
        )

    def get_class_names(self) -> dict[int, str]:
        return {0: "person"}


def test_color_space_conversion_round_trip() -> None:
    """rgb_to_bgr and bgr_to_rgb convert channels accurately."""
    rgb = np.array(
        [[[255, 10, 0], [12, 34, 56]], [[0, 200, 100], [90, 80, 70]]],
        dtype=np.uint8,
    )
    bgr = rgb_to_bgr(rgb)
    assert bgr.shape == rgb.shape
    assert bgr.dtype == np.uint8
    assert np.array_equal(bgr[0, 0], np.array([0, 10, 255], dtype=np.uint8))
    assert np.array_equal(bgr[1, 0], np.array([100, 200, 0], dtype=np.uint8))
    assert np.array_equal(bgr_to_rgb(bgr), rgb)


def test_rgb_default_and_bgr_explicit_input_handling() -> None:
    """ImageProcessor converts RGB->BGR once by default and passes BGR directly."""
    detector = _StubDetector()
    processor = ImageProcessor(detector)

    rgb_input = np.zeros((100, 120, 3), dtype=np.uint8)
    rgb_input[:, :] = [210, 80, 30]  # R=210, G=80, B=30

    processed_rgb = processor.process_image(
        rgb_input,
        conf_threshold=0.35,
        source_name="camera_upload.jpg",
        annotate=True,
    )
    assert isinstance(processed_rgb, ProcessedFrame)
    assert detector.call_count == 1
    assert detector.received_thresholds[-1] == pytest.approx(0.35)
    # Detector receives BGR: [30, 80, 210]
    assert np.array_equal(detector.received_frames[-1][0, 0], np.array([30, 80, 210], dtype=np.uint8))

    # Output annotated_frame must be RGB uint8 with identical dimensions
    assert processed_rgb.annotated_frame is not None
    assert processed_rgb.annotated_frame.shape == (100, 120, 3)
    assert processed_rgb.annotated_frame.dtype == np.uint8
    # Unannotated background corner pixel remains RGB [210, 80, 30]
    assert np.array_equal(processed_rgb.annotated_frame[99, 119], np.array([210, 80, 30], dtype=np.uint8))

    # Explicit BGR input must reach detector directly without channel swap
    bgr_input = np.zeros((100, 120, 3), dtype=np.uint8)
    bgr_input[:, :] = [30, 80, 210]
    processed_bgr = processor.process_image(
        bgr_input,
        input_color_space="BGR",
        annotate=True,
    )
    assert detector.call_count == 2  # Reused same detector instance
    assert np.array_equal(detector.received_frames[-1][0, 0], np.array([30, 80, 210], dtype=np.uint8))
    assert processed_bgr.annotated_frame is not None
    assert np.array_equal(processed_bgr.annotated_frame[99, 119], np.array([210, 80, 30], dtype=np.uint8))


def test_bounding_box_annotation_draws_and_returns_rgb() -> None:
    """annotate_frame draws boxes/labels onto BGR copy and outputs RGB uint8."""
    frame_bgr = np.zeros((120, 160, 3), dtype=np.uint8)
    frame_bgr[:, :] = [20, 40, 60]  # B=20, G=40, R=60
    original_copy = frame_bgr.copy()

    result = build_detection_result(
        detections=[
            {"class_id": 0, "class_name": "person", "confidence": 0.95, "bbox": [15, 25, 90, 100]},
            {"class_id": 2, "class_name": "car", "confidence": 0.80, "bbox": [0, 0, 50, 30]},
        ],
        inference_time=0.01,
    )

    annotated_rgb = ImageProcessor.annotate_frame(frame_bgr, result)

    # Original BGR input must remain untouched
    assert np.array_equal(frame_bgr, original_copy)

    # Output format & dimensions
    assert annotated_rgb.shape == (120, 160, 3)
    assert annotated_rgb.dtype == np.uint8

    # Background pixel converted to RGB [60, 40, 20]
    assert np.array_equal(annotated_rgb[119, 159], np.array([60, 40, 20], dtype=np.uint8))

    # Bounding box edge pixels were modified by drawing
    assert not np.array_equal(annotated_rgb[25, 50], np.array([60, 40, 20], dtype=np.uint8))
    assert not np.array_equal(annotated_rgb[0, 25], np.array([60, 40, 20], dtype=np.uint8))


def test_empty_detections_preserves_rgb_output() -> None:
    """Empty detection results produce an unannotated RGB image with exact shape."""
    detector = _StubDetector(detections=[])
    processor = ImageProcessor(detector)

    rgb_input = np.full((64, 80, 3), fill_value=120, dtype=np.uint8)
    rgb_input[5, 5] = [10, 20, 30]

    processed = processor.process_image(rgb_input, annotate=True)
    validate_detection_result(processed.result)
    assert processed.result["detections"] == []
    assert processed.result["total_objects"] == 0
    assert processed.annotated_frame is not None
    assert processed.annotated_frame.shape == (64, 80, 3)
    assert processed.annotated_frame.dtype == np.uint8
    assert np.array_equal(processed.annotated_frame, rgb_input)


def test_original_image_immutability() -> None:
    """Neither RGB nor BGR caller arrays are mutated by ImageProcessor."""
    detector = _StubDetector(
        detections=[
            {"class_id": 1, "class_name": "dog", "confidence": 0.88, "bbox": [5, 5, 45, 45]}
        ]
    )
    processor = ImageProcessor(detector)

    rgb_input = np.random.default_rng(42).integers(0, 256, size=(60, 60, 3), dtype=np.uint8)
    rgb_snapshot = rgb_input.copy()
    processor.process_image(rgb_input, input_color_space="RGB", annotate=True)
    assert np.array_equal(rgb_input, rgb_snapshot)

    bgr_input = np.random.default_rng(99).integers(0, 256, size=(60, 60, 3), dtype=np.uint8)
    bgr_snapshot = bgr_input.copy()
    processor.process_image(bgr_input, input_color_space="BGR", annotate=True)
    assert np.array_equal(bgr_input, bgr_snapshot)


def test_process_file_decodes_image_and_rejects_invalid_files(tmp_path: Path) -> None:
    """process_file loads valid image files in BGR and rejects corrupt/missing files."""
    detector = _StubDetector()
    processor = ImageProcessor(detector)

    # Create a solid BGR blue image on disk: [255, 0, 0] -> RGB [0, 0, 255]
    image_path = tmp_path / "sample.png"
    disk_bgr = np.zeros((90, 110, 3), dtype=np.uint8)
    disk_bgr[:, :] = [255, 0, 0]
    assert cv2.imwrite(str(image_path), disk_bgr)

    processed = processor.process_file(image_path, conf_threshold=0.5, annotate=True)
    assert processed.result["source"] == {
        "source_type": "image",
        "source_name": "sample.png",
        "frame_index": None,
        "frame_width": 110,
        "frame_height": 90,
    }
    assert processed.annotated_frame is not None
    assert processed.annotated_frame.shape == (90, 110, 3)
    assert np.array_equal(processed.annotated_frame[89, 109], np.array([0, 0, 255], dtype=np.uint8))

    # Unsupported / corrupt file raises InvalidInputError
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not an image", encoding="utf-8")
    with pytest.raises(InvalidInputError):
        processor.process_file(bad_file)

    with pytest.raises(InvalidInputError):
        processor.process_file(tmp_path / "does_not_exist.png")

    with pytest.raises(InvalidInputError):
        processor.process_file("   ")


def test_invalid_inputs_and_detector_errors_propagate() -> None:
    """Invalid image shapes/dtypes/args raise InvalidInputError; detector errors propagate."""
    with pytest.raises(InvalidInputError):
        ImageProcessor("invalid_detector")  # type: ignore[arg-type]

    valid_img = np.zeros((32, 32, 3), dtype=np.uint8)
    processor = ImageProcessor(_StubDetector())

    for bad_img in (
        None,
        [[[0, 0, 0]]],
        np.zeros((32, 32), dtype=np.uint8),
        np.zeros((32, 32, 4), dtype=np.uint8),
        np.zeros((0, 32, 3), dtype=np.uint8),
        np.zeros((32, 32, 3), dtype=np.float32),
    ):
        with pytest.raises(InvalidInputError):
            validate_image_array(bad_img)
        with pytest.raises(InvalidInputError):
            processor.process_image(bad_img)  # type: ignore[arg-type]

    with pytest.raises(InvalidInputError):
        processor.process_image(valid_img, input_color_space="YUV")  # type: ignore[arg-type]
    with pytest.raises(InvalidInputError):
        processor.process_image(valid_img, conf_threshold=1.5)
    with pytest.raises(InvalidInputError):
        processor.process_image(valid_img, source_name="  ")

    unloaded_proc = ImageProcessor(_StubDetector(error=ModelLoadError("not loaded")))
    with pytest.raises(ModelLoadError):
        unloaded_proc.process_image(valid_img)

    failing_proc = ImageProcessor(_StubDetector(error=InferenceError("inference crashed")))
    with pytest.raises(InferenceError):
        failing_proc.process_image(valid_img)


def test_neighboring_box_labels_fit_without_overlap():
    from src.image_processor import place_label

    labels = []
    first = place_label(140, 45, 115, 80, 20, 220, 160, labels)
    second = place_label(180, 45, 115, 80, 20, 220, 160, labels)
    assert first[3] <= second[1]
    assert all(0 <= left < right < 220 and 0 <= top < bottom < 160
               for left, top, right, bottom in labels)
