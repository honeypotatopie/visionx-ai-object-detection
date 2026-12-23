"""Unit tests for shared detection contracts and Computer Vision interfaces."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.contracts import (
    DetectionResult,
    DetectorProtocol,
    InferenceError,
    InvalidInputError,
    ModelLoadError,
    ProcessedFrame,
    SourceMetadata,
    StreamError,
    build_detection_result,
    validate_detection_item,
    validate_detection_result,
    validate_source_metadata,
)
from src.detector import ObjectDetector
from src.image_processor import ImageProcessor, bgr_to_rgb, rgb_to_bgr, validate_image_array
from src.video_processor import VideoProcessor
from src.webcam import WebcamStreamProcessor


class MockDetector:
    """In-memory mock implementing DetectorProtocol without loading YOLO weights."""

    def __init__(self) -> None:
        self._loaded = True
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
        self.received_frames.append(frame.copy())
        self.received_sources.append(source)
        self.received_thresholds.append(conf_threshold)
        return build_detection_result(
            detections=[
                {
                    "class_id": 0,
                    "class_name": "person",
                    "confidence": 0.92,
                    "bbox": [1, 2, 10, 20],
                }
            ],
            inference_time=0.015,
            source=source,
            timestamp="2026-01-01T00:00:00+00:00",
        )

    def get_class_names(self) -> dict[int, str]:
        return {0: "person"}


def test_build_and_validate_detection_result() -> None:
    """Valid detection payloads pass contract validation cleanly."""
    result = build_detection_result(
        detections=[
            {
                "class_id": 0,
                "class_name": "person",
                "confidence": 0.95,
                "bbox": [100, 120, 250, 400],
            }
        ],
        inference_time=0.025,
        source={
            "source_type": "image",
            "source_name": "street.jpg",
            "frame_index": None,
            "frame_width": 640,
            "frame_height": 480,
            "fps": None,
        },
        timestamp="2026-01-01T00:00:00+00:00",
    )

    assert result["total_objects"] == 1
    assert result["inference_time"] == pytest.approx(0.025)
    assert result["detections"][0]["class_name"] == "person"
    assert result["source"]["source_type"] == "image"
    assert result["source"]["frame_width"] == 640


def test_source_metadata_validation() -> None:
    """SourceMetadata accepts valid entries and rejects malformed metadata."""
    valid = validate_source_metadata(
        {
            "source_type": "video",
            "source_name": " traffic.mp4 ",
            "frame_index": 0,
            "frame_width": 1280,
            "frame_height": 720,
            "fps": 30,
        }
    )
    assert valid["source_name"] == "traffic.mp4"
    assert valid["fps"] == pytest.approx(30.0)
    assert validate_source_metadata({}) == {}

    invalid_cases: list[dict[str, Any]] = [
        {"source_type": "rtsp"},
        {"source_type": None},
        {"source_name": "   "},
        {"frame_index": -1},
        {"frame_index": True},
        {"frame_width": 0},
        {"frame_height": -480},
        {"frame_width": True},
        {"fps": 0},
        {"fps": -24.0},
        {"unknown_key": 123},
    ]
    for bad_source in invalid_cases:
        with pytest.raises(InvalidInputError):
            validate_source_metadata(bad_source)

    with pytest.raises(InvalidInputError):
        validate_detection_result(
            {
                "detections": [],
                "total_objects": 0,
                "inference_time": 0.01,
                "source": {"source_type": "invalid"},
            }
        )


def test_validate_detection_item_rejects_invalid_bbox_and_confidence() -> None:
    """Invalid bounding boxes and confidence scores raise InvalidInputError."""
    with pytest.raises(InvalidInputError):
        validate_detection_item(
            {
                "class_id": 0,
                "class_name": "person",
                "confidence": 1.25,
                "bbox": [10, 20, 30, 40],
            }
        )

    with pytest.raises(InvalidInputError):
        validate_detection_item(
            {
                "class_id": 0,
                "class_name": "person",
                "confidence": 0.8,
                "bbox": [100, 20, 50, 40],
            }
        )


def test_validate_detection_result_rejects_count_mismatch() -> None:
    """Mismatched total_objects vs len(detections) raises InvalidInputError."""
    with pytest.raises(InvalidInputError):
        validate_detection_result(
            {
                "detections": [],
                "total_objects": 2,
                "inference_time": 0.01,
            }
        )


def test_object_detector_contract_and_no_fake_results(tmp_path: Path) -> None:
    """ObjectDetector conforms to DetectorProtocol and never returns fake detections."""
    detector = ObjectDetector(model_path=Path("models/nonexistent_model.pt"))
    assert isinstance(detector, DetectorProtocol)
    assert detector.is_loaded is False

    with pytest.raises(ModelLoadError):
        detector.load_model()

    with pytest.raises(ModelLoadError):
        detector.get_class_names()

    with pytest.raises(ModelLoadError):
        detector.detect(frame=np.zeros((16, 16, 3), dtype=np.uint8))

    with pytest.raises(InvalidInputError):
        detector.detect(frame=None)

    with pytest.raises(InvalidInputError):
        detector.detect(
            frame=np.zeros((16, 16, 3), dtype=np.uint8),
            source={"frame_width": -1},  # type: ignore[typeddict-item]
        )

    dummy_weights = tmp_path / "dummy.pt"
    dummy_weights.write_bytes(b"corrupt")
    bad_detector = ObjectDetector(model_path=dummy_weights)
    with pytest.raises(ModelLoadError):
        bad_detector.load_model()


def test_object_detector_rejects_invalid_thresholds_and_device() -> None:
    """Out-of-range thresholds or invalid device strings raise InvalidInputError."""
    with pytest.raises(InvalidInputError):
        ObjectDetector(conf_threshold=-0.1)

    with pytest.raises(InvalidInputError):
        ObjectDetector(iou_threshold=1.5)

    with pytest.raises(InvalidInputError):
        ObjectDetector(device="   ")


class _FakeTensor:
    """Minimal PyTorch-like tensor stub exposing detach/cpu/tolist."""

    def __init__(self, data: Any) -> None:
        self._data = data

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def tolist(self) -> Any:
        return self._data


def test_object_detector_load_model_reuses_instance_and_validates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ObjectDetector loads once, reuses the model, and validates weights/names."""
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"weights")

    mock_yolo_instance = MagicMock()
    mock_yolo_instance.names = ["person", "bicycle", "car"]
    mock_yolo_cls = MagicMock(return_value=mock_yolo_instance)
    monkeypatch.setattr("ultralytics.YOLO", mock_yolo_cls)

    detector = ObjectDetector(model_path=weights, device="cpu")
    detector.load_model()
    assert detector.is_loaded is True
    assert detector.get_class_names() == {0: "person", 1: "bicycle", 2: "car"}

    # Mutating returned dict must not mutate internal mapping
    names_copy = detector.get_class_names()
    names_copy[0] = "mutated"
    assert detector.get_class_names()[0] == "person"

    # Subsequent load_model() calls must reuse the already loaded model
    detector.load_model()
    mock_yolo_cls.assert_called_once_with(str(weights))

    # Directory path must be rejected before calling YOLO()
    dir_detector = ObjectDetector(model_path=tmp_path)
    with pytest.raises(ModelLoadError):
        dir_detector.load_model()

    # Model missing names raises ModelLoadError
    bad_names_instance = MagicMock()
    bad_names_instance.names = {}
    monkeypatch.setattr("ultralytics.YOLO", MagicMock(return_value=bad_names_instance))
    with pytest.raises(ModelLoadError):
        ObjectDetector(model_path=weights).load_model()


def test_object_detector_detect_with_mocked_yolo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ObjectDetector runs mocked YOLO inference and returns validated DetectionResult."""
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"weights")

    boxes = SimpleNamespace(
        xyxy=_FakeTensor([[-4.2, 5.6, 105.9, 60.4], [10.0, 12.0, 30.0, 40.0]]),
        conf=_FakeTensor([0.951, 0.62]),
        cls=_FakeTensor([0.0, 2.0]),
    )
    fake_result = SimpleNamespace(boxes=boxes, names={0: "person", 2: "car"})
    mock_yolo_instance = MagicMock()
    mock_yolo_instance.names = {0: "person", 2: "car"}
    mock_yolo_instance.predict.return_value = [fake_result]
    monkeypatch.setattr("ultralytics.YOLO", MagicMock(return_value=mock_yolo_instance))

    detector = ObjectDetector(
        model_path=weights,
        device="cpu",
        conf_threshold=0.25,
        iou_threshold=0.5,
    )
    detector.load_model()

    frame_bgr = np.zeros((48, 64, 3), dtype=np.uint8)
    caller_source: SourceMetadata = {"source_type": "webcam", "source_name": "cam_0", "frame_index": 3}
    result = detector.detect(frame_bgr, conf_threshold=0.4, source=caller_source)

    # Verify predict kwargs and no mutation of caller_source
    mock_yolo_instance.predict.assert_called_once()
    call_kwargs = mock_yolo_instance.predict.call_args.kwargs
    assert call_kwargs["source"] is frame_bgr
    assert call_kwargs["conf"] == pytest.approx(0.4)
    assert call_kwargs["iou"] == pytest.approx(0.5)
    assert call_kwargs["device"] == "cpu"
    assert call_kwargs["verbose"] is False
    assert "frame_width" not in caller_source

    validated = validate_detection_result(result)
    assert validated["total_objects"] == 2
    assert validated["inference_time"] >= 0.0
    assert validated["source"] == {
        "source_type": "webcam",
        "source_name": "cam_0",
        "frame_index": 3,
        "frame_width": 64,
        "frame_height": 48,
    }
    assert validated["detections"][0] == {
        "class_id": 0,
        "class_name": "person",
        "confidence": pytest.approx(0.951),
        "bbox": [0, 6, 64, 48],
    }
    assert validated["detections"][1] == {
        "class_id": 2,
        "class_name": "car",
        "confidence": pytest.approx(0.62),
        "bbox": [10, 12, 30, 40],
    }


def test_object_detector_detect_empty_detections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty YOLO prediction outputs return valid zero-detection results cleanly."""
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"weights")

    mock_yolo_instance = MagicMock()
    mock_yolo_instance.names = {0: "person"}
    monkeypatch.setattr("ultralytics.YOLO", MagicMock(return_value=mock_yolo_instance))

    detector = ObjectDetector(model_path=weights)
    detector.load_model()
    frame_bgr = np.zeros((32, 32, 3), dtype=np.uint8)

    for empty_output in (
        [],
        [SimpleNamespace(boxes=None, names={0: "person"})],
        [
            SimpleNamespace(
                boxes=SimpleNamespace(
                    xyxy=np.empty((0, 4), dtype=np.float32),
                    conf=np.empty((0,), dtype=np.float32),
                    cls=np.empty((0,), dtype=np.float32),
                ),
                names={0: "person"},
            )
        ],
    ):
        mock_yolo_instance.predict.return_value = empty_output
        result = detector.detect(frame_bgr)
        assert result["detections"] == []
        assert result["total_objects"] == 0
        assert result["source"]["frame_width"] == 32
        assert result["source"]["frame_height"] == 32


def test_object_detector_detect_validates_bgr_frames_and_inference_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ObjectDetector rejects invalid BGR frames and wraps malformed model outputs."""
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"weights")

    mock_yolo_instance = MagicMock()
    mock_yolo_instance.names = {0: "person"}
    monkeypatch.setattr("ultralytics.YOLO", MagicMock(return_value=mock_yolo_instance))

    detector = ObjectDetector(model_path=weights)
    detector.load_model()

    for bad_frame in (
        None,
        [[[0, 0, 0]]],
        np.zeros((16, 16), dtype=np.uint8),
        np.zeros((16, 16, 4), dtype=np.uint8),
        np.zeros((0, 16, 3), dtype=np.uint8),
        np.zeros((16, 16, 3), dtype=np.float32),
    ):
        with pytest.raises(InvalidInputError):
            detector.detect(bad_frame)

    frame_bgr = np.zeros((32, 32, 3), dtype=np.uint8)

    with pytest.raises(InvalidInputError):
        detector.detect(frame_bgr, conf_threshold=1.2)

    mock_yolo_instance.predict.side_effect = RuntimeError("CUDA OOM")
    with pytest.raises(InferenceError):
        detector.detect(frame_bgr)
    mock_yolo_instance.predict.side_effect = None

    # Out-of-range confidence from model -> InferenceError
    mock_yolo_instance.predict.return_value = [
        SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=[[1, 2, 10, 20]],
                conf=[1.5],
                cls=[0],
            ),
            names={0: "person"},
        )
    ]
    with pytest.raises(InferenceError):
        detector.detect(frame_bgr)

    # Inverted bbox coordinates from model -> InferenceError
    mock_yolo_instance.predict.return_value = [
        SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=[[20, 2, 10, 20]],
                conf=[0.9],
                cls=[0],
            ),
            names={0: "person"},
        )
    ]
    with pytest.raises(InferenceError):
        detector.detect(frame_bgr)


def test_rgb_bgr_conversion_and_image_validation() -> None:
    """RGB/BGR helpers swap channels accurately and validate image arrays."""
    rgb = np.array([[[255, 128, 0], [10, 20, 30]]], dtype=np.uint8)
    bgr = rgb_to_bgr(rgb)
    assert np.array_equal(bgr[0, 0], np.array([0, 128, 255], dtype=np.uint8))
    assert np.array_equal(bgr[0, 1], np.array([30, 20, 10], dtype=np.uint8))

    round_trip = bgr_to_rgb(bgr)
    assert np.array_equal(round_trip, rgb)

    with pytest.raises(InvalidInputError):
        validate_image_array(None)
    with pytest.raises(InvalidInputError):
        validate_image_array([[1, 2, 3]])
    with pytest.raises(InvalidInputError):
        validate_image_array(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(InvalidInputError):
        validate_image_array(np.zeros((10, 10, 4), dtype=np.uint8))
    with pytest.raises(InvalidInputError):
        validate_image_array(np.zeros((0, 10, 3), dtype=np.uint8))
    with pytest.raises(InvalidInputError):
        validate_image_array(np.zeros((10, 10, 3), dtype=np.float32))


def test_image_processor_with_mock_detector_and_color_spaces(tmp_path: Path) -> None:
    """ImageProcessor normalizes RGB->BGR once at boundary and preserves BGR input."""
    mock_detector = MockDetector()
    processor = ImageProcessor(mock_detector)

    rgb_image = np.zeros((24, 32, 3), dtype=np.uint8)
    rgb_image[:, :] = [200, 100, 50]  # R=200, G=100, B=50

    processed_from_rgb = processor.process_image(
        rgb_image,
        input_color_space="RGB",
        conf_threshold=0.4,
        source_name="upload.png",
        annotate=False,
    )
    assert isinstance(processed_from_rgb, ProcessedFrame)
    assert processed_from_rgb.annotated_frame is None
    assert processed_from_rgb.result["total_objects"] == 1
    assert processed_from_rgb.result["source"] == {
        "source_type": "image",
        "source_name": "upload.png",
        "frame_index": None,
        "frame_width": 32,
        "frame_height": 24,
    }
    assert mock_detector.received_thresholds[-1] == pytest.approx(0.4)
    # Detector must receive BGR: [50, 100, 200]
    assert np.array_equal(mock_detector.received_frames[-1][0, 0], np.array([50, 100, 200], dtype=np.uint8))

    bgr_image = np.zeros((24, 32, 3), dtype=np.uint8)
    bgr_image[:, :] = [50, 100, 200]
    processor.process_image(
        bgr_image,
        input_color_space="BGR",
        annotate=False,
    )
    assert np.array_equal(mock_detector.received_frames[-1][0, 0], np.array([50, 100, 200], dtype=np.uint8))

    with pytest.raises(InvalidInputError):
        processor.process_image(rgb_image, input_color_space="HSV", annotate=False)  # type: ignore[arg-type]
    with pytest.raises(InvalidInputError):
        processor.process_file(tmp_path / "missing.jpg")

    annotated_result = processor.process_image(rgb_image, annotate=True)
    assert annotated_result.annotated_frame is not None
    assert annotated_result.annotated_frame.shape == (24, 32, 3)
    assert annotated_result.annotated_frame.dtype == np.uint8


def test_video_processor_validates_parameters(tmp_path: Path) -> None:
    """VideoProcessor validates path, stride, max_frames, and confidence parameters."""
    with pytest.raises(InvalidInputError):
        VideoProcessor("not_a_detector")  # type: ignore[arg-type]

    processor = VideoProcessor(MockDetector())
    with pytest.raises(InvalidInputError):
        list(processor.process_video(tmp_path / "missing.mp4"))

    dummy_video = tmp_path / "sample.mp4"
    dummy_video.write_bytes(b"")

    with pytest.raises(InvalidInputError):
        list(processor.process_video(dummy_video, frame_stride=0))
    with pytest.raises(InvalidInputError):
        list(processor.process_video(dummy_video, frame_stride=True))
    with pytest.raises(InvalidInputError):
        list(processor.process_video(dummy_video, max_frames=0))
    with pytest.raises(InvalidInputError):
        list(processor.process_video(dummy_video, max_frames=True))
    with pytest.raises(InvalidInputError):
        list(processor.process_video(dummy_video, conf_threshold=1.5))

    with pytest.raises(StreamError):
        list(processor.process_video(dummy_video, frame_stride=2, max_frames=5, conf_threshold=0.5))


def test_webcam_lifecycle_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """WebcamStreamProcessor releases capture resources cleanly on close and context exit."""
    with pytest.raises(InvalidInputError):
        WebcamStreamProcessor("not_a_detector")  # type: ignore[arg-type]

    detector = MockDetector()
    with pytest.raises(InvalidInputError):
        WebcamStreamProcessor(detector, camera_index=-1)
    with pytest.raises(InvalidInputError):
        WebcamStreamProcessor(detector, camera_index=True)

    webcam = WebcamStreamProcessor(detector, camera_index=0)
    assert webcam.is_open is False
    with pytest.raises(StreamError):
        webcam.read_and_detect()
    with pytest.raises(InvalidInputError):
        webcam.read_and_detect(conf_threshold=-0.2)

    fake_capture = MagicMock()

    def fake_open(self: WebcamStreamProcessor) -> None:
        self._capture = fake_capture
        self._frame_index = 4

    monkeypatch.setattr(WebcamStreamProcessor, "open", fake_open)

    with pytest.raises(RuntimeError):
        with WebcamStreamProcessor(detector, camera_index=0) as stream:
            assert stream.is_open is True
            assert stream._frame_index == 4
            raise RuntimeError("Simulated consumer failure")

    fake_capture.release.assert_called_once()
    assert stream.is_open is False
    assert stream._frame_index == 0
