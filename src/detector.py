"""YOLO object detector implementation for VisionX AI.

Ownership: Developer A (Computer Vision).

Color-Space Convention:
    ``ObjectDetector.detect()`` expects a **BGR** ``uint8`` NumPy array of shape
    ``(height, width, 3)`` matching OpenCV and Ultralytics YOLO NumPy input.
    No internal BGR/RGB conversion is performed here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from src.contracts import (
    DetectionItem,
    DetectionResult,
    DetectorProtocol,
    InferenceError,
    InvalidInputError,
    ModelLoadError,
    SourceMetadata,
    VisionXError,
    build_detection_result,
    validate_confidence,
    validate_detection_item,
    validate_source_metadata,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _validate_bgr_frame(frame: Any) -> NDArray[np.uint8]:
    """Validate that ``frame`` is a non-empty 3-channel BGR ``uint8`` ndarray."""
    if frame is None:
        raise InvalidInputError("Input frame cannot be None.")
    if not isinstance(frame, np.ndarray):
        raise InvalidInputError(
            f"Input frame must be a numpy.ndarray, got {type(frame).__name__}."
        )
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise InvalidInputError(
            f"Input frame must have shape (height, width, 3), got {frame.shape!r}."
        )
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise InvalidInputError(
            f"Input frame dimensions must be positive, got {frame.shape!r}."
        )
    if frame.dtype != np.uint8:
        raise InvalidInputError(
            f"Input frame dtype must be uint8, got {frame.dtype}."
        )
    return frame


def _normalize_class_names(raw_names: Any) -> dict[int, str]:
    """Normalize Ultralytics ``model.names`` (dict or sequence) into ``dict[int, str]``."""
    if isinstance(raw_names, Mapping):
        items = raw_names.items()
    elif isinstance(raw_names, Sequence) and not isinstance(raw_names, (str, bytes)):
        items = enumerate(raw_names)
    else:
        raise ModelLoadError(
            f"Loaded YOLO model has invalid or missing 'names' mapping: {raw_names!r}."
        )

    class_names: dict[int, str] = {}
    for raw_id, raw_label in items:
        if isinstance(raw_id, bool):
            raise ModelLoadError(f"Invalid class ID in model names: {raw_id!r}.")
        try:
            class_id = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise ModelLoadError(f"Invalid class ID in model names: {raw_id!r}.") from exc

        if class_id < 0:
            raise ModelLoadError(f"Class ID must be non-negative, got {class_id}.")
        label = str(raw_label).strip()
        if not label:
            raise ModelLoadError(f"Class label for ID {class_id} cannot be empty.")
        class_names[class_id] = label

    if not class_names:
        raise ModelLoadError("Loaded YOLO model contains an empty class names mapping.")
    return class_names


def _to_python_list(values: Any) -> list[Any]:
    """Convert a tensor, NumPy array, or sequence into a Python list."""
    if values is None:
        return []
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        result = values.tolist()
        return list(result) if isinstance(result, (list, tuple)) else [result]
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return list(values)
    raise InferenceError(f"Unsupported prediction tensor/array type: {type(values).__name__}.")


def _clamp_bbox(
    raw_box: Sequence[Any],
    *,
    frame_width: int,
    frame_height: int,
) -> list[int]:
    """Round, validate, and clamp an ``[x1, y1, x2, y2]`` box to frame bounds."""
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        raise InferenceError(f"Expected 4 bounding box coordinates, got {raw_box!r}.")

    coords: list[int] = []
    for coord in raw_box:
        if isinstance(coord, bool) or not isinstance(coord, (int, float)):
            raise InferenceError(f"Bounding box coordinate must be numeric, got {raw_box!r}.")
        if np.isnan(coord) or np.isinf(coord):
            raise InferenceError(f"Bounding box coordinate must be finite, got {raw_box!r}.")
        coords.append(int(round(float(coord))))

    x1 = max(0, min(coords[0], frame_width))
    y1 = max(0, min(coords[1], frame_height))
    x2 = max(0, min(coords[2], frame_width))
    y2 = max(0, min(coords[3], frame_height))

    if x2 < x1 or y2 < y1:
        raise InferenceError(
            f"Bounding box coordinates must satisfy x1 <= x2 and y1 <= y2, got {[x1, y1, x2, y2]!r}."
        )
    return [x1, y1, x2, y2]


class ObjectDetector(DetectorProtocol):
    """Object detector backed by Ultralytics YOLO.

    Args:
        model_path: Path to a local YOLO weights file (e.g. ``models/yolo11n.pt``).
        device: Target compute device (e.g. ``"cpu"``, ``"cuda:0"``, or ``None`` for auto).
        conf_threshold: Default confidence threshold in ``[0.0, 1.0]``.
        iou_threshold: Default IoU threshold for non-max suppression in ``[0.0, 1.0]``.
    """

    def __init__(
        self,
        model_path: str | Path = Path("models/yolo11n.pt"),
        *,
        device: str | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> None:
        if not str(model_path).strip():
            raise InvalidInputError("model_path must be a non-empty path.")
        if device is not None and (not isinstance(device, str) or not device.strip()):
            raise InvalidInputError(f"device must be None or a non-empty string, got {device!r}.")

        self.model_path: Path = Path(model_path)
        self.device: str | None = device.strip() if device is not None else None
        self.conf_threshold: float = validate_confidence(conf_threshold, name="conf_threshold")
        self.iou_threshold: float = validate_confidence(iou_threshold, name="iou_threshold")
        self._model: Any = None
        self.image_size = 640
        self._predict_lock = threading.Lock()
        self._class_names: dict[int, str] = {}

    def configured(self, *, iou_threshold: float, image_size: int) -> ObjectDetector:
        """Share loaded weights and their lock, never mutable inference options."""
        if image_size not in (320, 480, 640, 960):
            raise InvalidInputError("Unsupported inference image size.")
        view = copy(self)
        view.iou_threshold = validate_confidence(iou_threshold, name="iou_threshold")
        view.image_size = image_size
        return view

    @property
    def is_loaded(self) -> bool:
        """Return True when the underlying YOLO model has been loaded."""
        return self._model is not None

    def load_model(self) -> None:
        """Load the local YOLO model once from ``self.model_path``.

        Subsequent calls when ``self.is_loaded`` is already ``True`` reuse the
        loaded model instance without re-initializing weights.

        Raises:
            ModelLoadError: If the local weights file does not exist, is not a file,
                or fails to load/validate via Ultralytics.
        """
        if self.is_loaded:
            return

        if not self.model_path.is_file():
            raise ModelLoadError(
                f"Model weights file not found at '{self.model_path}'. "
                "Place a local weight file in models/ before loading."
            )

        try:
            from ultralytics import YOLO

            model = YOLO(str(self.model_path))
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load YOLO model from '{self.model_path}': {exc}"
            ) from exc

        if not callable(getattr(model, "predict", None)):
            raise ModelLoadError(
                f"Loaded YOLO object from '{self.model_path}' does not expose a callable predict() method."
            )
        task = getattr(model, "task", None)
        if isinstance(task, str) and task != "detect":
            raise ModelLoadError(f"Expected an object detection model, got task '{task}'.")

        class_names = _normalize_class_names(getattr(model, "names", None))
        self._model = model
        self._class_names = class_names

    def detect(
        self,
        frame: Any,
        *,
        conf_threshold: float | None = None,
        source: SourceMetadata | None = None,
        timings: dict[str, float] | None = None,
    ) -> DetectionResult:
        """Run object detection on a single **BGR** ``uint8`` frame.

        Args:
            frame: Input BGR ``uint8`` image/frame array of shape ``(height, width, 3)``.
            conf_threshold: Optional per-call confidence threshold override in ``[0.0, 1.0]``.
            source: Optional source metadata attached to the returned result.
            timings: Optional caller-owned stage timings in ms from Ultralytics Results.speed.

        Raises:
            InvalidInputError: If ``frame``, ``conf_threshold``, or ``source`` is invalid.
            ModelLoadError: If called before :meth:`load_model` succeeds.
            InferenceError: If YOLO inference or prediction parsing fails.
        """
        validated_frame = _validate_bgr_frame(frame)
        effective_conf = (
            validate_confidence(conf_threshold, name="conf_threshold")
            if conf_threshold is not None
            else self.conf_threshold
        )
        validated_source: SourceMetadata = (
            validate_source_metadata(source) if source is not None else {}
        )

        if not self.is_loaded:
            raise ModelLoadError("Detector model is not loaded. Call load_model() before detect().")

        frame_height, frame_width = int(validated_frame.shape[0]), int(validated_frame.shape[1])

        predict_kwargs: dict[str, Any] = {
            "source": validated_frame,
            "conf": effective_conf,
            "iou": self.iou_threshold,
            "imgsz": self.image_size,
            "save": False,
            "verbose": False,
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device

        with self._predict_lock:
            try:
                start_time = time.perf_counter()
                raw_results = self._model.predict(**predict_kwargs)
                inference_time = time.perf_counter() - start_time

                if timings is not None and raw_results:
                    speed = getattr(raw_results[0], "speed", None)
                    if isinstance(speed, Mapping):
                        for key in ("preprocess", "inference", "postprocess"):
                            value = speed.get(key)
                            if isinstance(value, (int, float)) and np.isfinite(value) and value >= 0:
                                timings[f"yolo_{key}"] = float(value)
                detections = self._extract_detections(
                    raw_results,
                    frame_width=frame_width,
                    frame_height=frame_height,
                )
            except VisionXError:
                raise
            except Exception as exc:
                raise InferenceError(f"YOLO inference failed: {exc}") from exc
            finally:
                # Ultralytics 8.4.236 rebuilds these per call. The NumPy loader
                # also owns images via dataset.im0. Detach, never mutate Results
                # or input arrays used by callers for annotation and tracking.
                predictor = getattr(self._model, "predictor", None)
                for field in ("results", "batch", "dataset", "plotted_img"):
                    if getattr(predictor, field, None) is not None:
                        setattr(predictor, field, None)

        resolved_source: SourceMetadata = dict(validated_source)  # type: ignore[assignment]
        resolved_source.setdefault("frame_width", frame_width)
        resolved_source.setdefault("frame_height", frame_height)

        return build_detection_result(
            detections,
            inference_time,
            source=resolved_source,
        )

    def _extract_detections(
        self,
        raw_results: Any,
        *,
        frame_width: int,
        frame_height: int,
    ) -> list[DetectionItem]:
        """Parse Ultralytics ``Results`` into validated :class:`DetectionItem` entries."""
        if not raw_results:
            return []

        first_result = raw_results[0]
        boxes = getattr(first_result, "boxes", None)
        if boxes is None:
            return []

        xyxy_rows = _to_python_list(getattr(boxes, "xyxy", None))
        conf_rows = _to_python_list(getattr(boxes, "conf", None))
        cls_rows = _to_python_list(getattr(boxes, "cls", None))

        if not (len(xyxy_rows) == len(conf_rows) == len(cls_rows)):
            raise InferenceError(
                "Inconsistent prediction lengths returned by YOLO Boxes "
                f"(xyxy={len(xyxy_rows)}, conf={len(conf_rows)}, cls={len(cls_rows)})."
            )

        if not xyxy_rows:
            return []

        result_names_raw = getattr(first_result, "names", None)
        if result_names_raw:
            try:
                class_map = _normalize_class_names(result_names_raw)
            except ModelLoadError as exc:
                raise InferenceError(f"Invalid class names returned in YOLO result: {exc}") from exc
        else:
            class_map = self._class_names

        detections: list[DetectionItem] = []
        for raw_box, raw_conf, raw_cls in zip(xyxy_rows, conf_rows, cls_rows):
            if isinstance(raw_cls, bool) or not isinstance(raw_cls, (int, float)):
                raise InferenceError(f"Invalid class ID returned by YOLO: {raw_cls!r}.")
            if np.isnan(raw_cls) or np.isinf(raw_cls):
                raise InferenceError(f"Non-finite class ID returned by YOLO: {raw_cls!r}.")

            class_id = int(raw_cls)
            if class_id < 0:
                raise InferenceError(f"Negative class ID returned by YOLO: {class_id}.")

            if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
                raise InferenceError(f"Invalid confidence score returned by YOLO: {raw_conf!r}.")
            if np.isnan(raw_conf) or np.isinf(raw_conf):
                raise InferenceError(f"Non-finite confidence score returned by YOLO: {raw_conf!r}.")

            try:
                confidence = validate_confidence(float(raw_conf), name="confidence")
            except InvalidInputError as exc:
                raise InferenceError(f"Out-of-range confidence returned by YOLO: {exc}") from exc

            bbox = _clamp_bbox(raw_box, frame_width=frame_width, frame_height=frame_height)
            class_name = class_map.get(class_id, f"class_{class_id}")

            item = validate_detection_item(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": bbox,
                }
            )
            detections.append(item)

        return detections

    def get_class_names(self) -> dict[int, str]:
        """Return the loaded model's class ID to label mapping."""
        if not self.is_loaded:
            raise ModelLoadError("Detector model is not loaded. Call load_model() first.")
        return dict(self._class_names)
