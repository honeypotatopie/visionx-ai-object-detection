"""YOLO object detector wrapper interface for VisionX AI.

Ownership: Developer A (Computer Vision).

Color-Space Convention:
    ``ObjectDetector.detect()`` expects a **BGR** ``uint8`` NumPy array of shape
    ``(height, width, 3)`` matching OpenCV and Ultralytics YOLO NumPy input.
    No internal BGR/RGB conversion is performed here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.contracts import (
    DetectionResult,
    DetectorProtocol,
    InvalidInputError,
    ModelLoadError,
    SourceMetadata,
    validate_confidence,
    validate_source_metadata,
)


class ObjectDetector(DetectorProtocol):
    """Object detector backed by Ultralytics YOLO (foundation placeholder).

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
        self.model_path: Path = Path(model_path)
        self.device: str | None = device
        self.conf_threshold: float = validate_confidence(conf_threshold, name="conf_threshold")
        self.iou_threshold: float = validate_confidence(iou_threshold, name="iou_threshold")
        self._model: Any = None
        self._class_names: dict[int, str] = {}

    @property
    def is_loaded(self) -> bool:
        """Return True when the underlying YOLO model has been loaded."""
        return self._model is not None

    def load_model(self) -> None:
        """Load the YOLO model from ``self.model_path``.

        Raises:
            ModelLoadError: If the model path does not exist or fails to initialize.
            NotImplementedError: Placeholder until Developer A integrates Ultralytics YOLO.
        """
        if not self.model_path.exists():
            raise ModelLoadError(
                f"Model weights file not found at '{self.model_path}'. "
                "Place a local weight file in models/ before loading."
            )
        raise NotImplementedError(
            "ObjectDetector.load_model() is a foundation placeholder. "
            "Developer A will integrate Ultralytics YOLO loading here."
        )

    def detect(
        self,
        frame: Any,
        *,
        conf_threshold: float | None = None,
        source: SourceMetadata | None = None,
    ) -> DetectionResult:
        """Run object detection on a single **BGR** ``uint8`` frame.

        Args:
            frame: Input BGR ``uint8`` image/frame array of shape ``(height, width, 3)``.
            conf_threshold: Optional per-call confidence threshold override in ``[0.0, 1.0]``.
            source: Optional source metadata attached to the returned result.

        Raises:
            InvalidInputError: If ``frame`` is None, ``conf_threshold`` is out of range,
                or ``source`` metadata is invalid.
            ModelLoadError: If called before :meth:`load_model` succeeds.
        """
        if frame is None:
            raise InvalidInputError("Input frame cannot be None.")
        if conf_threshold is not None:
            validate_confidence(conf_threshold, name="conf_threshold")
        if source is not None:
            validate_source_metadata(source)
        if not self.is_loaded:
            raise ModelLoadError("Detector model is not loaded. Call load_model() before detect().")

        raise NotImplementedError(
            "ObjectDetector.detect() is a foundation placeholder. "
            "Developer A will convert YOLO predictions into DetectionResult here."
        )

    def get_class_names(self) -> dict[int, str]:
        """Return the loaded model's class ID to label mapping."""
        if not self.is_loaded:
            raise ModelLoadError("Detector model is not loaded. Call load_model() first.")
        return dict(self._class_names)
