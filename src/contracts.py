"""Shared detection contracts, data structures, and interfaces for VisionX AI.

This module is deliberately independent of Ultralytics/YOLO and Streamlit so that
Developer A (Computer Vision) and Developer B (Application & Analytics) can build
and test their modules against a single, stable contract.

Color-Space Convention:
    - ``ObjectDetector.detect(frame)`` (and OpenCV video/webcam captures) use
      **BGR** ``uint8`` NumPy arrays of shape ``(height, width, 3)``.
    - ``ImageProcessor.process_image(image, input_color_space=...)`` defaults to
      **RGB** (matching Streamlit uploads / PIL) and converts RGB -> BGR once at
      the CV boundary when needed.
    - ``ProcessedFrame.annotated_frame`` is always **RGB** ``uint8``
      ``(height, width, 3)`` so Streamlit ``st.image()`` renders it directly with
      no conversion in the dashboard layer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, NotRequired, Protocol, TypedDict, runtime_checkable

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


SourceType = Literal["image", "video", "webcam"]
ColorSpace = Literal["RGB", "BGR"]

SUPPORTED_SOURCE_TYPES: tuple[SourceType, ...] = ("image", "video", "webcam")
SUPPORTED_COLOR_SPACES: tuple[ColorSpace, ...] = ("RGB", "BGR")
ALLOWED_SOURCE_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "source_type",
        "source_name",
        "frame_index",
        "frame_width",
        "frame_height",
        "fps",
    }
)


class VisionXError(Exception):
    """Base exception for all VisionX AI domain errors."""


class ModelLoadError(VisionXError):
    """Raised when a detection model fails to load or is not yet loaded."""


class InvalidInputError(VisionXError):
    """Raised when input frames, paths, thresholds, or payloads are invalid."""


class InferenceError(VisionXError):
    """Raised when model inference fails unexpectedly."""


class StreamError(VisionXError):
    """Raised when reading from a video file or webcam stream fails."""


class DetectionItem(TypedDict):
    """Single object detection entry within a frame.

    Attributes:
        class_id: Non-negative integer class index from the model label map.
        class_name: Human-readable class label (e.g., ``"person"``).
        confidence: Confidence score normalized in ``[0.0, 1.0]``.
        bbox: Bounding box coordinates ``[x1, y1, x2, y2]`` in pixel units,
            with ``0 <= x1 <= x2`` and ``0 <= y1 <= y2``.
        track_id: Optional positive ID, scoped to one tracked stream.
    """

    class_id: int
    class_name: str
    confidence: float
    bbox: list[int]
    track_id: NotRequired[int]


class SourceMetadata(TypedDict, total=False):
    """Optional metadata describing the origin of an analyzed frame.

    Attributes:
        source_type: Input modality (``"image"``, ``"video"``, or ``"webcam"``).
        source_name: File name, stream identifier, or camera index string.
        frame_index: Zero-based frame index for video/webcam streams, or ``None``.
        frame_width: Frame width in pixels (positive integer ``> 0``).
        frame_height: Frame height in pixels (positive integer ``> 0``).
        fps: Source stream FPS when available (positive float ``> 0.0``), or ``None``.
    """

    source_type: SourceType
    source_name: str
    frame_index: int | None
    frame_width: int
    frame_height: int
    fps: float | None


class DetectionResult(TypedDict):
    """JSON-serializable detection contract shared across CV and dashboard layers.

    Attributes:
        detections: Ordered list of individual object detections.
        total_objects: Total count of detections (must equal ``len(detections)``).
        inference_time: Model inference duration in seconds (``>= 0.0``).
        timestamp: ISO-8601 UTC timestamp string when the result was produced.
        source: Source metadata dictionary describing the processed frame.
    """

    detections: list[DetectionItem]
    total_objects: int
    inference_time: float
    timestamp: str
    source: SourceMetadata


@dataclass(slots=True)
class ProcessedFrame:
    """Container pairing structured detections with an optional annotated RGB frame.

    Notes:
        Annotated images/frames are kept outside :class:`DetectionResult` so the
        detection payload remains lightweight and JSON-serializable. When present,
        ``annotated_frame`` MUST be an **RGB** ``uint8`` NumPy array of shape
        ``(height, width, 3)`` ready for Streamlit ``st.image()`` display.
    """

    result: DetectionResult
    annotated_frame: NDArray[np.uint8] | None = None


@runtime_checkable
class DetectorProtocol(Protocol):
    """Abstract interface that any object detector backend must satisfy."""

    @property
    def is_loaded(self) -> bool:
        """Return whether model weights are loaded and ready for inference."""

    def load_model(self) -> None:
        """Load model weights into memory."""

    def detect(
        self,
        frame: Any,
        *,
        conf_threshold: float | None = None,
        source: SourceMetadata | None = None,
    ) -> DetectionResult:
        """Run object detection on a single **BGR** ``uint8`` frame."""

    def get_class_names(self) -> dict[int, str]:
        """Return mapping of class_id to human-readable class_name."""


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def validate_confidence(value: float, name: str = "confidence") -> float:
    """Validate that a confidence/threshold value is a float within [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidInputError(f"{name} must be a numeric value between 0.0 and 1.0.")
    score = float(value)
    if not 0.0 <= score <= 1.0:
        raise InvalidInputError(f"{name} must be between 0.0 and 1.0, got {value}.")
    return score


def validate_source_metadata(source: Mapping[str, Any]) -> SourceMetadata:
    """Validate and normalize a :class:`SourceMetadata` mapping.

    Raises:
        InvalidInputError: If ``source`` is not a mapping, contains unsupported
            keys, or has invalid field types/ranges.
    """
    if not isinstance(source, Mapping):
        raise InvalidInputError("source metadata must be a mapping when provided.")

    unknown_keys = set(source.keys()) - ALLOWED_SOURCE_METADATA_KEYS
    if unknown_keys:
        raise InvalidInputError(
            f"source metadata contains unsupported keys: {sorted(unknown_keys)}. "
            f"Allowed keys: {sorted(ALLOWED_SOURCE_METADATA_KEYS)}."
        )

    validated: SourceMetadata = {}

    if "source_type" in source:
        source_type = source["source_type"]
        if source_type not in SUPPORTED_SOURCE_TYPES:
            raise InvalidInputError(
                f"source_type must be one of {SUPPORTED_SOURCE_TYPES}, got {source_type!r}."
            )
        validated["source_type"] = source_type

    if "source_name" in source:
        source_name = source["source_name"]
        if not isinstance(source_name, str) or not source_name.strip():
            raise InvalidInputError(
                f"source_name must be a non-empty string, got {source_name!r}."
            )
        validated["source_name"] = source_name.strip()

    if "frame_index" in source:
        frame_index = source["frame_index"]
        if frame_index is not None:
            if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
                raise InvalidInputError(
                    f"frame_index must be None or a non-negative integer, got {frame_index!r}."
                )
        validated["frame_index"] = frame_index

    for dim_key in ("frame_width", "frame_height"):
        if dim_key in source:
            dim_val = source[dim_key]
            if isinstance(dim_val, bool) or not isinstance(dim_val, int) or dim_val <= 0:
                raise InvalidInputError(
                    f"{dim_key} must be a positive integer (> 0), got {dim_val!r}."
                )
            validated[dim_key] = dim_val  # type: ignore[literal-required]

    if "fps" in source:
        fps = source["fps"]
        if fps is not None:
            if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
                raise InvalidInputError(
                    f"fps must be None or a positive number (> 0.0), got {fps!r}."
                )
            validated["fps"] = float(fps)
        else:
            validated["fps"] = None

    return validated


def validate_detection_item(item: Mapping[str, Any]) -> DetectionItem:
    """Validate and normalize a single detection item against the shared contract."""
    if not isinstance(item, Mapping):
        raise InvalidInputError("Each detection item must be a mapping.")

    required_keys = {"class_id", "class_name", "confidence", "bbox"}
    missing = required_keys - set(item.keys())
    if missing:
        raise InvalidInputError(f"Detection item missing required keys: {sorted(missing)}.")

    class_id = item["class_id"]
    if isinstance(class_id, bool) or not isinstance(class_id, int) or class_id < 0:
        raise InvalidInputError(f"class_id must be a non-negative integer, got {class_id!r}.")

    class_name = item["class_name"]
    if not isinstance(class_name, str) or not class_name.strip():
        raise InvalidInputError(f"class_name must be a non-empty string, got {class_name!r}.")

    confidence = validate_confidence(item["confidence"], name="confidence")

    bbox_raw = item["bbox"]
    if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
        raise InvalidInputError(f"bbox must be a 4-element sequence [x1, y1, x2, y2], got {bbox_raw!r}.")

    bbox: list[int] = []
    for coord in bbox_raw:
        if isinstance(coord, bool) or not isinstance(coord, (int, float)):
            raise InvalidInputError(f"bbox coordinates must be numeric, got {bbox_raw!r}.")
        bbox.append(int(round(coord)))

    x1, y1, x2, y2 = bbox
    if x1 < 0 or y1 < 0 or x2 < x1 or y2 < y1:
        raise InvalidInputError(
            f"bbox coordinates must satisfy 0 <= x1 <= x2 and 0 <= y1 <= y2, got {bbox!r}."
        )

    validated: DetectionItem = {
        "class_id": class_id,
        "class_name": class_name.strip(),
        "confidence": confidence,
        "bbox": bbox,
    }
    if "track_id" in item:
        track_id = item["track_id"]
        if isinstance(track_id, bool) or not isinstance(track_id, int) or track_id < 1:
            raise InvalidInputError("track_id must be a positive integer.")
        validated["track_id"] = track_id
    return validated


def validate_detection_result(payload: Mapping[str, Any]) -> DetectionResult:
    """Validate a DetectionResult payload and return a normalized copy."""
    if not isinstance(payload, Mapping):
        raise InvalidInputError("DetectionResult payload must be a mapping.")

    required_keys = {"detections", "total_objects", "inference_time"}
    missing = required_keys - set(payload.keys())
    if missing:
        raise InvalidInputError(f"DetectionResult missing required keys: {sorted(missing)}.")

    raw_detections = payload["detections"]
    if not isinstance(raw_detections, Sequence) or isinstance(raw_detections, (str, bytes)):
        raise InvalidInputError("detections must be a sequence of DetectionItem mappings.")

    detections = [validate_detection_item(item) for item in raw_detections]

    total_objects = payload["total_objects"]
    if isinstance(total_objects, bool) or not isinstance(total_objects, int) or total_objects < 0:
        raise InvalidInputError(f"total_objects must be a non-negative integer, got {total_objects!r}.")
    if total_objects != len(detections):
        raise InvalidInputError(
            f"total_objects ({total_objects}) does not match len(detections) ({len(detections)})."
        )

    inference_time = payload["inference_time"]
    if isinstance(inference_time, bool) or not isinstance(inference_time, (int, float)) or inference_time < 0:
        raise InvalidInputError(f"inference_time must be a non-negative number, got {inference_time!r}.")

    timestamp = payload.get("timestamp")
    if timestamp is None:
        timestamp = utc_now_iso()
    elif not isinstance(timestamp, str) or not timestamp.strip():
        raise InvalidInputError(f"timestamp must be a non-empty ISO-8601 string, got {timestamp!r}.")

    source_raw = payload.get("source")
    if source_raw is None:
        source: SourceMetadata = {}
    else:
        source = validate_source_metadata(source_raw)

    return {
        "detections": detections,
        "total_objects": total_objects,
        "inference_time": float(inference_time),
        "timestamp": timestamp,
        "source": source,
    }


def build_detection_result(
    detections: Sequence[Mapping[str, Any]],
    inference_time: float,
    *,
    source: SourceMetadata | None = None,
    timestamp: str | None = None,
) -> DetectionResult:
    """Build and validate a contract-compliant :class:`DetectionResult`."""
    payload: dict[str, Any] = {
        "detections": list(detections),
        "total_objects": len(detections),
        "inference_time": inference_time,
        "timestamp": timestamp if timestamp is not None else utc_now_iso(),
        "source": dict(source) if source is not None else {},
    }
    return validate_detection_result(payload)
