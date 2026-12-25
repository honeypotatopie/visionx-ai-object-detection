"""Single-image processing pipeline and color-space boundary for VisionX AI.

Ownership: Developer A (Computer Vision).

Color-Space Convention:
    - ``ImageProcessor.process_image()`` accepts **RGB** ``uint8`` arrays by
      default (matching Streamlit / PIL uploads) or **BGR** when
      ``input_color_space="BGR"`` is specified.
    - Conversion from RGB -> BGR happens **once** at this boundary before
      calling ``detector.detect(frame_bgr)``, which expects **BGR** ``uint8``.
    - ``ImageProcessor.process_file()`` decodes disk images via OpenCV in
      **BGR** ``uint8`` and passes them directly without extra conversion.
    - ``annotate_frame(frame_bgr, result)`` draws onto a copy of the **BGR**
      ``uint8`` frame and converts **once** to **RGB** ``uint8`` for
      ``ProcessedFrame.annotated_frame`` and Streamlit ``st.image()``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from src.contracts import (
    SUPPORTED_COLOR_SPACES,
    ColorSpace,
    DetectionItem,
    DetectionResult,
    DetectorProtocol,
    InvalidInputError,
    ProcessedFrame,
    SourceMetadata,
    validate_confidence,
    validate_detection_result,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


# High-contrast BGR palette for deterministic per-class bounding boxes.
_CLASS_BGR_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 194, 0),    # Cyan-blue
    (80, 205, 50),    # Green
    (50, 120, 255),   # Orange
    (220, 90, 255),   # Magenta
    (0, 215, 255),    # Yellow
    (255, 100, 140),  # Indigo-pink
    (180, 220, 0),    # Teal
    (90, 90, 255),    # Coral red
)


def validate_image_array(image: Any) -> NDArray[np.uint8]:
    """Validate that ``image`` is a non-empty 3-channel (H, W, 3) ``uint8`` ndarray."""
    if image is None:
        raise InvalidInputError("Input image cannot be None.")
    if not isinstance(image, np.ndarray):
        raise InvalidInputError(
            f"Input image must be a numpy.ndarray, got {type(image).__name__}."
        )
    if image.ndim != 3 or image.shape[2] != 3:
        raise InvalidInputError(
            f"Input image must have shape (height, width, 3), got {image.shape!r}."
        )
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise InvalidInputError(
            f"Input image dimensions must be positive, got {image.shape!r}."
        )
    if image.dtype != np.uint8:
        raise InvalidInputError(f"Input image dtype must be uint8, got {image.dtype}.")
    return image


def rgb_to_bgr(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Convert an RGB ``uint8`` image array to BGR ``uint8`` using OpenCV."""
    validated = validate_image_array(image)
    return cv2.cvtColor(validated, cv2.COLOR_RGB2BGR)  # type: ignore[return-value]


def bgr_to_rgb(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Convert a BGR ``uint8`` image array to RGB ``uint8`` using OpenCV."""
    validated = validate_image_array(image)
    return cv2.cvtColor(validated, cv2.COLOR_BGR2RGB)  # type: ignore[return-value]


def _color_for_class(class_id: int) -> tuple[int, int, int]:
    """Return a deterministic BGR color tuple for ``class_id``."""
    return _CLASS_BGR_PALETTE[class_id % len(_CLASS_BGR_PALETTE)]


def place_label(
    x1: int, y1: int, y2: int, box_w: int, box_h: int, width: int, height: int,
    labels: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Reserve a label rectangle, trying nearby free rows before allowing overlap."""
    left = max(0, min(x1, width - box_w - 1))
    right = min(width - 1, left + box_w)
    top = max(0, y1 - box_h)
    for row in (y1 - box_h, y1, y1 - 2 * box_h, y2 - box_h, y2):
        if 0 <= row < height - box_h and not any(
            left < end and right > start and row < bottom and row + box_h > upper
            for start, upper, end, bottom in labels
        ):
            top = row
            break
    rect = (left, top, right, min(height - 1, top + box_h))
    labels.append(rect)
    return rect


def _draw_detection_box(
    canvas_bgr: NDArray[np.uint8],
    detection: DetectionItem,
    labels: list[tuple[int, int, int, int]],
) -> None:
    """Draw a single bounding box and label onto ``canvas_bgr`` in-place."""
    height, width = int(canvas_bgr.shape[0]), int(canvas_bgr.shape[1])
    raw_x1, raw_y1, raw_x2, raw_y2 = detection["bbox"]

    x1 = max(0, min(raw_x1, width - 1))
    y1 = max(0, min(raw_y1, height - 1))
    x2 = max(x1, min(raw_x2, width - 1))
    y2 = max(y1, min(raw_y2, height - 1))

    color = _color_for_class(detection["class_id"])
    thickness = max(1, min(3, round(min(height, width) / 250)))
    cv2.rectangle(canvas_bgr, (x1, y1), (x2, y2), color, thickness)

    label = f"{detection['class_name']} {detection['confidence']:.2f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.4, min(0.75, min(height, width) / 600.0))
    text_thickness = max(1, thickness - 1)
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)

    pad = 3
    box_h = text_h + baseline + (2 * pad)
    box_w = text_w + 2 * pad
    bg_x1, bg_y1, bg_x2, bg_y2 = place_label(x1, y1, y2, box_w, box_h, width, height, labels)
    cv2.rectangle(canvas_bgr, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)

    text_org_x = min(width - 1, bg_x1 + pad)
    text_org_y = max(text_h + pad, bg_y2 - baseline - pad)
    luminance = (0.114 * color[0]) + (0.587 * color[1]) + (0.299 * color[2])
    text_color = (15, 15, 15) if luminance > 150 else (255, 255, 255)
    cv2.putText(
        canvas_bgr,
        label,
        (text_org_x, text_org_y),
        font,
        font_scale,
        text_color,
        text_thickness,
        cv2.LINE_AA,
    )


class ImageProcessor:
    """Processor for single-image object detection and frame annotation.

    Args:
        detector: Object detector instance conforming to :class:`DetectorProtocol`.
    """

    def __init__(self, detector: DetectorProtocol) -> None:
        if not isinstance(detector, DetectorProtocol):
            raise InvalidInputError("detector must implement DetectorProtocol.")
        self.detector: DetectorProtocol = detector

    def process_image(
        self,
        image: NDArray[np.uint8],
        *,
        input_color_space: ColorSpace = "RGB",
        conf_threshold: float | None = None,
        source_name: str = "uploaded_image",
        annotate: bool = True,
    ) -> ProcessedFrame:
        """Run object detection on an in-memory image array.

        Args:
            image: Image array of shape ``(height, width, 3)`` and dtype ``uint8``.
                The caller's array is never mutated.
            input_color_space: Color channel order of ``image`` (``"RGB"`` default
                for Streamlit/PIL uploads, or ``"BGR"`` for OpenCV frames).
            conf_threshold: Optional confidence threshold override in ``[0.0, 1.0]``.
            source_name: Descriptive image name for result metadata.
            annotate: Whether to draw bounding boxes onto an **RGB** output frame.

        Returns:
            :class:`ProcessedFrame` pairing :class:`DetectionResult` and an optional
            **RGB** ``uint8`` annotated image.
        """
        validated = validate_image_array(image)
        if input_color_space not in SUPPORTED_COLOR_SPACES:
            raise InvalidInputError(
                f"input_color_space must be one of {SUPPORTED_COLOR_SPACES}, got {input_color_space!r}."
            )
        if conf_threshold is not None:
            validate_confidence(conf_threshold, name="conf_threshold")
        if not isinstance(source_name, str) or not source_name.strip():
            raise InvalidInputError(
                f"source_name must be a non-empty string, got {source_name!r}."
            )

        frame_bgr = validated if input_color_space == "BGR" else rgb_to_bgr(validated)
        height, width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])

        source: SourceMetadata = {
            "source_type": "image",
            "source_name": source_name.strip(),
            "frame_index": None,
            "frame_width": width,
            "frame_height": height,
        }
        result = self.detector.detect(frame_bgr, conf_threshold=conf_threshold, source=source)
        annotated = self.annotate_frame(frame_bgr, result) if annotate else None
        return ProcessedFrame(result=result, annotated_frame=annotated)

    def process_file(
        self,
        image_path: str | Path,
        *,
        conf_threshold: float | None = None,
        annotate: bool = True,
    ) -> ProcessedFrame:
        """Load an image from disk in **BGR** via OpenCV and run object detection.

        Args:
            image_path: Path to an image file on disk.
            conf_threshold: Optional confidence threshold override in ``[0.0, 1.0]``.
            annotate: Whether to draw bounding boxes onto an **RGB** output frame.

        Raises:
            InvalidInputError: If ``image_path`` does not exist, is not a file,
                cannot be decoded by OpenCV (corrupt/unsupported format), or
                ``conf_threshold`` is invalid.
        """
        if not str(image_path).strip():
            raise InvalidInputError("image_path must be a non-empty path.")
        path = Path(image_path)
        if not path.is_file():
            raise InvalidInputError(f"Image file does not exist: '{path}'.")
        if conf_threshold is not None:
            validate_confidence(conf_threshold, name="conf_threshold")

        frame_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise InvalidInputError(
                f"Unable to decode image file (unsupported or corrupt format): '{path}'."
            )

        return self.process_image(
            frame_bgr,  # type: ignore[arg-type]
            input_color_space="BGR",
            conf_threshold=conf_threshold,
            source_name=path.name,
            annotate=annotate,
        )

    @staticmethod
    def annotate_frame(
        frame_bgr: NDArray[np.uint8],
        result: DetectionResult,
    ) -> NDArray[np.uint8]:
        """Draw bounding boxes and labels from ``result`` on a copy of ``frame_bgr``.

        Args:
            frame_bgr: Input **BGR** ``uint8`` array of shape ``(height, width, 3)``.
                This input array is not modified in-place.
            result: Contract-compliant :class:`DetectionResult` dictionary.

        Returns:
            Newly allocated **RGB** ``uint8`` array of shape ``(height, width, 3)``
            ready for Streamlit ``st.image()`` display.
        """
        validated_bgr = validate_image_array(frame_bgr)
        validated_result = validate_detection_result(result)

        canvas_bgr = validated_bgr.copy()
        labels: list[tuple[int, int, int, int]] = []
        for detection in validated_result["detections"]:
            _draw_detection_box(canvas_bgr, detection, labels)

        return bgr_to_rgb(canvas_bgr)
