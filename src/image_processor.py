"""Single-image processing interface and color-space boundary for VisionX AI.

Ownership: Developer A (Computer Vision).

Color-Space Convention:
    - ``ImageProcessor.process_image()`` accepts **RGB** ``uint8`` arrays by
      default (matching Streamlit / PIL uploads) or **BGR** when
      ``input_color_space="BGR"`` is specified.
    - Conversion from RGB -> BGR happens **once** at this boundary before
      calling ``detector.detect(frame_bgr)``, which expects **BGR** ``uint8``.
    - ``annotate_frame(frame_bgr, result)`` accepts **BGR** ``uint8`` (for
      zero-copy OpenCV drawing) and returns **RGB** ``uint8`` for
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
    DetectionResult,
    DetectorProtocol,
    InvalidInputError,
    ProcessedFrame,
    SourceMetadata,
    validate_confidence,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


def validate_image_array(image: Any) -> NDArray[np.uint8]:
    """Validate that ``image`` is a non-empty 3-channel (H, W, 3) uint8 ndarray."""
    if image is None:
        raise InvalidInputError("Input image cannot be None.")
    if not isinstance(image, np.ndarray):
        raise InvalidInputError(f"Input image must be a numpy.ndarray, got {type(image).__name__}.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise InvalidInputError(
            f"Input image must have shape (height, width, 3), got {image.shape!r}."
        )
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise InvalidInputError(f"Input image dimensions must be positive, got {image.shape!r}.")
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
            input_color_space: Color channel order of ``image`` (``"RGB"`` default
                for Streamlit/PIL uploads, or ``"BGR"`` for OpenCV frames).
            conf_threshold: Optional confidence threshold override in ``[0.0, 1.0]``.
            source_name: Descriptive image name for result metadata.
            annotate: Whether to draw bounding boxes onto an RGB output frame.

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

        frame_bgr = validated if input_color_space == "BGR" else rgb_to_bgr(validated)
        height, width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])

        source: SourceMetadata = {
            "source_type": "image",
            "source_name": source_name,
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
        """Load an image from disk (OpenCV BGR) and run object detection."""
        path = Path(image_path)
        if not path.is_file():
            raise InvalidInputError(f"Image file does not exist: '{path}'.")
        if conf_threshold is not None:
            validate_confidence(conf_threshold, name="conf_threshold")
        raise NotImplementedError(
            "ImageProcessor.process_file() is a foundation placeholder. "
            "Developer A will decode image files with cv2.imread() (BGR) and call "
            "process_image(..., input_color_space='BGR')."
        )

    @staticmethod
    def annotate_frame(
        frame_bgr: NDArray[np.uint8],
        result: DetectionResult,
    ) -> NDArray[np.uint8]:
        """Draw bounding boxes from ``result`` on a **BGR** frame and return **RGB**."""
        raise NotImplementedError(
            "ImageProcessor.annotate_frame() is a foundation placeholder. "
            "Developer A will draw on BGR with OpenCV and convert once via bgr_to_rgb()."
        )
