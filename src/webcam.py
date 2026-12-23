"""Live webcam stream processing pipeline for VisionX AI.

Ownership: Developer A (Computer Vision).

Color-Space Convention:
    OpenCV ``VideoCapture.read()`` yields **BGR** ``uint8`` frames natively.
    Frames are passed directly to ``detector.detect(frame_bgr)`` with no
    conversion before inference; when ``annotate=True``, annotation draws on a
    BGR copy via :meth:`ImageProcessor.annotate_frame` and converts once to
    **RGB** ``uint8`` for ``ProcessedFrame.annotated_frame``.
"""

from __future__ import annotations

from collections.abc import Iterator
import math
from types import TracebackType
from typing import Any

import cv2

from src.contracts import (
    DetectorProtocol,
    InvalidInputError,
    ProcessedFrame,
    SourceMetadata,
    StreamError,
    VisionXError,
    validate_confidence,
)
from src.image_processor import ImageProcessor, validate_image_array


def _parse_camera_fps(capture: Any) -> float | None:
    """Extract a valid positive FPS from an OpenCV camera handle, or ``None``."""
    try:
        raw_fps = capture.get(cv2.CAP_PROP_FPS)
    except Exception:
        return None
    if isinstance(raw_fps, bool) or not isinstance(raw_fps, (int, float)):
        return None
    fps = float(raw_fps)
    if math.isnan(fps) or math.isinf(fps) or fps <= 0.0:
        return None
    return fps


class WebcamStreamProcessor:
    """Real-time webcam capture and detection processor.

    Supports both single-step reading inside a context manager
    (``with WebcamStreamProcessor(...) as cam: cam.read_and_detect()``) and
    lazy generator streaming via :meth:`stream_frames`.

    Args:
        detector: Object detector instance conforming to :class:`DetectorProtocol`.
        camera_index: Non-negative OS camera device index (default ``0``).
        source_name: Optional descriptive camera identifier stored in ``SourceMetadata``.
    """

    def __init__(
        self,
        detector: DetectorProtocol,
        *,
        camera_index: int = 0,
        source_name: str | None = None,
    ) -> None:
        if not isinstance(detector, DetectorProtocol):
            raise InvalidInputError("detector must implement DetectorProtocol.")
        if isinstance(camera_index, bool) or not isinstance(camera_index, int) or camera_index < 0:
            raise InvalidInputError(
                f"camera_index must be a non-negative integer, got {camera_index!r}."
            )
        if source_name is not None and (not isinstance(source_name, str) or not source_name.strip()):
            raise InvalidInputError(
                f"source_name must be None or a non-empty string, got {source_name!r}."
            )

        self.detector: DetectorProtocol = detector
        self.camera_index: int = camera_index
        self.source_name: str = (
            source_name.strip() if source_name is not None else f"webcam_{camera_index}"
        )
        self._capture: Any = None
        self._frame_index: int = 0
        self._fps: float | None = None

    @property
    def is_open(self) -> bool:
        """Return True when the webcam capture handle is active."""
        return self._capture is not None

    def open(self) -> None:
        """Open the webcam capture stream via ``cv2.VideoCapture``.

        Idempotent when the stream is already open.

        Raises:
            StreamError: If ``cv2.VideoCapture`` fails to initialize or open.
        """
        if self.is_open:
            return

        capture: Any = None
        try:
            capture = cv2.VideoCapture(self.camera_index)
        except Exception as exc:
            raise StreamError(
                f"Failed to initialize webcam at camera_index={self.camera_index}: {exc}"
            ) from exc

        if capture is None or not capture.isOpened():
            if capture is not None:
                release = getattr(capture, "release", None)
                if callable(release):
                    release()
            raise StreamError(
                f"Unable to open webcam at camera_index={self.camera_index}."
            )

        self._capture = capture
        self._frame_index = 0
        self._fps = _parse_camera_fps(capture)

    def close(self) -> None:
        """Release any active webcam capture resources and reset stream state."""
        capture = self._capture
        self._capture = None
        self._frame_index = 0
        self._fps = None
        if capture is not None:
            release = getattr(capture, "release", None)
            if callable(release):
                release()

    def read_and_detect(
        self,
        *,
        conf_threshold: float | None = None,
        annotate: bool = True,
    ) -> ProcessedFrame:
        """Capture the next BGR webcam frame, run detection, and return RGB output.

        Args:
            conf_threshold: Optional confidence threshold override in ``[0.0, 1.0]``.
            annotate: Whether to include an **RGB** ``uint8`` annotated frame.

        Raises:
            InvalidInputError: If ``conf_threshold`` or captured frame array is invalid.
            StreamError: If the stream is not open or frame capture fails.
        """
        if conf_threshold is not None:
            validate_confidence(conf_threshold, name="conf_threshold")
        if not self.is_open:
            raise StreamError("Webcam stream is not open. Call open() before reading frames.")

        try:
            ok, frame_bgr = self._capture.read()
        except VisionXError:
            raise
        except Exception as exc:
            raise StreamError(
                f"Failed reading frame {self._frame_index} from webcam "
                f"(camera_index={self.camera_index}): {exc}"
            ) from exc

        if not ok or frame_bgr is None:
            raise StreamError(
                f"Webcam failed to return frame {self._frame_index} "
                f"(camera_index={self.camera_index})."
            )

        validated_bgr = validate_image_array(frame_bgr)
        height, width = int(validated_bgr.shape[0]), int(validated_bgr.shape[1])

        source: SourceMetadata = {
            "source_type": "webcam",
            "source_name": self.source_name,
            "frame_index": self._frame_index,
            "frame_width": width,
            "frame_height": height,
            "fps": self._fps,
        }
        result = self.detector.detect(
            validated_bgr,
            conf_threshold=conf_threshold,
            source=source,
        )
        self._frame_index += 1

        annotated = (
            ImageProcessor.annotate_frame(validated_bgr, result) if annotate else None
        )
        return ProcessedFrame(result=result, annotated_frame=annotated)

    def stream_frames(
        self,
        *,
        conf_threshold: float | None = None,
        max_frames: int | None = None,
        annotate: bool = True,
    ) -> Iterator[ProcessedFrame]:
        """Yield :class:`ProcessedFrame` items sequentially from the webcam stream.

        Validates arguments eagerly and guarantees ``VideoCapture`` release when
        streaming finishes, ``max_frames`` is reached, the generator is closed
        early, or an exception occurs.

        Args:
            conf_threshold: Optional confidence threshold override in ``[0.0, 1.0]``.
            max_frames: Optional cap on captured frames (must be an int ``>= 1``).
            annotate: Whether to include **RGB** ``uint8`` annotated frames.
        """
        if conf_threshold is not None:
            validate_confidence(conf_threshold, name="conf_threshold")
        if max_frames is not None:
            if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
                raise InvalidInputError(
                    f"max_frames must be an integer >= 1 when set, got {max_frames!r}."
                )

        return self._iter_stream_frames(
            conf_threshold=conf_threshold,
            max_frames=max_frames,
            annotate=annotate,
        )

    def _iter_stream_frames(
        self,
        *,
        conf_threshold: float | None,
        max_frames: int | None,
        annotate: bool,
    ) -> Iterator[ProcessedFrame]:
        """Stream frames lazily from the camera with guaranteed resource release."""
        try:
            self.open()
            yielded = 0
            while max_frames is None or yielded < max_frames:
                yield self.read_and_detect(
                    conf_threshold=conf_threshold,
                    annotate=annotate,
                )
                yielded += 1
        finally:
            self.close()

    def __enter__(self) -> WebcamStreamProcessor:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
