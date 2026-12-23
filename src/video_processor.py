"""Video file processing pipeline for VisionX AI.

Ownership: Developer A (Computer Vision).

Color-Space Convention:
    OpenCV ``VideoCapture.read()`` yields **BGR** ``uint8`` frames natively.
    Each sampled frame is passed directly to ``detector.detect(frame_bgr)`` with
    no color conversion before inference; if ``annotate=True``, annotation draws
    on a BGR copy via :meth:`ImageProcessor.annotate_frame` and converts once to
    **RGB** ``uint8`` for ``ProcessedFrame.annotated_frame``.
"""

from __future__ import annotations

from collections.abc import Iterator
import math
from pathlib import Path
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


def _parse_video_fps(capture: Any) -> float | None:
    """Extract a valid positive FPS from an OpenCV VideoCapture, or ``None``."""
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


class VideoProcessor:
    """Processor for frame-by-frame object detection over video files.

    Args:
        detector: Object detector instance conforming to :class:`DetectorProtocol`.
    """

    def __init__(self, detector: DetectorProtocol) -> None:
        if not isinstance(detector, DetectorProtocol):
            raise InvalidInputError("detector must implement DetectorProtocol.")
        self.detector: DetectorProtocol = detector

    def process_video(
        self,
        video_path: str | Path,
        *,
        conf_threshold: float | None = None,
        frame_stride: int = 1,
        max_frames: int | None = None,
        annotate: bool = True,
    ) -> Iterator[ProcessedFrame]:
        """Yield :class:`ProcessedFrame` items sequentially for ``video_path``.

        Validates arguments eagerly and returns a lazy generator that streams
        one frame at a time without loading the entire video into memory.

        Args:
            video_path: Path to an input video file.
            conf_threshold: Optional confidence threshold override in ``[0.0, 1.0]``.
            frame_stride: Process every ``N``-th frame (must be an int ``>= 1``).
            max_frames: Optional cap on the number of processed frames (``>= 1``).
            annotate: Whether to include **RGB** ``uint8`` annotated frames in yielded items.

        Raises:
            InvalidInputError: If ``video_path``, ``frame_stride``, ``max_frames``,
                or ``conf_threshold`` is invalid.
            StreamError: If the video cannot be opened or produces no readable frames.
        """
        if not str(video_path).strip():
            raise InvalidInputError("video_path must be a non-empty path.")
        path = Path(video_path)
        if not path.is_file():
            raise InvalidInputError(f"Video file does not exist: '{path}'.")
        if isinstance(frame_stride, bool) or not isinstance(frame_stride, int) or frame_stride < 1:
            raise InvalidInputError(
                f"frame_stride must be an integer >= 1, got {frame_stride!r}."
            )
        if max_frames is not None:
            if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
                raise InvalidInputError(
                    f"max_frames must be an integer >= 1 when set, got {max_frames!r}."
                )
        if conf_threshold is not None:
            validate_confidence(conf_threshold, name="conf_threshold")

        return self._iter_video_frames(
            path,
            conf_threshold=conf_threshold,
            frame_stride=frame_stride,
            max_frames=max_frames,
            annotate=annotate,
        )

    def _iter_video_frames(
        self,
        path: Path,
        *,
        conf_threshold: float | None,
        frame_stride: int,
        max_frames: int | None,
        annotate: bool,
    ) -> Iterator[ProcessedFrame]:
        """Stream frames from ``path`` via ``cv2.VideoCapture`` with guaranteed cleanup."""
        capture: Any = None
        try:
            capture = cv2.VideoCapture(str(path))
            if capture is None or not capture.isOpened():
                raise StreamError(
                    f"Unable to open video file (unsupported or corrupt format): '{path}'."
                )

            fps = _parse_video_fps(capture)
            raw_frame_index = 0
            processed_count = 0

            while True:
                try:
                    ok, frame_bgr = capture.read()
                except VisionXError:
                    raise
                except Exception as exc:
                    raise StreamError(
                        f"Failed reading frame {raw_frame_index} from '{path}': {exc}"
                    ) from exc

                if not ok or frame_bgr is None:
                    if raw_frame_index == 0:
                        raise StreamError(
                            f"Video stream yielded no readable frames: '{path}'."
                        )
                    break

                if raw_frame_index % frame_stride == 0:
                    validated_bgr = validate_image_array(frame_bgr)
                    height, width = int(validated_bgr.shape[0]), int(validated_bgr.shape[1])

                    source: SourceMetadata = {
                        "source_type": "video",
                        "source_name": path.name,
                        "frame_index": raw_frame_index,
                        "frame_width": width,
                        "frame_height": height,
                        "fps": fps,
                    }
                    result = self.detector.detect(
                        validated_bgr,
                        conf_threshold=conf_threshold,
                        source=source,
                    )
                    annotated = (
                        ImageProcessor.annotate_frame(validated_bgr, result)
                        if annotate
                        else None
                    )
                    yield ProcessedFrame(result=result, annotated_frame=annotated)

                    processed_count += 1
                    if max_frames is not None and processed_count >= max_frames:
                        break

                raw_frame_index += 1
        finally:
            if capture is not None:
                capture.release()
