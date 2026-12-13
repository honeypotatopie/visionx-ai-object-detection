"""Video file processing interface for VisionX AI.

Ownership: Developer A (Computer Vision).

Color-Space Convention:
    OpenCV ``VideoCapture.read()`` yields **BGR** ``uint8`` frames natively.
    Each sampled frame is passed directly to ``detector.detect(frame_bgr)`` with
    no color conversion before inference; if ``annotate=True``, annotation draws
    in BGR and converts once to **RGB** ``uint8`` for ``ProcessedFrame.annotated_frame``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from src.contracts import (
    DetectorProtocol,
    InvalidInputError,
    ProcessedFrame,
    validate_confidence,
)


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
        """Yield :class:`ProcessedFrame` items for frames sampled from ``video_path``.

        Args:
            video_path: Path to an input video file.
            conf_threshold: Optional confidence threshold override in ``[0.0, 1.0]``.
            frame_stride: Process every ``N``-th frame (must be ``>= 1``).
            max_frames: Optional cap on the number of processed frames (``>= 1``).
            annotate: Whether to include **RGB** ``uint8`` annotated frames in yielded items.
        """
        path = Path(video_path)
        if not path.is_file():
            raise InvalidInputError(f"Video file does not exist: '{path}'.")
        if isinstance(frame_stride, bool) or not isinstance(frame_stride, int) or frame_stride < 1:
            raise InvalidInputError(f"frame_stride must be an integer >= 1, got {frame_stride!r}.")
        if max_frames is not None:
            if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
                raise InvalidInputError(
                    f"max_frames must be an integer >= 1 when set, got {max_frames!r}."
                )
        if conf_threshold is not None:
            validate_confidence(conf_threshold, name="conf_threshold")

        raise NotImplementedError(
            "VideoProcessor.process_video() is a foundation placeholder. "
            "Developer A will implement OpenCV VideoCapture iteration (BGR -> detect -> RGB) here."
        )
