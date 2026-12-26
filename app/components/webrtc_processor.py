"""WebRTC video callbacks. No Streamlit calls or session state on worker threads."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading
import time
from time import perf_counter
from uuid import uuid4

import av
import cv2
import numpy as np
from streamlit_webrtc import VideoProcessorBase

from app.components.tracker import ObjectRegistry, TrackedObjectDetector, draw_tracked_annotations
from src.contracts import InvalidInputError, ModelLoadError, validate_confidence
from src.image_processor import validate_image_array

# A cold CPU load can exceed streamlit-webrtc's 10 s callback timeout.
_startup = ThreadPoolExecutor(max_workers=1, thread_name_prefix="visionx-model")
REQUESTED_CAMERA_FPS = 30


def _warm_up(tracker: TrackedObjectDetector, config: LiveConfig) -> None:
    detector = tracker.detector
    detector.load_model()
    model = detector.configured(iou_threshold=config.iou, image_size=config.image_size)
    # No camera data, registry updates or tracker IDs during warm-up.
    model.detect(np.zeros((480, 640, 3), dtype=np.uint8), conf_threshold=config.confidence)


def resize_preserving_aspect(frame_bgr: np.ndarray, max_dimension: int) -> np.ndarray:
    """Downscale ``frame_bgr`` preserving aspect ratio when its longest side exceeds ``max_dimension``."""
    if max_dimension <= 0:
        return frame_bgr
    height, width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    longest = max(height, width)
    if longest <= max_dimension:
        return frame_bgr
    scale = max_dimension / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


@dataclass(frozen=True, slots=True)
class LiveConfig:
    confidence: float = 0.25
    iou: float = 0.45
    image_size: int = 640
    skip: int = 0

    def __post_init__(self) -> None:
        validate_confidence(self.confidence)
        validate_confidence(self.iou, "iou")
        if not 0.10 <= self.confidence <= 0.95 or self.image_size not in (320, 480, 640, 960):
            raise InvalidInputError("Invalid confidence or image size.")
        if type(self.skip) is not int or not 0 <= self.skip <= 5:
            raise InvalidInputError("Frame skip must be an integer from 0 to 5.")


class LiveDetectionVideoProcessor(VideoProcessorBase):
    """Serialize one camera's tracking, discard queue backlog and bound video resolution."""

    def __init__(self, tracked_detector: TrackedObjectDetector, registry: ObjectRegistry,
                 config: LiveConfig = LiveConfig(), *, warm_up: bool = False) -> None:
        self._config_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._config = config
        self._detector: TrackedObjectDetector | None = tracked_detector
        self.registry = registry
        self._generation = registry.begin_stream()
        self._source = f"browser_webrtc_{uuid4().hex[:12]}"
        self._index = 0
        self._countdown = 0
        self._startup = _startup.submit(_warm_up, tracked_detector, config) if warm_up else None

    def update_config(self, config: LiveConfig) -> None:
        with self._config_lock:
            if self._config != config:
                self._config = config
                self._countdown = 0

    async def recv_queued(self, frames: list[av.VideoFrame]) -> list[av.VideoFrame]:
        # streamlit-webrtc normally sends only frames[-1] to recv(). Account for the rest.
        if not frames:
            return []
        return [self._process(frames[-1], len(frames))]

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        return self._process(frame, 1)

    def _process(self, frame: av.VideoFrame, batch_size: int) -> av.VideoFrame:
        started = perf_counter()
        with self._frame_lock:
            if self._detector is None:
                return frame
            timings: dict[str, float] = {}
            warming = self._startup is not None and not self._startup.done()
            with self._config_lock:
                cfg = self._config
                skipped = warming or self._countdown > 0
                if not warming:
                    self._countdown = self._countdown - 1 if skipped else cfg.skip
            self._index += batch_size
            dimensions = (frame.width, frame.height) if isinstance(frame, av.VideoFrame) else None
            self.registry.arrival(self._generation, batch_size, dimensions, received_at=time.monotonic())
            try:
                if not warming and self._startup is not None:
                    try:
                        self._startup.result()
                    except Exception as exc:
                        raise ModelLoadError("Model preparation failed") from exc
                    finally:
                        self._startup = None
                conversion = perf_counter()
                bgr = validate_image_array(frame.to_ndarray(format="bgr24"))
                resize_start = perf_counter()
                timings["input_bgr"] = (resize_start - conversion) * 1000
                # Keep tracker coordinates stable when changing YOLO imgsz.
                bgr = resize_preserving_aspect(bgr, 1280)
                timings["resize"] = (perf_counter() - resize_start) * 1000
                if skipped:
                    canvas = bgr.copy()
                    cv2.rectangle(canvas, (0, 0), (230, 29), (20, 25, 32), -1)
                    cv2.putText(canvas, "Loading model..." if warming else "Skipped - no inference", (8, 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.53, (50, 210, 255), 1, cv2.LINE_AA)
                else:
                    detections, result, _ = self._detector.process_frame(
                        bgr, conf_threshold=cfg.confidence, iou_threshold=cfg.iou,
                        image_size=cfg.image_size, source_name=self._source, frame_index=self._index - 1,
                        timings=timings,
                    )
                    drawing = perf_counter()
                    canvas = draw_tracked_annotations(bgr, detections) if detections else bgr
                    timings["draw"] = (perf_counter() - drawing) * 1000
                output_start = perf_counter()
                output = av.VideoFrame.from_ndarray(canvas, format="bgr24")
                output.pts = frame.pts
                if frame.time_base is not None:
                    output.time_base = frame.time_base
                if skipped:
                    self.registry.record_skip(self._generation, warming=warming)
                else:
                    timings["output_av"] = (perf_counter() - output_start) * 1000
                    self.registry.record_inference(self._generation, bgr, detections, result, started, timings)
                return output
            except ModelLoadError:
                self.registry.failure(
                    self._generation,
                    "Model preparation failed. Stop the camera, check the selected model and try again.",
                )
                self._detector = None
            except Exception as exc:
                self.registry.failure(self._generation, f"Frame processing failed ({type(exc).__name__}). Retrying.")
            return frame

    def reset_session(self) -> None:
        with self._frame_lock:
            self.registry.clear_history(self._generation)
            if self._detector is not None:
                self._detector.reset_tracker()
            self._index = 0
            self._source = f"browser_webrtc_{uuid4().hex[:12]}"
            with self._config_lock:
                self._countdown = 0

    def on_ended(self) -> None:
        """Idempotent even when both the UI and the WebRTC track signal shutdown."""
        with self._frame_lock:
            self.registry.stop(self._generation)
            if self._startup is not None:
                self._startup.cancel()
                self._startup = None
            if self._detector is not None:
                self._detector.reset_tracker()
                self._detector = None
