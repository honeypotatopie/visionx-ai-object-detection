"""Per-stream ByteTrack association, annotated video, bounded live analytics and crops."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
import threading
import time
from time import perf_counter
from types import SimpleNamespace
from typing import Literal

import cv2
import numpy as np

from src.contracts import DetectionItem, DetectionResult, InvalidInputError
from src.detector import ObjectDetector
from src.image_processor import place_label, validate_image_array

StreamStatus = Literal["ready", "connecting", "live", "stopped", "error"]
ObjectStatus = Literal["Active", "Recently Lost"]


_TRACK_BGR_PALETTE: tuple[tuple[int, int, int], ...] = (
    (248, 189, 56),   # Sky (#38BDF8)
    (241, 102, 99),   # Indigo (#6366F1)
    (94, 197, 34),    # Emerald (#22C55E)
    (11, 158, 245),   # Amber (#F59E0B)
    (250, 139, 167),  # Soft Violet (#A78BFA)
    (191, 212, 45),   # Teal (#2DD4BF)
    (133, 113, 251),  # Rose (#FB7185)
    (250, 165, 96),   # Blue (#60A5FA)
)


@dataclass(slots=True)
class TrackedDetection:
    """Single detection entry optionally associated with a persistent tracking ID."""

    class_id: int
    class_name: str
    confidence: float
    bbox: list[int]  # [x1, y1, x2, y2] in pixel coordinates
    track_id: int | None = None

    @property
    def display_label(self) -> str:
        """Human-readable object label including persistent ID when available."""
        title = self.class_name.replace("_", " ").title()
        if self.track_id is not None:
            return f"{title} #{self.track_id}"
        return title


@dataclass(slots=True)
class TrackedObjectCard:
    """Card data representing an actual detected or tracked object with cropped thumbnail."""

    key: str
    class_id: int
    class_name: str
    track_id: int | None
    confidence: float
    bbox: list[int]
    first_seen_ts: str
    last_seen_ts: str
    last_seen_mono: float
    status: ObjectStatus
    thumbnail_jpeg: bytes | None
    is_tracked: bool


@dataclass(frozen=True, slots=True)
class DetectionEvent:
    timestamp: str
    event: str
    class_name: str
    track_id: int
    confidence: float


@dataclass(frozen=True, slots=True)
class TimelinePoint:
    frame: int
    detections: int
    active: int
    incoming_fps: float | None
    processing_fps: float | None
    inference_ms: float
    processing_ms: float
    stages: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class LiveMetricsSnapshot:
    status: StreamStatus
    last_error: str | None
    frames_received: int
    frames_processed: int
    skipped_frames: int
    dropped_frames: int
    current_object_count: int
    active_tracked_count: int
    unique_tracked_count: int
    total_detections: int
    unique_classes: int
    incoming_fps: float | None
    processing_fps: float | None
    avg_inference_ms: float | None
    processing_ms: float | None
    class_counts: dict[str, int]
    confidences: tuple[float, ...]
    cards: tuple[TrackedObjectCard, ...]
    events: tuple[DetectionEvent, ...]
    timeline: tuple[TimelinePoint, ...]
    latest_result: DetectionResult | None
    warmup_frames: int = 0
    input_size: tuple[int, int] | None = None
    arrival_interval_ms: float | None = None

    @property
    def processing_summary(self) -> tuple[float, float, float | None] | None:
        """Mean, median and P95 over the same completed frames as the inference percentiles."""
        if not self.timeline:
            return None
        samples = [point.processing_ms for point in self.timeline]
        median, tail = np.percentile(samples, (50, 95))
        return sum(samples) / len(samples), float(median), float(tail) if len(samples) >= 20 else None

    @property
    def latency_percentiles(self) -> tuple[float | None, float | None]:
        """Rolling median and P95 in ms. Only report P95 after 20 completed predictions."""
        samples = [point.inference_ms for point in self.timeline]
        if not samples:
            return None, None
        median, p95 = np.percentile(samples, (50, 95))
        return float(median), float(p95) if len(samples) >= 20 else None


def draw_tracked_annotations(
    frame_bgr: np.ndarray,
    detections: Sequence[TrackedDetection],
) -> np.ndarray:
    """Draw clean bounding boxes, class labels, IDs, and confidence on a BGR frame copy."""
    canvas = frame_bgr.copy()
    if not detections:
        return canvas

    height, width = int(canvas.shape[0]), int(canvas.shape[1])
    thickness = max(1, min(3, round(min(height, width) / 280)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.68, min(height, width) / 680.0))
    text_thickness = 1 if font_scale < 0.6 else 2
    labels: list[tuple[int, int, int, int]] = []

    for det in detections:
        raw_x1, raw_y1, raw_x2, raw_y2 = det.bbox
        x1 = max(0, min(raw_x1, width - 1))
        y1 = max(0, min(raw_y1, height - 1))
        x2 = max(x1, min(raw_x2, width - 1))
        y2 = max(y1, min(raw_y2, height - 1))

        color_seed = det.track_id if det.track_id is not None else det.class_id
        color = _TRACK_BGR_PALETTE[color_seed % len(_TRACK_BGR_PALETTE)]

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

        label = f"{det.display_label} {det.confidence * 100:.0f}%"
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
        pad_x, pad_y = 5, 4
        box_h = text_h + baseline + 2 * pad_y
        box_w = text_w + 2 * pad_x
        bg_x1, bg_y1, bg_x2, bg_y2 = place_label(x1, y1, y2, box_w, box_h, width, height, labels)

        cv2.rectangle(canvas, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
        luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        text_color = (15, 23, 42) if luminance > 145 else (248, 250, 252)
        cv2.putText(
            canvas,
            label,
            (min(width - 1, bg_x1 + pad_x), max(text_h + pad_y, bg_y2 - baseline - pad_y)),
            font,
            font_scale,
            text_color,
            text_thickness,
            cv2.LINE_AA,
        )

    return canvas


def crop_thumbnail_jpeg(
    frame_bgr: np.ndarray,
    bbox: Sequence[int],
    *,
    max_side: int = 160,
    jpeg_quality: int = 80,
) -> bytes | None:
    """Crop an actual detection bbox from ``frame_bgr`` and encode as a small JPEG."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or len(bbox) != 4:
        return None
    height, width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    x1 = max(0, min(int(bbox[0]), width))
    y1 = max(0, min(int(bbox[1]), height))
    x2 = max(x1, min(int(bbox[2]), width))
    y2 = max(y1, min(int(bbox[3]), height))

    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None

    crop = frame_bgr[y1:y2, x1:x2]
    ch, cw = int(crop.shape[0]), int(crop.shape[1])
    longest = max(ch, cw)
    if longest > max_side:
        scale = max_side / float(longest)
        new_w = max(1, int(round(cw * scale)))
        new_h = max(1, int(round(ch * scale)))
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(
        ".jpg",
        crop,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(max(30, min(95, jpeg_quality)))],
    )
    if not ok:
        return None
    return encoded.tobytes()


TRACK_BUFFER = 30  # Processed frames, independent of the number of cards.
TRACK_THRESHOLDS = (0.25, 0.40, 0.50)
DEFAULT_TRACK_THRESHOLD = 0.40


class TrackedObjectDetector:
    """One ByteTrack instance per stream. Never attach tracking callbacks to a cached YOLO predictor."""

    def __init__(self, detector: ObjectDetector, *, track_threshold: float = DEFAULT_TRACK_THRESHOLD,
                 tracking_enabled: bool = True) -> None:
        if track_threshold not in TRACK_THRESHOLDS:
            raise InvalidInputError("Unsupported ByteTrack threshold.")
        self._track_threshold = track_threshold
        self._tracking_enabled = tracking_enabled
        self.detector = detector
        self._configured: ObjectDetector | None = None
        self._tracker = None
        self._lock = threading.Lock()

    def reset_tracker(self) -> None:
        with self._lock:
            if self._tracker is not None:
                self._tracker.reset()
                self._tracker = None

    def _associate(self, items: list[DetectionItem], shape: tuple[int, int]) -> None:
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker

        if self._tracker is None:
            # Keep YOLO's confidence cutoff independent. Lower scores can support
            # existing tracks through the second IoU pass but cannot start IDs.
            self._tracker = BYTETracker(SimpleNamespace(
                track_high_thresh=self._track_threshold, track_low_thresh=0.10,
                new_track_thresh=self._track_threshold,
                track_buffer=TRACK_BUFFER, match_thresh=0.8, fuse_score=True,
            ))
        rows = np.asarray(
            [[*d["bbox"], d["confidence"], d["class_id"]] for d in items],
            dtype=np.float32,
        ).reshape(-1, 6)
        # update() also needs empty frames so lost tracks age out. The final column
        # is the original detection index, not the order of the returned tracks.
        tracks = self._tracker.update(Boxes(rows, shape))
        for row in tracks:
            index = int(row[-1])
            if 0 <= index < len(items):
                items[index]["track_id"] = int(row[4])

    def process_frame(
        self, frame_bgr: np.ndarray, *, conf_threshold: float, iou_threshold: float = 0.45,
        image_size: int = 640, source_name: str = "browser_webrtc", frame_index: int = 0,
        timings: dict[str, float] | None = None,
    ) -> tuple[list[TrackedDetection], DetectionResult, float]:
        frame_bgr = validate_image_array(frame_bgr)
        height, width = frame_bgr.shape[:2]
        with self._lock:
            if not self.detector.is_loaded:
                self.detector.load_model()
            predictor = self._configured
            if predictor is None or (predictor.iou_threshold, predictor.image_size) != (iou_threshold, image_size):
                predictor = self.detector.configured(iou_threshold=iou_threshold, image_size=image_size)
                self._configured = predictor
            result = predictor.detect(
                frame_bgr, conf_threshold=conf_threshold, timings=timings,
                source={"source_type": "webcam", "source_name": source_name,
                        "frame_index": frame_index, "frame_width": width, "frame_height": height},
            )
            # Keep all current YOLO boxes, including those not yet confirmed by ByteTrack.
            start = perf_counter()
            if self._tracking_enabled:
                self._associate(result["detections"], (height, width))
            if timings is not None:
                timings["association"] = (perf_counter() - start) * 1000
            tracked = [TrackedDetection(**item) for item in result["detections"]]
            return tracked, result, result["inference_time"] * 1000


class ObjectRegistry:
    """One session's bounded live telemetry. Only the UI drains detection metadata."""

    def __init__(self, *, max_cards: int = 24, max_events: int = 300, max_timeline: int = 60) -> None:
        self._lock = threading.Lock()
        self._max_cards = max(1, max_cards)
        self._events: deque[DetectionEvent] = deque(maxlen=max_events)
        self._timeline: deque[TimelinePoint] = deque(maxlen=max_timeline)
        self._pending: deque[DetectionResult] = deque(maxlen=300)
        self._generation = 0
        self._status: StreamStatus = "ready"
        self._error: str | None = None
        self._clear_counts()

    def _clear_counts(self) -> None:
        self._received = self._processed = self._skipped = self._dropped = 0
        self._total = self._unique = 0
        self._warmup = 0
        self._input_size: tuple[int, int] | None = None
        self._arrival_time: float | None = None
        self._interval: float | None = None
        self._cards: dict[int, TrackedObjectCard] = {}
        self._thumb_time: dict[int, float] = {}
        self._thumb_samples: dict[int, np.ndarray] = {}
        self._active: dict[int, TrackedDetection] = {}
        self._seen: dict[int, int] = {}
        self._first_seen: dict[int, str] = {}
        self._counts: Counter[str] = Counter()
        self._confidences: deque[float] = deque(maxlen=500)
        self._rates: deque[tuple[float, int, int]] = deque(maxlen=480)
        self._events.clear()
        self._timeline.clear()
        self._latest: DetectionResult | None = None

    def begin_stream(self) -> int:
        with self._lock:
            self._generation += 1
            self._clear_counts()
            self._status = "connecting"
            self._error = None
            return self._generation

    def clear_history(self, generation: int | None = None) -> None:
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            self._clear_counts()
            self._pending.clear()
            self._error = None

    def drain_results(self) -> list[DetectionResult]:
        with self._lock:
            results = list(self._pending)
            self._pending.clear()
            return results

    def stop(self, generation: int) -> None:
        with self._lock:
            if generation != self._generation:
                return
            self._generation += 1
            self._status = "stopped"
            self._latest = None
            self._active.clear()
            self._seen.clear()
            self._first_seen.clear()
            self._cards.clear()
            self._thumb_time.clear()
            self._thumb_samples.clear()
            self._rates.clear()
            self._interval = None

    def failure(self, generation: int, message: str) -> None:
        with self._lock:
            if generation == self._generation:
                self._status = "error"
                self._error = message
                self._dropped += 1
                self._latest = None

    def arrival(self, generation: int, batch_size: int, dimensions: tuple[int, int] | None = None,
                *, received_at: float | None = None) -> None:
        with self._lock:
            if generation != self._generation or batch_size < 1:
                return
            self._received += batch_size
            self._dropped += batch_size - 1
            self._input_size = dimensions
            now = time.monotonic() if received_at is None else received_at
            if self._arrival_time is not None:
                self._interval = (now - self._arrival_time) * 1000 / batch_size
            self._arrival_time = now
            self._sample_rates(now)

    def record_skip(self, generation: int, *, warming: bool = False) -> None:
        """Only a successfully returned preview counts as skipped. Invalid frames are dropped."""
        with self._lock:
            if generation == self._generation:
                if warming:
                    self._warmup += 1
                else:
                    self._skipped += 1

    def _sample_rates(self, now: float) -> None:
        if self._rates and self._rates[-1][0] == now:
            self._rates.pop()
        self._rates.append((now, self._received, self._processed))

    def _fps(self, now: float) -> tuple[float | None, float | None]:
        # Differences of actual counters over the same rolling wall-clock interval.
        while len(self._rates) > 1 and now - self._rates[1][0] >= 3:
            self._rates.popleft()
        if not self._rates:
            return None, None
        start, received, processed = self._rates[0]
        span = min(3.0, now - start)
        if span < 0.25:
            return None, None
        if now - self._rates[-1][0] >= 3:
            return 0.0, 0.0
        if len(self._rates) < 2:
            return None, None
        return (self._received - received) / span, (self._processed - processed) / span

    def _event(self, kind: str, det: TrackedDetection, timestamp: str) -> None:
        if det.track_id is not None:
            self._events.appendleft(DetectionEvent(
                timestamp, kind, det.class_name, det.track_id, det.confidence
            ))

    def record_inference(
        self, generation: int, frame_bgr: np.ndarray, detections: Sequence[TrackedDetection],
        result: DetectionResult, started: float, timings: dict[str, float] | None = None,
    ) -> None:
        registry_start = perf_counter()
        now = time.monotonic()
        timestamp = result["timestamp"]
        with self._lock:
            if generation != self._generation:
                return
            self._status, self._error = "live", None
            self._latest = result
            self._pending.append(result)
            self._processed += 1
            self._total += len(detections)
            self._counts.update(d.class_name for d in detections)
            self._confidences.extend(d.confidence for d in detections)
            active = {d.track_id: d for d in detections if d.track_id is not None}
            for tid in self._active.keys() - active.keys():
                self._event("Object lost", self._active[tid], timestamp)
            for tid, det in active.items():
                if tid not in self._seen:
                    self._unique += 1
                    self._first_seen[tid] = timestamp[11:19]
                    self._event("New object detected", det, timestamp)
                    self._event("Object tracking started", det, timestamp)
                elif tid not in self._active:
                    self._event("Object detected again", det, timestamp)
                self._seen[tid] = self._processed
            self._active = active
            # ByteTrack cannot revive IDs once removed. Allow one extra update for removal.
            self._seen = {k: n for k, n in self._seen.items() if self._processed - n <= TRACK_BUFFER + 1}
            self._first_seen = {k: self._first_seen[k] for k in self._seen}
            before_cards = perf_counter()
            self._update_cards(active, frame_bgr, timestamp, now)
            after_cards = perf_counter()
            inference_ms = result["inference_time"] * 1000
            finished = time.monotonic()
            self._sample_rates(finished)
            rates = self._fps(finished)
            if timings is not None:
                timings["gallery"] = (after_cards - before_cards) * 1000
                timings["registry"] = ((before_cards - registry_start) + (perf_counter() - after_cards)) * 1000
            self._timeline.append(TimelinePoint(
                self._received, len(detections), len(active), *rates,
                inference_ms, (perf_counter() - started) * 1000, tuple((timings or {}).items()),
            ))

    def _update_cards(
        self, active: dict[int, TrackedDetection], frame: np.ndarray, stamp: str, now: float,
    ) -> None:
        for tid, card in list(self._cards.items()):
            if tid not in active:
                card.status = "Recently Lost"
                if now - card.last_seen_mono > 5:
                    self._cards.pop(tid)
                    self._thumb_time.pop(tid, None)
                    self._thumb_samples.pop(tid, None)
        # Prefer visible tracks over older crops, without touching tracking or analytics.
        for tid, det in list(active.items())[:self._max_cards]:
            old = self._cards.get(tid)
            thumb = old.thumbnail_jpeg if old else None
            if thumb is None or old.class_id != det.class_id or now - self._thumb_time[tid] >= 1.0:
                x1, y1, x2, y2 = det.bbox
                crop = frame[y1:y2, x1:x2]
                if crop.size:
                    # A tiny signature avoids recompressing unchanged crops on every UI tick.
                    sample = cv2.resize(crop, (12, 12), interpolation=cv2.INTER_NEAREST)
                    prev = self._thumb_samples.get(tid)
                    if thumb is None or prev is None or old.class_id != det.class_id or cv2.absdiff(prev, sample).mean() > 4:
                        thumb = crop_thumbnail_jpeg(frame, det.bbox)
                        self._thumb_samples[tid] = sample
                self._thumb_time[tid] = now
            self._cards[tid] = TrackedObjectCard(
                f"track:{tid}", det.class_id, det.class_name, tid, det.confidence, list(det.bbox),
                self._first_seen[tid], stamp[11:19], now, "Active", thumb, True,
            )
        newest = sorted(self._cards, key=lambda k: (k in active, self._cards[k].last_seen_mono), reverse=True)
        for tid in newest[self._max_cards:]:
            del self._cards[tid]
            self._thumb_time.pop(tid, None)
            self._thumb_samples.pop(tid, None)

    def get_snapshot(self) -> LiveMetricsSnapshot:
        with self._lock:
            cards = sorted(self._cards.values(), key=lambda c: (c.status != "Active", -c.last_seen_mono))
            incoming, processing = self._fps(time.monotonic())
            return LiveMetricsSnapshot(
                status=self._status, last_error=self._error,
                frames_received=self._received, frames_processed=self._processed,
                skipped_frames=self._skipped, dropped_frames=self._dropped,
                current_object_count=self._latest["total_objects"] if self._latest else 0,
                active_tracked_count=len(self._active), unique_tracked_count=self._unique,
                total_detections=self._total, unique_classes=len(self._counts),
                incoming_fps=incoming, processing_fps=processing,
                avg_inference_ms=(sum(p.inference_ms for p in self._timeline) / len(self._timeline)
                                  if self._timeline else None),
                processing_ms=self._timeline[-1].processing_ms if self._timeline else None,
                class_counts=dict(self._counts), confidences=tuple(self._confidences),
                cards=tuple(deepcopy(cards)), events=tuple(self._events), timeline=tuple(self._timeline),
                latest_result=deepcopy(self._latest),
                warmup_frames=self._warmup, input_size=self._input_size, arrival_interval_ms=self._interval,
            )
