"""Live pipeline regression tests. No physical camera or network is required."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import av
import cv2
import numpy as np
import pytest

from app.components.tracker import (
    ObjectRegistry, TrackedObjectDetector, crop_thumbnail_jpeg, draw_tracked_annotations,
)
from app.components.webrtc_processor import LiveConfig, LiveDetectionVideoProcessor, resize_preserving_aspect
from src.analytics import detections_to_dataframe
from src.contracts import InvalidInputError, validate_detection_item
from src.detector import ObjectDetector


def frame(value=30):
    array = np.full((120, 160, 3), (value, 50, 150), np.uint8)
    video = av.VideoFrame.from_ndarray(array, format="bgr24")
    video.pts = 1234
    video.time_base = Fraction(1, 90000)
    return video


@pytest.fixture
def detector(monkeypatch):
    # Model predictions are mocked. The parser, ByteTrack, rendering and metrics are real.
    model = MagicMock(names={0: "person"})
    model.names = {0: "person"}
    model.task = "detect"
    model.predict.return_value = boxes(1)
    monkeypatch.setattr("ultralytics.YOLO", lambda path: model)
    d = ObjectDetector(Path(__file__))
    d.load_model()
    return d, model


def boxes(n, shift=0):
    coords = [[5 + 20*(i%7) + shift, 8 + 20*(i//7), 20 + 20*(i%7) + shift, 24 + 20*(i//7)]
              for i in range(n)]
    return [SimpleNamespace(boxes=SimpleNamespace(xyxy=coords, cls=[0]*n, conf=[0.86]*n))]


def processor(detector, registry=None, config=LiveConfig()):
    return LiveDetectionVideoProcessor(TrackedObjectDetector(detector), registry or ObjectRegistry(), config)


def test_callback_colors_box_crop_and_timestamp(detector):
    d, model = detector
    p = processor(d)
    f = frame()
    output = p.recv(f)
    assert output.pts == f.pts and output.time_base == f.time_base
    assert np.array_equal(model.predict.call_args.kwargs["source"], f.to_ndarray(format="bgr24"))
    assert not np.array_equal(output.to_ndarray(format="bgr24"), f.to_ndarray(format="bgr24"))
    s = p.registry.get_snapshot()
    assert s.cards[0].track_id == 1
    crop = cv2.imdecode(np.frombuffer(s.cards[0].thumbnail_jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert crop.shape[:2] == (16, 15)
    assert np.allclose(crop[0, 0], [30, 50, 150], atol=3)
    assert s.latest_result["detections"][0]["track_id"] == 1
    assert detections_to_dataframe([s.latest_result]).iloc[0]["track_id"] == 1
    assert p.registry.drain_results() == [s.latest_result]
    assert p.registry.drain_results() == []


def test_dynamic_yolo_settings_and_no_stale_boxes(detector):
    d, model = detector
    p = processor(d, config=LiveConfig(skip=2))
    p.recv(frame())
    skipped = p.recv(frame(55)).to_ndarray(format="bgr24")
    assert model.predict.call_count == 1
    assert np.array_equal(skipped[30:], frame(55).to_ndarray(format="bgr24")[30:])
    assert not np.array_equal(skipped[:29], frame(55).to_ndarray(format="bgr24")[:29])
    for size in (320, 480, 640, 960):
        p.update_config(LiveConfig(0.55, 0.65, size, 0))
        p.recv(frame())
        kw = model.predict.call_args.kwargs
        assert (kw["conf"], kw["iou"], kw["imgsz"], kw["save"]) == (0.55, 0.65, size, False)
    assert (d.iou_threshold, d.image_size) == (0.45, 640)
    assert p.registry.get_snapshot().skipped_frames == 1


def test_invalid_config_and_frame_recovery(detector):
    for cfg in ({"confidence": 0.09}, {"confidence": 0.96}, {"iou": float("nan")},
                {"image_size": 448}, {"skip": -1}):
        with pytest.raises(InvalidInputError):
            LiveConfig(**cfg)
    p = processor(detector[0])
    bad = MagicMock()
    bad.to_ndarray.return_value = np.zeros((0, 2), dtype=np.uint8)
    assert p.recv(bad) is bad
    assert p.registry.get_snapshot().status == "error"
    p.recv(frame())
    s = p.registry.get_snapshot()
    assert s.status == "live" and s.dropped_frames == 1 and s.last_error is None
    with pytest.raises(InvalidInputError):
        validate_detection_item(dict(s.latest_result["detections"][0], track_id=-1))


def test_failed_preview_only_counts_as_dropped(detector):
    p = processor(detector[0], config=LiveConfig(skip=2))
    p.recv(frame())
    bad = MagicMock()
    bad.to_ndarray.side_effect = ValueError("invalid preview")
    p.recv(bad)
    p.recv(frame())
    p.recv(frame())
    s = p.registry.get_snapshot()
    assert s.frames_received == 4 and s.frames_processed == 2
    assert s.skipped_frames == s.dropped_frames == 1
    assert s.status == "live"


def test_tracker_isolation_reset_and_motion(detector):
    d, model = detector
    a, b = processor(d), processor(d)
    a.recv(frame())
    model.predict.return_value = boxes(1, 2)
    a.recv(frame())
    b.recv(frame())
    assert a.registry.get_snapshot().cards[0].bbox[0] == 7
    assert b.registry.get_snapshot().cards[0].track_id == 1
    a.reset_session()
    model.predict.return_value = boxes(0)
    b.recv(frame())
    model.predict.return_value = boxes(1, 2)
    b.recv(frame())
    s = b.registry.get_snapshot()
    assert s.unique_tracked_count == 1 and s.frames_processed == 3
    assert s.events[0].event == "Object detected again"
    assert a.registry.get_snapshot().frames_processed == 0
    a.recv(frame())
    assert a.registry.get_snapshot().cards[0].track_id == 1
    assert a.registry.get_snapshot().latest_result["source"]["source_name"] != s.latest_result["source"]["source_name"]


def test_active_unique_events_independent_of_card_limit(detector):
    d, model = detector
    model.predict.return_value = boxes(30)
    p = processor(d)
    for _ in range(4):
        p.recv(frame())
    s = p.registry.get_snapshot()
    assert len(s.cards) == 24
    assert s.current_object_count == s.active_tracked_count == s.unique_tracked_count == 30
    assert s.total_detections == 120
    assert len(s.events) == 60
    assert len({(e.event, e.track_id) for e in s.events}) == 60
    model.predict.return_value = boxes(0)
    p.recv(frame())
    s = p.registry.get_snapshot()
    assert s.active_tracked_count == 0 and all(c.status == "Recently Lost" for c in s.cards)
    assert sum(e.event == "Object lost" for e in s.events) == 30
    for _ in range(33):
        p.recv(frame())
    model.predict.return_value = boxes(1)
    p.recv(frame())
    p.recv(frame())
    s = p.registry.get_snapshot()
    assert s.active_tracked_count == 1 and s.unique_tracked_count == 31


def test_worker_queue_rates_and_cleanup(detector, monkeypatch):
    d, _ = detector
    p = processor(d)
    frames = [frame() for _ in range(4)]
    asyncio.run(p.recv_queued(frames))
    import app.components.tracker as tracker
    import app.components.webrtc_processor as worker
    clock = SimpleNamespace(monotonic=lambda: 100.0)
    monkeypatch.setattr(tracker, "time", clock)
    monkeypatch.setattr(worker, "time", clock)
    p.reset_session()
    p.recv(frame())
    clock.monotonic = lambda: 101.0
    assert len(asyncio.run(p.recv_queued(frames))) == 1
    s = p.registry.get_snapshot()
    assert (s.frames_received, s.frames_processed, s.dropped_frames) == (5, 2, 3)
    assert s.incoming_fps == 4 and s.processing_fps == 1
    assert s.avg_inference_ms >= 0 and s.processing_ms >= 0
    p.on_ended()
    p.on_ended()
    p.recv(frame())
    stopped = p.registry.get_snapshot()
    assert stopped.status == "stopped" and stopped.active_tracked_count == stopped.current_object_count == 0
    assert stopped.frames_received == 5 and not stopped.cards and stopped.latest_result is None
    assert stopped.processing_fps is None


def test_rerender_and_reconnection_do_not_mix_streams(detector):
    d, _ = detector
    registry = ObjectRegistry(max_events=3, max_timeline=2)
    old = processor(d, registry)
    old.recv(frame())
    new = processor(d, registry)
    for _ in range(4):
        new.recv(frame())
    old.on_ended()
    old.reset_session()
    s = registry.get_snapshot()
    assert s.status == "live" and len(s.timeline) == 2 and s.frames_processed == 4
    s.cards[0].bbox.clear()
    s.latest_result["detections"].clear()
    assert registry.get_snapshot().cards[0].bbox and registry.get_snapshot().latest_result["detections"]


def test_second_pass_keeps_id_without_creating_weak_track(detector):
    d, model = detector
    p = processor(d)
    p.recv(frame())
    weak = boxes(2, shift=1)
    weak[0].boxes.conf = [0.32, 0.31]
    model.predict.return_value = weak
    p.recv(frame())
    s = p.registry.get_snapshot()
    assert model.predict.call_args.kwargs["conf"] == 0.25
    assert [item.get("track_id") for item in s.latest_result["detections"]] == [1, None]
    assert s.current_object_count == 2 and s.active_tracked_count == s.unique_tracked_count == 1
    assert len(s.events) == 2
    model.predict.return_value = boxes(0)
    p.recv(frame())
    model.predict.return_value = weak
    p.recv(frame())
    assert p.registry.get_snapshot().active_tracked_count == 0
    model.predict.return_value = boxes(1)
    p.recv(frame())
    s = p.registry.get_snapshot()
    assert s.cards[0].track_id == 1 and s.events[0].event == "Object detected again"


def test_per_stream_initialization_threshold(detector):
    d, model = detector
    model.predict.return_value[0].boxes.conf = [0.34]
    with pytest.raises(InvalidInputError):
        TrackedObjectDetector(d, track_threshold=0.01)
    for threshold, expected in ((0.25, 1), (0.40, 0), (0.50, 0)):
        p = LiveDetectionVideoProcessor(TrackedObjectDetector(d, track_threshold=threshold), ObjectRegistry())
        p.recv(frame())
        s = p.registry.get_snapshot()
        assert s.active_tracked_count == expected and s.total_detections == 1


def test_percentile_window_and_warning_thresholds(detector, monkeypatch):
    from app.components.live_dashboard import _render_performance
    from dataclasses import replace
    p = processor(detector[0], ObjectRegistry(max_timeline=20))
    assert p.registry.get_snapshot().latency_percentiles == (None, None)
    for _ in range(19):
        p.recv(frame())
    assert p.registry.get_snapshot().latency_percentiles[1] is None
    p.recv(frame())
    s = p.registry.get_snapshot()
    points = tuple(replace(t, inference_ms=15 * i) for i, t in enumerate(s.timeline))
    s = replace(s, timeline=points, processing_fps=8)
    assert s.latency_percentiles == pytest.approx((142.5, 270.75))
    warnings = []
    monkeypatch.setattr("streamlit.caption", lambda value: None)
    monkeypatch.setattr("streamlit.warning", warnings.append)
    _render_performance(s)
    _render_performance(replace(s, processing_fps=3))
    _render_performance(replace(s, status="stopped"))
    assert len(warnings) == 2 and "P95" in warnings[0] and "5 FPS" in warnings[1]
    p.reset_session()
    assert p.registry.get_snapshot().latency_percentiles == (None, None)


def test_concurrent_callbacks_and_ui_updates(detector):
    d, _ = detector
    p = processor(d)
    def run(k):
        p.update_config(LiveConfig(0.25 + 0.05 * (k % 4)))
        p.recv(frame())
        return p.registry.get_snapshot()
    with ThreadPoolExecutor(max_workers=4) as pool:
        snapshots = list(pool.map(run, range(25)))
    assert all(s.active_tracked_count == 1 and s.status == "live" for s in snapshots)
    s = p.registry.get_snapshot()
    assert s.frames_received == s.frames_processed == 25
    assert s.unique_tracked_count == 1 and len(s.events) == 2


def test_resize_and_crop_boundaries():
    source = np.zeros((540, 960, 3), dtype=np.uint8)
    assert resize_preserving_aspect(source, 480).shape == (270, 480, 3)
    assert resize_preserving_aspect(source, 1280) is source
    assert crop_thumbnail_jpeg(source, [5, 5, 5, 30]) is None
    assert np.array_equal(draw_tracked_annotations(source, []), source)


@pytest.fixture(scope="module")
def local_bus_sample():
    import ultralytics
    path = Path(__file__).resolve().parents[1] / "models" / "yolo11n.pt"
    sample = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    if not path.is_file() or not sample.is_file():
        pytest.skip("Requires local yolo11n.pt and the Ultralytics bus sample. No downloads.")
    d = ObjectDetector(path)
    d.load_model()
    return d, cv2.imread(str(sample))


def test_local_yolo_and_bytetrack_on_moving_sample(local_bus_sample):
    d, img = local_bus_sample
    p = processor(d)
    ids = []
    for x in (0, 3, 6):
        p.recv(av.VideoFrame.from_ndarray(np.roll(img, x, axis=1), format="bgr24"))
        s = p.registry.get_snapshot()
        assert s.status == "live", s.last_error
        ids.append(next(c.track_id for c in s.cards if c.class_name == "bus"))
    assert len(set(ids)) == 1 and ids[0] is not None
    p.on_ended()


def test_real_boxes_follow_translation_in_non_square_frame(local_bus_sample):
    """Coordinate consistency check, independent of absolute dataset accuracy."""
    d, img = local_bus_sample
    p = processor(d)
    patch = cv2.resize(img, (360, 480), interpolation=cv2.INTER_AREA)
    positions = []
    for x in (80, 120, 160):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        canvas[:, x:x + 360] = patch
        p.recv(av.VideoFrame.from_ndarray(canvas, format="bgr24"))
        s = p.registry.get_snapshot()
        bus = next(c for c in s.cards if c.class_name == "bus" and c.status == "Active")
        x1, y1, x2, y2 = bus.bbox
        assert x - 12 <= x1 <= x + 40 and x + 310 <= x2 <= x + 372
        assert 65 <= y1 <= 145 and 265 <= y2 <= 365
        positions.append((bus.track_id, (x1 + x2) / 2))
    assert len({tid for tid, _ in positions}) == 1
    assert positions[-1][1] - positions[0][1] == pytest.approx(80, abs=15)
    p.on_ended()


def test_bus_false_positive_and_false_negative_examples(local_bus_sample):
    """Visual reference has a bus and no skateboard. Report errors without requiring them to persist."""
    d, img = local_bus_sample
    def scores(conf, label):
        results = d.detect(img, conf_threshold=conf)
        return [item["confidence"] for item in results["detections"] if item["class_name"] == label]

    default_bus = scores(0.25, "bus")
    assert default_bus and not scores(0.25, "skateboard")
    false_positives = scores(0.10, "skateboard")
    strict_bus = scores(0.95, "bus")
    print("Skateboard false positive scores at 0.10", false_positives)
    print("Bus false negative at 0.95", not strict_bus)
    assert all(0.10 <= score < 0.25 for score in false_positives)
    assert bool(strict_bus) == (max(default_bus) > 0.95)


def test_recent_rates_include_inflight_and_decay_during_stall(detector, monkeypatch):
    import app.components.tracker as tracker
    now = [10.]
    monkeypatch.setattr(tracker, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr("app.components.webrtc_processor.time", tracker.time)
    p = processor(detector[0])
    p.recv(frame())
    now[0] += 1
    p.registry.arrival(p._generation, 3, (160, 120))
    s = p.registry.get_snapshot()
    assert (s.incoming_fps, s.processing_fps) == (3, 0)
    assert s.arrival_interval_ms == pytest.approx(1000 / 3)
    now[0] += 4
    s = p.registry.get_snapshot()
    assert (s.incoming_fps, s.processing_fps) == (0, 0)


def test_queue_newest_only_and_distinct_warmup_counts(detector):
    from concurrent.futures import Future
    d, model = detector
    p = processor(d, config=LiveConfig(skip=1))
    p._startup = Future()
    p.recv(frame())
    p._startup.set_result(None)
    assert asyncio.run(p.recv_queued([])) == []
    asyncio.run(p.recv_queued([frame(60), frame(70), frame(80)]))
    assert model.predict.call_args.kwargs["source"][80, 80, 0] == 80
    p.recv(frame(90))
    asyncio.run(p.recv_queued([frame(100), frame(110)]))
    s = p.registry.get_snapshot()
    assert s.input_size == (160, 120)
    assert (s.warmup_frames, s.skipped_frames, s.dropped_frames, s.frames_processed) == (1, 1, 3, 2)
    assert s.frames_received == 7 and model.predict.call_count == 2
    assert s.unique_tracked_count == 1 and s.cards[0].track_id == 1


def test_stationary_gallery_does_not_reencode_unchanged_pixels(detector, monkeypatch):
    import app.components.tracker as tracker
    clock = [0.]
    monkeypatch.setattr(tracker, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    encode = MagicMock(wraps=crop_thumbnail_jpeg)
    monkeypatch.setattr(tracker, "crop_thumbnail_jpeg", encode)
    p = processor(detector[0])
    for value in (30, 30, 30, 160, 160):
        clock[0] += 1.2
        p.recv(frame(value))
    assert encode.call_count == 2
    assert p.registry.get_snapshot().total_detections == 5
    p.on_ended()
    assert not p.registry._thumb_samples and not p.registry.get_snapshot().cards


def test_real_stage_timings_and_matched_windows(local_bus_sample):
    d, image = local_bus_sample
    p = processor(d, ObjectRegistry(max_timeline=2))
    for _ in range(3):
        p.recv(av.VideoFrame.from_ndarray(image, format="bgr24"))
    s = p.registry.get_snapshot()
    assert len(s.timeline) == 2
    assert s.avg_inference_ms == pytest.approx(np.mean([t.inference_ms for t in s.timeline]))
    mean, median, p95 = s.processing_summary
    assert mean == pytest.approx(median) and mean >= s.avg_inference_ms and p95 is None
    for point in s.timeline:
        stages = dict(point.stages)
        assert {"input_bgr", "resize", "yolo_preprocess", "yolo_inference", "yolo_postprocess",
                "association", "draw", "output_av", "gallery", "registry"} <= stages.keys()
        assert all(0 <= ms <= point.processing_ms for ms in stages.values())
    p.on_ended()


def test_cleanup_cannot_race_inflight_frame(detector):
    from threading import Event
    d, model = detector
    started, release = Event(), Event()

    def predict(**kwargs):
        started.set()
        assert release.wait(timeout=5)
        return boxes(1)

    model.predict.side_effect = predict
    p = processor(d)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(p.recv, frame())
        assert started.wait(timeout=5)
        stop = pool.submit(p.on_ended)
        release.set()
        pending.result(timeout=10)
        stop.result(timeout=10)
    p.recv(frame())
    s = p.registry.get_snapshot()
    assert s.status == "stopped" and s.frames_processed == 1 and not s.cards
    assert model.predict.call_count == 1


def test_optional_tracking_keeps_detection_and_boxes(detector):
    from app.components.live_dashboard import _active_classes

    tracker = TrackedObjectDetector(detector[0], tracking_enabled=False)
    p = LiveDetectionVideoProcessor(tracker, ObjectRegistry())
    source = frame()
    output = p.recv(source)
    s = p.registry.get_snapshot()
    assert s.frames_processed == 1 and s.current_object_count == 1
    assert s.total_detections == 1 and not s.cards and not s.events
    assert s.unique_tracked_count == s.active_tracked_count == 0
    assert s.latest_result["detections"][0].get("track_id") is None
    assert not np.array_equal(output.to_ndarray(format="bgr24"), source.to_ndarray(format="bgr24"))
    assert "person · 0.86" in _active_classes(s)
    p.on_ended()


def test_active_class_summary_uses_latest_frame_not_gallery(detector):
    from app.components.live_dashboard import _active_classes

    d, model = detector
    model.predict.return_value = boxes(4)
    p = processor(d, ObjectRegistry(max_cards=1))
    p.recv(frame())
    s = p.registry.get_snapshot()
    assert len(s.cards) == 1 and "4 IDs" in _active_classes(s)
    model.predict.return_value = boxes(0)
    p.recv(frame())
    assert "person" not in _active_classes(p.registry.get_snapshot())
    p.on_ended()
