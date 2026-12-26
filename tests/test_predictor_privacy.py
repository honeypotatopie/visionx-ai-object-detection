"""Frame ownership across shared YOLO calls, streams and session resets."""

from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import weakref

import av
import numpy as np
import pytest

from app.components import state
from app.components.tracker import ObjectRegistry, TrackedObjectDetector
from app.components.webrtc_processor import LiveDetectionVideoProcessor
from src.contracts import InferenceError
from src.detector import ObjectDetector
from src.image_processor import ImageProcessor


class RetainingModel:
    """Mirror the per-call references in Ultralytics' NumPy prediction path."""

    task = "detect"
    names = {0: "person"}

    def __init__(self):
        self.predictor = SimpleNamespace(batch=None, results=None, dataset=None, plotted_img=None)
        self.failure = None

    def predict(self, source, **kwargs):
        self.assert_released()
        p = self.predictor
        p.batch = (["image.jpg"], [source], [""])
        p.dataset = SimpleNamespace(im0=[source])
        p.plotted_img = source.copy()
        score = 2.0 if self.failure == "parse" else 0.9
        boxes = SimpleNamespace(xyxy=[[6, 8, 30, 40]], cls=[0], conf=[score])
        p.results = [SimpleNamespace(orig_img=source, boxes=boxes, speed={"inference": 2.5})]
        if self.failure == "predict":
            raise RuntimeError("simulated failure")
        return p.results

    def assert_released(self):
        p = self.predictor
        assert p.results is p.batch is p.dataset is p.plotted_img is None


@pytest.fixture
def loaded(monkeypatch):
    model = RetainingModel()
    monkeypatch.setattr("ultralytics.YOLO", lambda path: model)
    detector = ObjectDetector(Path(__file__))
    detector.load_model()
    return detector, model


def test_extract_before_detach_preserves_output_and_releases_input(loaded, monkeypatch):
    detector, model = loaded
    extract = detector._extract_detections
    caller_results = []

    def observe(results, **dimensions):
        p = model.predictor
        assert p.results is results
        assert p.dataset.im0[0] is p.batch[1][0] is results[0].orig_img
        caller_results.append(results)
        return extract(results, **dimensions)

    monkeypatch.setattr(detector, "_extract_detections", observe)
    pixels = np.full((64, 96, 3), 85, np.uint8)
    ref = weakref.ref(pixels)
    output = ImageProcessor(detector).process_image(pixels, input_color_space="BGR")
    model.assert_released()
    assert caller_results[0][0].orig_img is pixels
    assert output.result["detections"] == [
        {"class_id": 0, "class_name": "person", "confidence": 0.9, "bbox": [6, 8, 30, 40]}
    ]
    assert output.annotated_frame.shape == pixels.shape
    assert np.any(output.annotated_frame != pixels) and np.all(pixels == 85)
    caller_results.clear()
    del pixels
    gc.collect()
    assert ref() is None
    assert detector.is_loaded and detector._model is model


@pytest.mark.parametrize("failure", ["predict", "parse"])
def test_failure_also_detaches_and_allows_retry(loaded, failure):
    detector, model = loaded
    model.failure = failure
    with pytest.raises(InferenceError):
        detector.detect(np.zeros((64, 96, 3), np.uint8))
    model.assert_released()
    model.failure = None
    timings = {}
    assert detector.detect(np.ones((64, 96, 3), np.uint8), timings=timings)["total_objects"] == 1
    assert timings["yolo_inference"] == 2.5
    model.assert_released()


def test_shared_views_release_before_unlock(loaded, monkeypatch):
    detector, model = loaded
    lock = detector._predict_lock
    extracting, waiting = Event(), Event()

    class ObservedLock:
        def __enter__(self):
            if extracting.is_set():
                waiting.set()
            lock.acquire()

        def __exit__(self, *exc):
            try:
                model.assert_released()
            finally:
                lock.release()

    detector._predict_lock = ObservedLock()
    other = detector.configured(iou_threshold=0.6, image_size=320)
    extract = detector._extract_detections

    def pause_first(results, **dimensions):
        extracting.set()
        assert waiting.wait(timeout=10)
        assert lock.locked() and model.predictor.results is results
        assert np.all(results[0].orig_img == 17)
        return extract(results, **dimensions)

    monkeypatch.setattr(detector, "_extract_detections", pause_first)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(detector.detect, np.full((64, 96, 3), 17, np.uint8))
        assert extracting.wait(timeout=10)
        second = pool.submit(other.detect, np.full((80, 96, 3), 23, np.uint8))
        assert first.result(timeout=15)["source"]["frame_height"] == 64
        assert second.result(timeout=15)["source"]["frame_height"] == 80
    model.assert_released()


def test_stop_and_reset_preserve_other_stream_and_release_frames(loaded, monkeypatch):
    detector, model = loaded
    monkeypatch.setattr(state.st, "session_state", {})
    state.init_session_state()
    first = LiveDetectionVideoProcessor(TrackedObjectDetector(detector), state.get_live_registry())
    other = LiveDetectionVideoProcessor(TrackedObjectDetector(detector), ObjectRegistry())
    state.st.session_state["visionx_processor"] = first

    def send(stream, value):
        pixels = np.full((64, 96, 3), value, np.uint8)
        out = stream.recv(av.VideoFrame.from_ndarray(pixels, format="bgr24"))
        assert np.any(out.to_ndarray(format="bgr24") != pixels)
        assert stream.registry.get_snapshot().latest_result["detections"][0]["track_id"] == 1
        model.assert_released()

    send(first, 10)
    send(other, 80)
    assert first._detector._tracker is not other._detector._tracker
    state.stop_live_processor()
    assert len(state.get_detection_history()) == 1
    model.assert_released()
    state.clear_detection_history()
    assert state.get_detection_history() == []
    model.assert_released()
    send(other, 90)
    assert other.registry.get_snapshot().frames_processed == 2
    other.reset_session()
    assert other.registry.get_snapshot().frames_processed == 0
    model.assert_released()
    other.on_ended()
