"""Offline CPU benchmark. Run from the repo root with python -m tools.benchmark_live 640."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import av
import cv2
import numpy as np

from app.components.tracker import ObjectRegistry, TrackedObjectDetector, draw_tracked_annotations
from app.components.webrtc_processor import LiveConfig, LiveDetectionVideoProcessor
from src.detector import ObjectDetector


def benchmark(size: int, *, stages: bool = False) -> dict:
    os.environ["YOLO_OFFLINE"] = "True"
    os.environ["YOLO_AUTOINSTALL"] = "False"
    os.environ["ULTRALYTICS_SAFE_LOAD"] = "True"
    import ultralytics

    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        process = None

    sample = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    weights = Path(__file__).resolve().parents[1] / "models" / "yolo11n.pt"
    if not sample.is_file() or not weights.is_file():
        raise FileNotFoundError("Local bus.jpg and yolo11n.pt are required. No downloads.")
    image = cv2.imread(str(sample))
    if stages:
        detector = ObjectDetector(weights, device="cpu").configured(iou_threshold=0.45, image_size=size)
        detector.load_model()
        return benchmark_stages(detector, image, process)
    frame = av.VideoFrame.from_ndarray(image, format="bgr24")
    registry = ObjectRegistry()
    worker = LiveDetectionVideoProcessor(
        TrackedObjectDetector(ObjectDetector(weights, device="cpu")), registry, LiveConfig(image_size=size)
    )
    try:
        for _ in range(5):
            worker.recv(frame)
        if registry.get_snapshot().frames_processed != 5:
            raise RuntimeError(registry.get_snapshot().last_error)
        worker.reset_session()
        rss = []
        start = time.perf_counter()
        for _ in range(60):
            worker.recv(frame)
            if process:
                rss.append(process.memory_info().rss)
        elapsed = time.perf_counter() - start
        s = registry.get_snapshot()
        if s.frames_processed != 60:
            raise RuntimeError(s.last_error or "Incomplete sample")
        median, p95 = s.latency_percentiles
        return dict(size=size, samples=s.frames_processed, boxes=s.current_object_count,
                    median_ms=round(median, 1), p95_ms=round(p95, 1),
                    callback_fps=round(s.frames_processed / elapsed, 2),
                    max_sampled_rss_mib=round(max(rss) / 2**20, 1) if rss else None)
    finally:
        worker.on_ended()


def benchmark_stages(detector: ObjectDetector, image: np.ndarray, process) -> dict:
    """Interleave the three workloads so changes in clock speed affect all stages."""
    import torch

    patch = cv2.resize(image, (360, 480))
    trackers = {key: TrackedObjectDetector(detector) for key in ("track", "draw")}
    samples = {key: [] for key in ("yolo", "track", "draw")}
    rss = dict.fromkeys(samples, 0)
    for i in range(70):
        canvas = np.zeros((480, 640, 3), np.uint8)
        x = int(140 + 55 * np.sin(i * np.pi / 48))
        canvas[:, x:x + 360] = patch
        keys = list(samples)
        for key in keys[i % 3:] + keys[:i % 3]:
            start = time.perf_counter_ns()
            if key == "yolo":
                detector.detect(canvas)
            else:
                items, _, _ = trackers[key].process_frame(
                    canvas, conf_threshold=0.25, image_size=detector.image_size, frame_index=i
                )
                if key == "draw":
                    draw_tracked_annotations(canvas, items)
            elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            if i >= 10:
                samples[key].append(elapsed_ms)
                if process:
                    rss[key] = max(rss[key], process.memory_info().rss)
    report = {"size": detector.image_size, "torch": torch.get_num_threads(), "opencv": cv2.getNumThreads()}
    for key, values in samples.items():
        report[key] = dict(n=len(values), fps=round(1000 * len(values) / sum(values), 2),
                           mean=round(float(np.mean(values)), 2), median=round(float(np.median(values)), 2),
                           p95=round(float(np.percentile(values, 95)), 2),
                           rss_mib=round(rss[key] / 2**20, 1) if process else None)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=(320, 480, 640, 960))
    parser.add_argument("--stages", action="store_true", help="Measure cumulative YOLO, tracking and drawing costs.")
    args = parser.parse_args()
    print(json.dumps(benchmark(args.size, stages=args.stages)))
