"""Instrument a local, single-user WebRTC test server. Run from the repository root.

python -m streamlit run tools/benchmark_webrtc.py --server.address 127.0.0.1 -- --seconds 18
Append --core to omit the gallery and live dashboard fragments. Choose the image
size in Model & Inference before starting. No images are logged.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import wraps
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def summary(samples: list[float]) -> dict[str, float | int]:
    return dict(mean=round(float(np.mean(samples)), 2), median=round(float(np.median(samples)), 2),
                p95=round(float(np.percentile(samples, 95)), 2), n=len(samples))


def install(seconds: int, core: bool) -> None:
    """Instrument only this dedicated benchmark process, never the main dashboard."""
    import psutil
    from aiortc.codecs.vpx import Vp8Decoder, Vp8Encoder
    from app.components import live_dashboard as ui
    from app.components.tracker import ObjectRegistry
    from app.components.webrtc_processor import LiveDetectionVideoProcessor

    if getattr(ui, "_benchmark_installed", False):
        return
    ui._benchmark_installed = True
    process = psutil.Process()
    # One trial at a time. Streamlit reruns the entry point on each interaction.
    stage_ms = defaultdict(list)
    measuring = False

    def instrument(obj, name: str, stage: str) -> None:
        original = getattr(obj, name)

        @wraps(original)
        def timed(*args, **kwargs):
            started = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                if measuring:
                    stage_ms[stage].append((perf_counter() - started) * 1000)

        setattr(obj, name, timed)

    instrument(Vp8Encoder, "encode", "vp8_encode")
    instrument(Vp8Decoder, "decode", "vp8_decode")
    if core:
        ui._render_history = lambda *args: None
        ui._render_metrics = lambda *args: None
        ObjectRegistry._update_cards = lambda *args: None
    else:
        instrument(ui, "_render_metrics", "metrics_ui")
        instrument(ui, "_render_history", "charts_ui")
        instrument(ui, "sync_live_history", "history_transfer")
        instrument(ui, "render_object_cards_grid", "grid_ui")
        instrument(ui, "_charts", "plotly_ui")

    class Trial(LiveDetectionVideoProcessor):
        baseline = None
        finished = False
        peak = 0

        def on_ended(self) -> None:
            nonlocal measuring
            measuring = False
            super().on_ended()

        async def recv_queued(self, frames):
            nonlocal measuring
            start = perf_counter()
            output = await super().recv_queued(frames)
            end = perf_counter()
            if self.finished or not frames:
                return output
            r = self.registry
            # Read scalar counters after the callback, outside the timed section.
            with r._lock:
                counts = (r._received, r._processed, r._dropped, r._skipped)
                pt = r._timeline[-1] if r._timeline else None
            if counts[1] < 10 or pt is None or pt.frame != counts[0]:
                return output
            if self.baseline is None:
                self.resolutions = Counter()
                self.baseline = end, counts, self._config, process.cpu_times()
                stage_ms.clear()
                measuring = True
                return output
            t0, initial, cfg, cpu_start = self.baseline
            if cfg != self._config or counts[1] <= initial[1]:
                self.finished, measuring = True, False
                print("Settings changed or stream reset. Reconnect for a new trial.", flush=True)
                return output
            self.peak = max(self.peak, process.memory_info().rss)
            self.resolutions[f"{frames[-1].width}x{frames[-1].height}"] += 1
            stage_ms["callback"].append((end - start) * 1000)
            stage_ms["predict"].append(pt.inference_ms)
            for name, value in pt.stages:
                stage_ms[name].append(value)
            duration = end - t0
            if duration >= seconds:
                self.finished, measuring = True, False
                cpu_end = process.cpu_times()
                cpu_seconds = cpu_end.user + cpu_end.system - cpu_start.user - cpu_start.system
                # Query the loaded backends after timing to preserve lazy import order.
                import cv2
                import torch

                received, processed, dropped, skipped = [n - m for n, m in zip(counts, initial)]
                report = dict(size=cfg.image_size, core=core, elapsed=round(duration, 3),
                              camera=[frames[-1].width, frames[-1].height],
                              processed_resolutions=dict(self.resolutions),
                              server_cpu_seconds=round(cpu_seconds, 3),
                              threads=dict(torch_intra=torch.get_num_threads(),
                                           torch_inter=torch.get_num_interop_threads(),
                                           opencv=cv2.getNumThreads()),
                              incoming_fps=round(received / duration, 2),
                              processing_fps=round(processed / duration, 2),
                              received=received, processed=processed, dropped=dropped, skipped=skipped,
                              max_sampled_rss_mib=round(self.peak / 2**20, 1),
                              milliseconds={key: summary(samples) for key, samples in stage_ms.items()})
                print("VISIONX_BENCH " + json.dumps(report), flush=True)
            return output

    ui.LiveDetectionVideoProcessor = Trial


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.main import main

    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, choices=range(5, 121), default=18)
    parser.add_argument("--core", action="store_true")
    options = parser.parse_args()
    install(options.seconds, options.core)
    main()
