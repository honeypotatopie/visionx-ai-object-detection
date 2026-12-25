# Live webcam performance on CPU

These notes preserve earlier optimization and dashboard trials. See the [cleanup measurements](performance.md) and [three-round investigation](performance-investigation.md) for the subsequent runs.

## Dashboard redesign verification

A second series after the UI redesign used the same localhost Chrome virtual camera, moving bus scene, YOLO11n FP32, enabled ByteTrack, gallery, activity log and charts. Each trial excluded 10 initial completions and ran for 45 seconds with frame skip 0. The prior 45-second runs in the browser table below provide the baseline. No physical camera was used. These are separate CPU trials under variable load, so the difference cannot be attributed to the design alone.

| Size | Prior FPS | Incoming FPS | New completed FPS | Received / completed / dropped | Callback mean / median / P95 (ms) | Server RSS MiB |
|---|---:|---:|---:|---|---|---:|
| 320 | 23.94 | 30.00 | 29.54 | 1351 / 1330 / 21 | 28.25 / 26.91 / 38.70 | 581.8 |
| 480 | 19.56 | 29.97 | 24.75 | 1349 / 1114 / 235 | 39.79 / 38.10 / 49.99 | 598.2 |
| 640 | 17.48 | 30.00 | 19.78 | 1350 / 890 / 460 | 50.09 / 48.36 / 61.03 | 620.5 |

Each trial recorded 45 metric refreshes and 9 chart refreshes. Median metrics rendering took 5.94–6.68 ms per update. Median chart rendering took 29.77–31.08 ms. The 640 run still averaged below 20 FPS. Use 480 for a balance between throughput and detail on this machine.

## Findings and configuration before the redesign

Use local YOLO11n FP32, frame skip 0, confidence 0.25, NMS IoU 0.45 and ByteTrack threshold 0.40. On this CPU, start at 320 for throughput or 480 to retain more input detail. The dashboard keeps 640 as the default for detail. No automatic reduction in image size, frame skipping or model changes. At 320 the 45-second full run averaged 23.94 FPS, but the final dashboard snapshot showed just 13.7 FPS over three seconds and a P95 of 143.8 ms over the latest 60 callbacks. At 480 the first full run reached 22.26 completed FPS, but the next run reached 15.45. These virtual trials did not establish sustained 20 FPS or measure a physical camera. Smaller input can lose distant objects. Detection accuracy needs labeled scenes.

The old browser request favored 960 × 540 at 15 FPS and capped capture at 24. Chrome negotiated 15 on a 30 FPS virtual device. That limited the input, but did not explain 2–5 completed FPS. In the installed Streamlit version, each script or fragment run could force a generation-2 garbage collection. At 640, measured collection P95 was 405.48 ms and the maximum was 462.57 ms. Median chart refresh took 377.7 ms, metrics 6.52 ms and registry work 0.18 ms. These timings overlap other work. A long wall-clock model call can include pauses and CPU scheduling.

Changing only `runner.postScriptGC` to false, still requesting 15 FPS, gave the following results. Ordinary Python garbage collection stays enabled. The measured GC P95 fell to 0.01 ms at 640. More resident memory was observed with the new setting. These short trials cannot establish long-term memory stability.

| Size | Completed | Incoming FPS | Completed FPS | Dropped | Callback mean / median / P95 (ms) | Peak sampled RSS (MiB) |
|---|---:|---:|---:|---:|---|---:|
| 640 | 160 | 14.99 | 10.85 | 61 | 91.11 / 77.95 / 121.23 | 626 |
| 320 | 200 | 14.61 | 13.41 | 18 | 43.24 / 40.64 / 56.65 | 635 |

## Browser measurements

Windows, AMD Ryzen 9 6900HS (8 cores, 16 logical CPUs), 16 GB RAM. Python 3.14.2, CPU PyTorch 2.15, Ultralytics 8.4.236, OpenCV 5.1, PyAV 19.1, Streamlit 1.68 and streamlit-webrtc 0.79.1. All tests used local weights. Windows reported no camera or imaging device during this earlier audit. The earlier user measurement of 15.1 incoming and 2.8 processing FPS and the [later physical laptop webcam check](performance.md#physical-laptop-webcam-validation) are separate from the controlled virtual trials below.

Headless Chrome used a file-backed 640 × 480, 30 FPS virtual camera on localhost with VP8 in both directions. The 96-frame loop moves the packaged bus photo horizontally on a black background. Chrome track settings, outbound video and the returned video were checked. Rate columns use worker counters divided by elapsed wall time after 10 completed predictions. Preview frames during startup are excluded. Configured skips were zero in every measured row. RSS covers the sampled server process only, excluding Chrome. Both latency columns give **mean / median / P95 in milliseconds**.

| Run | Size | Completed | Incoming FPS | Completed FPS | Dropped | YOLO call | Callback | RSS MiB |
|---|---:|---:|---:|---:|---:|---|---|---:|
| Before, full | 320 | 60 | 15.05 | 4.73 | 131 | 139.51 / 40.26 / 756.45 | 151.07 / 45.84 / 764.89 | 530 |
| Before, full | 480 | 30 | 14.92 | 2.87 | 126 | 311.27 / 63.50 / 1490.73 | 330.50 / 67.98 / 1531.14 | 549 |
| Before, full | 640 | 30 | 13.54 | 1.96 | 177 | 444.02 / 83.89 / 2203.56 | 450.85 / 90.41 / 2212.55 | 538 |
| After, core | 320 | 299 | 29.33 | 16.58 | 230 | 53.65 / 45.96 / 100.99 | 58.48 / 50.94 / 106.32 | 485 |
| After, core | 480 | 370 | 29.98 | 20.51 | 171 | 44.87 / 40.94 / 72.86 | 48.22 / 44.10 / 76.89 | 505 |
| After, core | 640 | 103 | 26.37 | 5.72 | 372 | 169.07 / 86.73 / 452.00 | 174.20 / 92.28 / 456.78 | 577 |
| After, full | 320 | 374 | 30.06 | 20.74 | 168 | 43.00 / 41.23 / 68.08 | 47.28 / 45.52 / 72.90 | 628 |
| After, full | 480 | 401 | 29.98 | 22.26 | 139 | 40.48 / 38.21 / 53.56 | 44.36 / 42.02 / 57.52 | 624 |
| After, full | 640 | 214 | 30.08 | 11.86 | 329 | 77.69 / 70.87 / 103.98 | 83.75 / 77.14 / 110.99 | 624 |
| Repeat, full | 480 | 279 | 29.85 | 15.45 | 260 | 59.13 / 57.19 / 96.10 | 64.13 / 62.79 / 104.56 | 598.7 |
| 45 s, full | 320 | 1078 | 29.91 | 23.94 | 269 | 35.99 / 28.96 / 65.16 | 40.15 / 32.72 / 69.97 | 581.6 |
| 45 s, full | 480 | 881 | 30.04 | 19.56 | 472 | 46.43 / 40.05 / 65.27 | 50.48 / 43.85 / 70.65 | 595.8 |
| 45 s, full | 640 | 787 | 30.02 | 17.48 | 564 | 52.81 / 48.33 / 71.47 | 56.71 / 51.96 / 77.13 | 622.5 |

Baseline probes logged groups of ten completions, so the last complete samples span 12.69, 10.46 and 15.28 seconds at 320, 480 and 640 respectively. The first optimized matrix and first repeat spanned about 18 seconds per configuration. The repeat selected 480 via the actual browser control. Initial trials used timing probes in an isolated test server. The repeats and the 45-second comparison used the standalone profiler below, with a fresh browser profile per trial. In ascending size order, the longer trials accounted for 1,347, 1,353 and 1,351 arrivals. Warm-up previews (209, 287 and 209) were outside those intervals.

Core includes WebRTC, tracking, boxes and registry counters. The pre-redesign version also included the sidebar. It excludes thumbnail creation and the live metrics, gallery, chart and log fragments. Full enables all of them. The last decoded frame in core 480 was 480 × 360 due to WebRTC adaptation. Other initial cases ended at 640 × 480. Runs were sequential under variable load, with a stall over two seconds in core 640. Differences across runs cannot isolate the marginal cost of the UI. Batches crossing a sample boundary can produce a rate just above 30. No extra camera frames are synthesized.

## Pipeline audit

Medians from the 45-second full 480 run. Stage timings use monotonic performance clocks and Ultralytics speed instrumentation. Medians need not add up. Transport, browser rendering and time spent waiting for the next batch are outside the callback.

| Stage | Measurement and action |
|---|---|
| Capture and delivery | Request ideal 640 × 480 and 30 FPS, max 30, no required minimum. Worker received 30.04 FPS, about 33.3 ms per frame. Batch interval divided by batch size is an estimate. |
| VP8 decode | 1.34 ms on the codec path. |
| PyAV to BGR | 0.24 ms. No additional OpenCV color round trip. |
| Resize | Below 0.01 ms at this resolution. The output guard only scales frames over 1280 on the long side. |
| YOLO | 0.99 ms preprocessing, 37.02 ms forward, 1.21 ms postprocessing. The whole predict call includes additional overhead. Reuse the loaded model and configured predictor. Warm up on a black 640 × 480 frame without advancing the tracker. |
| ByteTrack | 1.63 ms. Preserve both association passes, including low scores that pass the detector cutoff. Keep a 30-update buffer for lost tracks and update even on empty detections. |
| Annotation | 0.72 ms. Draw from the same frame, copy only when drawing boxes and preserve the frame timestamp. |
| Gallery | 0.04 ms. Check 12 × 12 pixel signatures per track about once per second. Encode changed thumbnails only, max side 160 and JPEG quality 80. Up to 24 cards, independent of raw analytics. |
| Registry and analytics | Registry work around 0.06 ms excluding gallery. History transfer 0.98 ms per refresh. Keep bounded timelines and events. |
| PyAV output and VP8 | 0.25 ms for output frame creation and 5.31 ms for VP8 encoding on a separate path. |
| Streamlit | 7.14 ms per metrics refresh, 39.38 ms per chart and log refresh. A cold chart refresh reached 821.13 ms at 640. Cache figures per session, update cards and metrics every second, sidebar every two seconds, charts and events every five. Browser CSS scales the displayed video independently of YOLO input. |


## Offline CPU measurements

Each cell shows **FPS and mean / median / P95 in ms** for a cumulative workload. One fresh process per size, moving 640 × 480 BGR input, 10 warm-up and 60 measured calls per workload in rotating order. Throughput is the number of completions divided by the sum of timed intervals. There is no camera rate, dropping, configured skipping, UI or codec workload. Memory is the maximum sampled process RSS across workloads. The historical offline test in the README used a different input and callback.

| Size | YOLO | YOLO + ByteTrack | YOLO + ByteTrack + boxes | MiB |
|---|---|---|---|---:|
| 320 | 25.16 · 39.74 / 37.94 / 47.89 | 23.36 · 42.81 / 40.24 / 55.69 | 23.31 · 42.90 / 40.97 / 52.97 | 447 |
| 480 | 9.04 · 110.66 / 56.30 / 64.61 | 16.13 · 62.00 / 58.23 / 71.05 | 16.49 · 60.64 / 59.25 / 67.34 | 456.5 |
| 640 | 13.95 · 71.68 / 69.45 / 113.36 | 14.08 · 71.03 / 72.38 / 92.38 | 13.21 · 75.69 / 73.31 / 138.44 | 468.6 |
| 960 | 7.30 · 136.93 / 134.75 / 143.89 | 7.15 · 139.92 / 137.78 / 162.17 | 7.04 · 142.03 / 138.48 / 164.43 | 468.8 |

The 480 YOLO mean includes a long stall beyond P95. Each column runs separate predictions. Variation between calls can outweigh association or drawing time. A faster combined column does not show that tracking accelerates inference.

### Thread and model checks

Fixed 640 × 480 bus scene, same process and model, four warm-ups followed by 30 predictions per size and setting. Median predict time in ms, in trial order.

| Torch intra-op / OpenCV | 480 | 640 |
|---|---:|---:|
| 8 / 1 initial | 53.5 | 71.5 |
| 2 / 1 | 84.1 | 121.8 |
| 4 / 1 | 69.2 | 94.0 |
| 6 / 1 | 59.8 | 78.9 |
| 8 / 1 repeat | 37.0 | 47.7 |
| 4 / 4 | 80.2 | 105.0 |
| 4 / 1 repeat | 72.9 | 103.2 |

Kept the runtime defaults. Torch used 8 intra-op and 8 inter-op threads. OpenCV reported 16 before loading Ultralytics and 1 afterward. A separate paired test alternating default and channels-last model weights showed medians of 24.29 vs 24.25, 43.16 vs 43.10 and 67.57 vs 67.09 ms at 320, 480 and 640. This small difference did not justify a layout change. The predictor already ran under Torch inference mode with FP32 inputs. No FP16, downloads, fine-tuning or dependency changes.

## Counting and tracking

- Incoming FPS counts frames delivered to the processor, including older frames in a batch. Processing FPS counts completed predictions. Both dashboard rates use elapsed monotonic time over the latest three seconds. Benchmark rates cover the entire trial. Neither uses the reciprocal of a single inference time.
- Received = processed + dropped + configured skips + warm-up previews + in-flight frames within a session. Every batch discards all but its latest frame. Failed callbacks count as drops. Network loss before the worker is unknown. Skip N passes through the next N selected frames with an explicit label after a prediction, without running the tracker or drawing old boxes. Warm-up is separate.
- The app keeps no FIFO for old work. The installed async WebRTC component can temporarily queue frames during a stall and hold the entire previous annotated image between completions. The dashboard warns about this. Repeated output is never counted as new inference. This strategy cannot guarantee a hard bound on upstream buffering.
- The old 156.8 ms average covered historical model calls while 68.8 ms was one recent callback. The UI now shows mean, median and P95 for both on the same last 60 completed predictions. P95 requires at least 20. The latest individual callback is labeled separately. The standalone profiler times the outer callback through its return.
- Each stream owns its tracker and clears tracking state on reset or stop. The bus retained one ID per initial trial. In the 45-second 320 run four confirmed IDs were reported at the end. In the longer 480 test the bus was still #1, but person IDs changed and the dashboard recorded 42 distinct tracks by the last snapshot. The 640 snapshot reported 35 tracks. Distinct IDs can overcount people when detections disappear or change. This scene has no labeled identities for measuring IDF1 or general tracking accuracy.


## Reproduction

Restart Streamlit from the repository root to load `.streamlit/config.toml`. Use the existing virtual environment with local `models/yolo11n.pt` and the Ultralytics sample image. Run the following PowerShell commands separately.

```powershell
foreach ($size in 320,480,640,960) {
    .\.venv\Scripts\python.exe -m tools.benchmark_live $size --stages
}
.\.venv\Scripts\python.exe -m streamlit run tools/benchmark_webrtc.py --server.address 127.0.0.1 -- --seconds 45
```

Open Live Webcam Detection, set the size before starting, keep skip 0 and allow the intended camera. Use a dedicated single-user process for this profiler, which instruments the installed VP8 codec and dashboard in memory. Wait for the terminal line beginning with `VISIONX_BENCH`, then stop. Repeat for each size. Append `--core` after the duration and restart the profiler to disable the gallery and dashboard fragments. Codec timings apply only to negotiated VP8. For a physical device, record the browser camera settings, decoded size and machine load separately.

To recreate the virtual input, use a fresh Chrome test profile with `--use-fake-device-for-media-stream` and `--use-file-for-fake-video-capture=<absolute path to sample.y4m>`. Generate that local test file once using the following Python code in the repository root. It refuses to overwrite an existing file.

```python
from pathlib import Path
import cv2
import numpy as np
import ultralytics

photo = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
patch = cv2.resize(cv2.imread(str(photo)), (360, 480))
with open("sample.y4m", "xb") as stream:
    stream.write(b"YUV4MPEG2 W640 H480 F30:1 Ip A1:1 C420jpeg\n")
    for i in range(96):
        frame = np.zeros((480, 640, 3), np.uint8)
        x = int(140 + 55 * np.sin(i * np.pi / 48))
        frame[:, x:x + 360] = patch
        stream.write(b"FRAME\n")
        stream.write(cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).tobytes())
```

For normal use, run `.\.venv\Scripts\python.exe -m streamlit run app/main.py`. The standard dashboard does not load the profiler.
