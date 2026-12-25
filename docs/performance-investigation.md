# WebRTC performance investigation

**Finding.** The first two AC rounds matched or exceeded the historical reference at all three sizes with the current dashboard. Across all three AC rounds, throughput reached 26.03, 24.54 and 18.44 FPS at 320, 480 and 640. The third round was slower, especially at 320 and 640. The evidence points to CPU operating conditions and scheduling during prediction. No change in the live application was needed to reproduce reference speeds.

## Evidence and scope

See [run counters](webrtc-trials.csv) and [stage profiles](webrtc-stages.csv) for the data behind the tables. For historical rows, blank fields indicate metrics absent from those logs.

The two original series have six surviving profiler records. Matching the counts, duration and FPS to the [published measurements](performance.md) identified all six. Their virtual camera files have the same SHA-256 digest, `fb1f12d355b6250748bcb7bfadb992ba0f143c5e7fe522f28c91aee58e67d184`. The earlier profiler recorded the last decoded dimensions only. It cannot exclude adaptation within those runs.

The reference server logs ended at 01:01:46, 01:02:51 and 01:03:57 local time on 25 December 2026. Cleanup logs ended at 13:03:19, 13:04:32 and 13:06:00. The Windows Kernel-Power event 105 history shows AC online at 13:48:05 the preceding day and offline at 01:44:49 and 11:23:19 on the test day. This is consistent with AC during the reference series and battery during cleanup. Historical runs have no direct CPU load, power or temperature samples. The logs alone cannot establish causation.

### Where the extra callback time went

Increases in **arithmetic means** in milliseconds, cleanup minus reference. The model's forward pass is contained within the prediction call. The last column divides the increase in prediction time by the increase in total callback time.

| Size | Callback | Predict | Forward pass | ByteTrack | Drawing | Crop work | Predict share of increase |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 | 11.07 | 10.39 | 9.77 | 0.36 | 0.22 | 0.04 | 93.9% |
| 480 | 16.04 | 14.60 | 13.65 | 0.63 | 0.26 | 0.16 | 91.0% |
| 640 | 19.76 | 18.21 | 17.54 | 0.69 | 0.25 | 0.32 | 92.2% |

Mean callback time rose from 28.25 to 39.32 ms at 320, 39.79 to 55.83 ms at 480 and 50.09 to 69.85 ms at 640. The forward pass alone accounts for 85–89% of each increase. VP8 encoding, association and metrics updates also slowed. Time measured inside prediction can include OS scheduling delays and concurrent work. It does not identify the model code as the cause.

### Source comparison

Git HEAD `3b2470d` predates the browser dashboard. Local branches, reflogs and the stash contain no complete pre-cleanup WebRTC revision. The Git diff therefore includes earlier feature work. For additional evidence, cached local CPython 3.14 code objects were compared to freshly compiled source, including nested functions, constants, instructions and names, ignoring source location metadata. Those caches are partial snapshots, with source timestamps preceding the original run. No cache or model file is included here.

| Area | Finding |
|---|---|
| `src/detector.py`, `app/components/webrtc_processor.py` | Matching cached execution paths for prediction, locking, warm-up, latest-frame selection, PyAV conversion, skip logic and callback timing. The configured predictor, image size and prediction lock already existed before cleanup. |
| `app/components/tracker.py` | ByteTrack association, per-stream predictor selection, registry updates and thumbnail caching matched. Label placement moved from the live drawing loop into a shared function. |
| `app/components/live_dashboard.py` | The legend margin is configured when cached figures are built. The 1 s and 5 s refresh paths are retained. |
| `src/capture.py` | Reads OpenCV FPS once when opening a video file, inspecting its metadata or opening the opt-in host camera. Callers are `src/video_processor.py`, `app/components/security.py` and `src/webcam.py`. The browser path uses PyAV frames, worker counters and monotonic elapsed time. It never calls this helper. |
| State, contracts and other pages | History transfer, validation functions, control rendering and analytics matched the relevant caches. The Git diff includes track IDs added earlier. Upload decoding, spreadsheet exports, error reporting and file processing stay outside the browser worker. Page caches were incomplete. |
| Config and dependencies | Forced post-script collection stays disabled. The model, thresholds, native thread settings and installed packages were left in place. The normal application does not import the profiler. |

## Controlled repeats

Run [the existing WebRTC profiler](live-performance.md#reproduction) in full mode. Use a fresh local server and Chrome profile per trial with the active tab in a 1280 × 1400 headless viewport, the same 96-frame 640 × 480 Y4M loop, 30 FPS, VP8, CPU YOLO11n FP32, confidence 0.25, NMS IoU 0.45, ByteTrack 0.40, skip 0, cards, activity log and charts enabled. Use the following command from the repository root.

```shell
python -m streamlit run tools/benchmark_webrtc.py --server.address 127.0.0.1 --server.fileWatcherType none -- --seconds 45
```

A blank warm-up is followed by ten completed predictions outside the measurement window. Counters then run through the first completion at or after 45 seconds. Sizes rotate through all three positions. Record the `VISIONX_BENCH` JSON before stopping the stream. Verify that the callback sample count equals completions, and that arrivals equal completions plus drops with no configured skips. The CPU, codec and UI timers overlap. No CPU-intensive parallel test suite was run alongside the repeats. The first round also included light system and repository checks. The benchmark measures server throughput, excluding browser display delay. The host was a Ryzen 9 6900HS with 8 cores, 16 logical CPUs and 16 GB RAM on Windows. See [tested package versions](development.md#environment).

The diagnostic additions in `tools/benchmark_webrtc.py` measure grid rendering, the Plotly section, server CPU time and processed frame dimensions. They query thread counts after timing. The external driver also sampled system load, power source and OS frequency estimates approximately once a second. Those external fields are absent from the standalone server JSON.

### First series (A)

| Run | Size | Seconds | In FPS | Processing FPS | Received / processed / dropped | Mean ms | Median ms | P95 ms | RSS MiB |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| A1 | 320 | 45.024 | 29.96 | 20.01 | 1349 / 901 / 448 | 48.90 | 41.21 | 89.99 | 588.1 |
| A1 | 480 | 45.03 | 30.00 | 16.01 | 1351 / 721 / 630 | 61.88 | 56.75 | 88.80 | 598.1 |
| A1 | 640 | 45.017 | 30.06 | 10.91 | 1353 / 491 / 862 | 91.09 | 80.28 | 158.73 | 624.0 |
| A2 | 480 | 45.005 | 30.02 | 18.11 | 1351 / 815 / 536 | 54.65 | 52.18 | 69.18 | 596.9 |
| A2 | 640 | 45.025 | 30.01 | 14.88 | 1351 / 670 / 681 | 66.63 | 64.39 | 77.71 | 616.0 |
| A2 | 320 | 45.03 | 30.00 | 25.14 | 1351 / 1132 / 219 | 39.10 | 37.54 | 48.43 | 587.0 |
| A3 | 640 | 45.02 | 30.01 | 15.08 | 1351 / 679 / 672 | 65.77 | 63.00 | 78.30 | 622.1 |
| A3 | 320 | 45.041 | 29.99 | 25.60 | 1351 / 1153 / 198 | 38.35 | 36.85 | 48.91 | 586.5 |
| A3 | 480 | 45.016 | 30.01 | 18.35 | 1351 / 826 / 525 | 53.92 | 44.17 | 97.80 | 601.4 |

All durations are server callback timings in milliseconds. RSS is the maximum sampled Python server resident set. Windows recorded AC online at 14:15:14 during **round A3 at 480**. The independent driver also sampled both power states in that window. This window is retained here but excluded from the battery and AC aggregates. Before round 2 at 640, one launch produced no profiler result and showed zero frames at timeout. It never qualified as a timed window. The driver waited for controls to settle and confirmed that cards appeared on the retry. No completed run was discarded.

### Second series on AC (B)

| Run | Size | Seconds | In FPS | Processing FPS | Received / processed / dropped | Mean ms | Median ms | P95 ms | RSS MiB |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| B1 | 320 | 45.03 | 30.00 | 29.58 | 1351 / 1332 / 19 | 27.53 | 26.27 | 37.44 | 580.0 |
| B1 | 480 | 45.028 | 29.98 | 25.05 | 1350 / 1128 / 222 | 39.32 | 38.12 | 49.61 | 596.4 |
| B1 | 640 | 45.006 | 30.00 | 20.31 | 1350 / 914 / 436 | 48.80 | 47.35 | 58.03 | 620.5 |
| B2 | 480 | 45.014 | 29.99 | 24.86 | 1350 / 1119 / 231 | 39.66 | 38.35 | 48.76 | 596.6 |
| B2 | 640 | 45.039 | 30.00 | 19.83 | 1351 / 893 / 458 | 50.00 | 48.24 | 59.05 | 618.5 |
| B2 | 320 | 45.016 | 30.01 | 29.61 | 1351 / 1333 / 18 | 27.11 | 26.03 | 36.24 | 580.8 |
| B3 | 640 | 45.074 | 29.95 | 15.20 | 1350 / 685 / 665 | 65.31 | 51.48 | 117.50 | 623.2 |
| B3 | 320 | 45.012 | 29.99 | 18.91 | 1350 / 851 / 499 | 52.25 | 48.65 | 67.94 | 582.2 |
| B3 | 480 | 45.018 | 30.01 | 23.70 | 1351 / 1067 / 284 | 41.66 | 39.48 | 54.74 | 597.0 |

### Combined rates by power source

| Size | Reference FPS | Cleanup FPS | Battery runs | Battery FPS | AC FPS | AC vs reference | AC vs battery | Battery drop | AC drop |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 | 29.54 | 24.94 | 3 | 23.58 | 26.03 | -11.9% | 10.4% | 21.4% | 13.2% |
| 480 | 24.75 | 17.74 | 2 | 17.06 | 24.54 | -0.9% | 43.8% | 43.2% | 18.2% |
| 640 | 19.78 | 14.20 | 3 | 13.62 | 18.44 | -6.8% | 35.4% | 54.6% | 38.5% |

The original reference and cleanup rows each came from one run. AC results use three fresh trials per size. Combined FPS divides summed completions by summed elapsed time. Drop rates divide summed drops by summed arrivals. The tables above retain the individual percentiles.

| Size | Battery callback ms | AC callback ms | Battery predict ms | AC predict ms | Battery forward ms | AC forward ms | AC in FPS | AC peak MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 | 41.60 | 33.35 | 37.31 | 29.77 | 34.30 | 27.27 | 30.00 | 582.2 |
| 480 | 58.04 | 40.19 | 53.18 | 36.63 | 49.48 | 33.80 | 29.99 | 597.0 |
| 640 | 72.84 | 53.77 | 67.98 | 50.06 | 64.32 | 47.44 | 29.98 | 623.2 |

The mean durations above weight each trial by completed frames using the profiler's rounded stage means. This is a sequential comparison. Power, system load, clock speed and temperature were not independently randomized. The battery group includes the higher system load in the first round. Use the individual trials to assess that variation.

### Power, load and media adaptation

| Run | Size | Power | Battery % | System CPU % | Server CPU % | Median MHz | Processed dimensions × count | Last return width |
|---:|---:|---|---|---:|---:|---:|---|---:|
| A1 | 320 | Battery | 43–43 | 86.08 | 44.58 | 2498 | 640x480 × 901 | 640 |
| A1 | 480 | Battery | 42–42 | 79.75 | 48.11 | 2498 | 480x360 × 459, 640x480 × 262 | 640 |
| A1 | 640 | Battery | 41–41 | 90.39 | 45.45 | 2498 | 640x480 × 491 | 640 |
| A2 | 480 | Battery | 41–40 | 66.16 | 51.02 | 2498 | 640x480 × 815 | 640 |
| A2 | 640 | Battery | 39–39 | 63.76 | 51.21 | 2498 | 480x360 × 408, 640x480 × 262 | 640 |
| A2 | 320 | Battery | 38–38 | 63.00 | 51.38 | 2498 | 640x480 × 1132 | 640 |
| A3 | 640 | Battery | 38–37 | 64.90 | 51.51 | 2498 | 640x480 × 679 | 640 |
| A3 | 320 | Battery | 37–37 | 63.35 | 51.39 | 2498 | 640x480 × 1153 | 640 |
| A3 | 480 | Battery/AC | 37–37 | 76.68 | 46.19 | 3301 | 640x480 × 826 | 640 |
| B1 | 320 | AC | 37–38 | 61.98 | 49.52 | 3301 | 640x480 × 1332 | 640 |
| B1 | 480 | AC | 39–39 | 61.73 | 50.78 | 3301 | 640x480 × 1128 | 640 |
| B1 | 640 | AC | 40–40 | 62.90 | 51.34 | 3301 | 640x480 × 914 | 640 |
| B2 | 480 | AC | 41–42 | 63.54 | 50.72 | 3301 | 640x480 × 1119 | 640 |
| B2 | 640 | AC | 42–43 | 65.10 | 50.98 | 3301 | 640x480 × 893 | 640 |
| B2 | 320 | AC | 43–44 | 60.77 | 49.42 | 3301 | 640x480 × 1333 | 640 |
| B3 | 640 | AC | 44–45 | 76.37 | 48.34 | 3301 | 640x480 × 685 | 640 |
| B3 | 320 | AC | 45–46 | 79.24 | 49.31 | 2022 | 640x480 × 851 | 640 |
| B3 | 480 | AC | 46–47 | 68.94 | 50.32 | 3301 | 640x480 × 1067 | 640 |

Server CPU is user plus kernel time divided by 16 logical CPUs and elapsed time. System load includes the server, Chrome and other activity. OS frequency readings are approximate and do not measure per-core boost or throttling. Windows Balanced reported maximum processor state 100% and boost mode disabled on both sources, with energy preference 25 on AC and 60 on battery. No power settings were changed.

The camera file and requested input were fixed. WebRTC adapted decoded dimensions during 2 out of 18 completed trials. This can affect image detail and the cost of conversion or drawing. The YOLO input setting remained fixed within each trial. The final return width is a browser sample and does not describe the whole stream.

### Stage medians in milliseconds

| Run | Size | Predict | Forward | Track | Draw | Crops | VP8 decode | VP8 encode | Grid UI | Metrics UI | Plotly | History UI |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 320 | 36.91 | 33.94 | 1.60 | 0.98 | 0.04 | 1.52 | 6.91 | 0.92 | 8.48 | 33.36 | 55.06 |
| A1 | 480 | 52.01 | 48.65 | 1.98 | 0.82 | 0.05 | 1.38 | 5.50 | 1.19 | 8.62 | 25.82 | 39.96 |
| A1 | 640 | 74.27 | 70.70 | 2.09 | 1.07 | 0.05 | 1.78 | 5.83 | 1.22 | 9.55 | 32.22 | 51.72 |
| A2 | 480 | 47.52 | 43.92 | 1.74 | 0.92 | 0.04 | 1.51 | 6.92 | 1.07 | 8.08 | 25.15 | 38.27 |
| A2 | 640 | 60.26 | 56.68 | 1.70 | 0.75 | 0.04 | 1.31 | 5.07 | 1.04 | 7.89 | 25.50 | 38.04 |
| A2 | 320 | 33.43 | 30.71 | 1.46 | 0.81 | 0.03 | 1.60 | 7.14 | 0.82 | 7.47 | 25.12 | 36.19 |
| A3 | 640 | 58.42 | 55.42 | 1.75 | 0.91 | 0.04 | 1.41 | 6.13 | 1.12 | 8.10 | 25.59 | 37.08 |
| A3 | 320 | 32.97 | 30.35 | 1.44 | 0.82 | 0.03 | 1.38 | 6.85 | 0.88 | 7.79 | 24.88 | 36.81 |
| A3 | 480 | 40.33 | 37.30 | 1.51 | 0.81 | 0.04 | 1.42 | 5.66 | 0.93 | 7.53 | 25.58 | 46.29 |
| B1 | 320 | 23.26 | 21.25 | 1.14 | 0.65 | 0.03 | 1.11 | 5.42 | 0.63 | 6.03 | 17.62 | 29.51 |
| B1 | 480 | 34.60 | 32.01 | 1.29 | 0.71 | 0.03 | 1.21 | 5.04 | 0.86 | 6.60 | 18.95 | 30.91 |
| B1 | 640 | 43.91 | 41.52 | 1.33 | 0.71 | 0.03 | 1.12 | 5.17 | 0.83 | 6.33 | 18.61 | 29.57 |
| B2 | 480 | 34.81 | 32.13 | 1.28 | 0.72 | 0.03 | 1.22 | 5.18 | 0.88 | 6.72 | 20.20 | 33.37 |
| B2 | 640 | 44.83 | 42.44 | 1.36 | 0.72 | 0.04 | 1.33 | 5.03 | 0.89 | 6.38 | 18.45 | 30.74 |
| B2 | 320 | 23.14 | 21.11 | 1.12 | 0.64 | 0.03 | 1.19 | 5.47 | 0.60 | 5.84 | 17.41 | 27.20 |
| B3 | 640 | 47.69 | 44.96 | 1.49 | 0.78 | 0.04 | 1.48 | 5.27 | 0.90 | 7.42 | 25.44 | 38.45 |
| B3 | 320 | 43.35 | 39.84 | 1.90 | 1.06 | 0.04 | 1.84 | 8.34 | 1.01 | 9.34 | 31.50 | 48.81 |
| B3 | 480 | 35.96 | 33.27 | 1.31 | 0.72 | 0.04 | 1.20 | 5.28 | 0.85 | 6.22 | 18.59 | 29.80 |

Prediction took 88.7–93.7% of mean callback wall time. Track includes box association. Draw uses OpenCV. Crops include the thumbnail cache check. Grid UI is nested within metrics UI and Plotly within history UI. UI samples are per refresh. Metrics ran 45 times per trial and the history fragment ran 9 or 10 times. Plotly includes server rendering and serialization. With so few samples, chart P95 is sensitive to startup. See [all stage measurements](webrtc-stages.csv) for count, mean, median and P95, including PyAV conversions, resizing, preprocessing, postprocessing and registry work.

## Isolated checks

### Before and after label placement

An isolated Python process reused the earlier cached live drawing function with the current OpenCV runtime and palette. Both functions received the same 96 frames and the same real YOLO11n and ByteTrack outputs at size 480. All 96 outputs were pixel-identical. Each round timed 288 pairs, alternating order. No model calls were inside the drawing timers.

| Round | Previous median ms | Current median ms | Median paired change ms | Previous P95 ms | Current P95 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.4315 | 0.4337 | +0.0035 | 0.8727 | 0.7834 |
| 2 | 0.4073 | 0.4082 | +0.0008 | 0.8395 | 0.7284 |
| 3 | 0.3835 | 0.3840 | +0.0023 | 0.6772 | 0.7127 |

The placement helper cannot explain an 11–20 ms change in the mean callback on this sample. Denser scenes may have different overlap costs.

### CPU threads

Every completed browser trial reported PyTorch 8 intra-op and 8 inter-op threads, with one OpenCV thread after model loading. A separate preflight observed OpenCV 16 before Ultralytics initialization and 1 after it. A standalone process importing Ultralytics before PyTorch initially reported 1 intra-op thread. Import order and initialization matter when interpreting standalone thread counts. The timed browser data use the actual worker settings.

A separate AC-only diagnostic varied **intra-op threads only in an isolated process**. Each setting used ten warm-ups followed by the same 30 predictions at 480. This short test excludes transport, tracking and UI. The following numbers are median prediction milliseconds. The trial orders were 8/6/4/10, 6/10/8/4 and 4/8/10/6.

| Threads | Round 1 | Round 2 | Round 3 |
|---:|---:|---:|---:|
| 4 | 39.26 | 40.80 | 42.09 |
| 6 | 37.72 | 34.37 | 37.42 |
| 8 | 36.28 | 31.66 | 33.15 |
| 10 | 30.08 | 30.55 | 31.68 |

Class IDs, integer boxes and scores rounded to four decimals matched across these 30 frames per setting. This is a consistency check on one scene. Ten threads were faster for isolated prediction. There is no corresponding end-to-end or multi-session result to justify changing process-wide thread policy. Extra threads can compete with video encoding and Streamlit.

## Interpretation and action

- **Power and contention.** Compare A2 and B1 at 480. Both kept 640 × 480 throughout. System utilization was 66.16% and 61.73%, median reported frequency 2498 and 3301 MHz, median prediction 47.52 and 34.60 ms, and processing 18.11 and 25.05 FPS. The B1 prediction is close to the original 34.75 ms.
- **Remaining variation.** Even on AC, B3 at 320 fell to 18.91 FPS with 79.24% system CPU and a reported median of 2022 MHz. B2 achieved 29.61 FPS at 60.77% and 3301 MHz. Server utilization stayed near 49% in both trials. At 640, B3 callback P95 rose to 117.50 ms. Temperature and per-core effective clocks were unavailable. These observations do not prove thermal throttling.
- **Transport and UI.** Arrivals stayed near 30 FPS. The latest-frame policy drops backlog when prediction runs late. Neither codec time nor UI time should be added to the callback. Both can contend for CPU. Cached grid updates, ByteTrack and drawing each consumed a small fraction of a typical callback. Chart refreshes can have long tails. No evidence links the one-time legend change to sustained inference delays.
- **Decision.** Keep the current inference and UI settings, including the 640 default, frame skip zero and existing caches. Only the standalone profiler and reporting changed. For the next comparison record power source throughout, keep the same power mode and camera file, and repeat after background activity stabilizes. For a battery-specific target, collect another complete 480 trial on battery. Report all runs and note any change in decoded dimensions.

All camera runs in this investigation used a file-backed virtual device on localhost. These results do not predict physical camera latency, remote network performance, concurrent sessions or detection accuracy. The project owner later [validated the physical laptop webcam](performance.md#physical-laptop-webcam-validation) at 480 px. Its 15.0 incoming and 15.3 processing FPS were rolling dashboard readings. The 23.70–25.05 processing FPS range in B1–B3 at 480 px describes 45-second trials with a 30 FPS virtual source on AC.
