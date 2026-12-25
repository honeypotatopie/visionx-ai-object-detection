# Performance and measurement

See the [three-round regression investigation](performance-investigation.md) for the follow-up study, CPU and power observations, and the per-stage timings. The two series below are the original measurements that prompted the investigation.

## Physical laptop webcam validation

The project owner performed a separate manual check with the laptop's physical camera after the [virtual camera investigation](performance-investigation.md). The browser connected, YOLO11n detected a person, and the preview showed a bounding box, confidence score and ByteTrack ID. Inference size was 480 px, confidence 0.25, NMS IoU 0.45, ByteTrack enabled with threshold 0.40, and frame skip 0.

| Live Webcam reading | Observed value |
|---|---:|
| Incoming FPS | 15.0 |
| Processing FPS | 15.3 |
| Average inference | 40.6 ms |
| P95 inference | 50.5 ms |
| Mean processing latency | 43.0 ms |

The worker counts arrivals and completions at different times. A frame can arrive before the rolling three-second window and finish inside it. This can explain a small difference such as 15.3 versus 15.0. The 15.0 reading describes observed input and does not establish a hardware limit. Inference statistics summarize recent model calls. Processing latency also includes work such as conversion, tracking and drawing. The live P95 above measures inference alone, while the virtual benchmark table below reports callback P95.

When the owner navigated from **Live Webcam** to **Analytics**, capture stopped automatically. **Disconnected** indicated that the live stream had ended. Detection Analytics retained the session history and displayed the following values.

| Detection Analytics reading | Observed value |
|---|---:|
| Frames analyzed | 780 |
| Total detections across frames | 782 |
| Unique classes | 2 |
| Average confidence | 92.5% |
| Average inference time | 44.3 ms |
| Estimated FPS | 22.6 |

Analytics uses the selected history. Its FPS estimate is the reciprocal of mean inference time (`1000 / 44.3 ≈ 22.6` with milliseconds). It excludes camera cadence and other pipeline work. A tracked object can contribute a detection in many frames. Average confidence does not measure accuracy.

The three 480 px virtual trials on AC processed 25.05, 24.86 and 23.70 FPS with about 30 incoming FPS. They used a different source and timing window. The physical readings are a functional observation with no recorded duration. Neither 780 analyzed frames nor a rolling FPS reading establishes 3–5 minutes of stability. The physical observation is separate from the timed trials and their CSV files.

## WebRTC benchmark

The reference and cleanup series used localhost Chrome, YOLO11n FP32 on CPU and the full dashboard. The source was a file-backed virtual camera looping a 96-frame horizontal pan of the Ultralytics bus photo at 640 × 480, 30 FPS. No physical camera was involved. The size column is the YOLO input setting in pixels. The browser viewport and the source resolution are independent of this setting.

Windows, AMD Ryzen 9 6900HS (8 cores, 16 logical processors), 16 GB RAM. See the [environment table](development.md#environment). Each size used a fresh server and browser profile. Confidence was 0.25, NMS IoU 0.45, ByteTrack threshold 0.40 and frame skip 0. Tracking, crops, charts and events were enabled. Measurement started after 10 completed predictions and ran for at least 45 seconds.

| Size | Series | In FPS | Processing FPS | Callback median (ms) | P95 (ms) | Max sampled RSS (MiB) | Completed / dropped |
|---:|---|---:|---:|---:|---:|---:|---:|
| 320 | Reference | 30.00 | 29.54 | 26.91 | 38.70 | 581.8 | 1330 / 21 |
| 320 | Cleanup | 29.98 | 24.94 | 37.33 | 51.26 | 588.7 | 1123 / 227 |
| 480 | Reference | 29.97 | 24.75 | 38.10 | 49.99 | 598.2 | 1114 / 235 |
| 480 | Cleanup | 30.00 | 17.74 | 52.16 | 72.48 | 596.9 | 799 / 552 |
| 640 | Reference | 30.00 | 19.78 | 48.36 | 61.03 | 620.5 | 890 / 460 |
| 640 | Cleanup | 29.93 | 14.20 | 64.94 | 92.63 | 621.3 | 640 / 709 |

The cleanup runs completed **15.6%, 28.3% and 28.2% fewer frames per second** respectively than the [recorded reference](live-performance.md#dashboard-redesign-verification). Each row represents one trial. CPU load, clock speed and thermal state were uncontrolled. The historical reference is a separate run. These data cannot isolate the effect of the code changes or establish sustained performance.

| Cleanup size | Median YOLO call (ms) | Median drawing (ms) | Median metrics update (ms) | Median chart update (ms) |
|---:|---:|---:|---:|---:|
| 320 | 33.45 | 0.84 | 7.77 | 37.03 |
| 480 | 47.55 | 0.92 | 7.83 | 38.86 |
| 640 | 60.39 | 0.93 | 8.06 | 39.10 |

The model call alone exceeded the historical median for the entire callback at each size. Drawing includes boxes and label placement. Each cleanup run recorded 45 metrics updates and 9 chart updates. Stages can overlap and their medians do not sum to a callback median.

## Reading the numbers

- Incoming FPS counts frames reaching the worker. Processing FPS divides completed inference callbacks by elapsed wall time. Backlog and callback errors count as drops. Configured skips and warm-up previews are counted separately. The dashboard displays a rolling three-second rate.
- Callback time includes conversion, prediction, tracking, drawing and registry work. Network transit, queue wait and browser display delay are outside this measurement. The dashboard summarizes the latest 60 calls and needs at least 20 for P95. The table uses the full trial.
- RSS samples cover the Python server only. They exclude Chrome and may miss transient peaks. Use a longer soak test to assess memory growth.
- At 320 the CPU processed the most frames here. Smaller inputs can lose detail. The default is 640. Compare multiple interleaved trials on the target machine with a consistent power profile and workload before drawing conclusions.

## Reproduction

Follow [the browser procedure and sample generator](live-performance.md#reproduction) with local weights. Start a separate instance from the repository root for each size.

```shell
python -m streamlit run tools/benchmark_webrtc.py --server.address 127.0.0.1 -- --seconds 45
```

Set the size before starting the camera, keep the tab visible and wait for the server to print `VISIONX_BENCH`. Stop the camera and check that the stream disconnects. Use the normal application entry point outside profiling. The normal dashboard keeps model warm-up, inference mode, latest-frame selection, cached thumbnails and chart templates, and periodic UI refresh. Streamlit's forced post-script collection is disabled. Python's automatic garbage collector remains enabled.

## Older offline reference

The historical CPU baseline below used a separate process for each size, with 5 warm-up calls and 60 measured frames. To repeat the workload, run `python -m tools.benchmark_live 640` from the repository root and substitute the desired size.

| Size | Median inference | P95 inference | Callback FPS | Max sampled process RSS | Boxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 320 | 22.3 ms | 23.5 ms | 35.49 | 447.9 MiB | 5 |
| 480 | 32.6 ms | 35.3 ms | 25.87 | 456.3 MiB | 4 |
| 640 | 43.2 ms | 45.4 ms | 20.29 | 470.2 MiB | 5 |
| 960 | 82.3 ms | 101.1 ms | 10.97 | 496.1 MiB | 5 |

Inference times measure YOLO calls. Callback FPS includes conversion, tracking, annotation and registry updates on a repeated image. These offline measurements exclude transport, codecs and UI. In a separate localhost Chrome test with a moving 640 × 480 virtual camera, a 640 inference run showed 15.0 incoming and 5.9 processing FPS. The last 60 calls had a 45.9 ms median and 694.5 ms P95. Expect variable latency under load. Smaller inputs can reduce CPU and RAM usage while losing fine detail. Box count alone cannot establish accuracy.
