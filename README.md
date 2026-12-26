# VisionX AI

**Real-Time Object Detection & Analytics Platform**

[Live App](https://visionx-ai.streamlit.app/) · [Installation](#installation) · [Screenshots](#application-screenshots) · [Benchmark](#performance-benchmark) · [Demo guide](docs/demo.md) · [License](#license-and-acknowledgments)

## Project Overview

VisionX AI is a Streamlit application for inspecting what an object detector sees in an image, a video clip or a live browser stream. It runs YOLO11n on the Python server, tracks objects across live frames with ByteTrack and lets you compare results across the current session.

## Key Features

- Compare an image with its annotated output and download PNG and JSON results.
- Sample frames from a video, preview the result and export an annotated clip and detections.
- Stream browser video over WebRTC or capture a single snapshot.
- Inspect active and recently lost tracks, class counts, confidence scores and the activity log.
- Filter session results by source, class and confidence, then export CSV or JSON.

## Application Screenshots

These screenshots show VisionX AI running locally with YOLO11n. Counts and timings reflect the moment of capture. The live dashboard updates separately from the video. For measured performance, see the [virtual camera trials and physical webcam observations](#performance-benchmark).

### Live webcam

![Live webcam tracking a person and a phone with ByteTrack IDs, confidence scores and matching object cards](assets/screenshots/live-webcam.png)

### Home dashboard

![Session totals, detections by class and recent activity](assets/screenshots/home.png)

### Image detection

![London street scene beside the annotated result showing a clock, a person, a backpack and cars](assets/screenshots/image-detection.png)

### Video detection

![Video processing in progress with bounding boxes and confidence scores for a cyclist, a bicycle and cars](assets/screenshots/video-detection.png)

### Detected objects table

![Five image detections with class names, confidence scores and bounding box coordinates](assets/screenshots/detected-objects.png)

<details>
<summary>Live analytics charts</summary>

![Webcam activity log and charts for class counts, confidence, detections, incoming and processing FPS, and latency](assets/screenshots/live-analytics.png)

</details>

## Technology Stack

| Layer | Tools |
|---|---|
| Detection and tracking | Python, Ultralytics YOLO11n, PyTorch, ByteTrack, lap |
| Image and video processing | OpenCV, Pillow, NumPy, PyAV |
| Browser and dashboard | Streamlit, streamlit-webrtc, aiortc |
| Analytics | pandas, Plotly |
| Verification | pytest, Streamlit AppTest, psutil |

## System Architecture

Streamlit pages delegate media processing to `src/`. A validated `DetectionResult` carries boxes, classes, confidence scores, timing and source information into session history. Uploads share a cached model guarded by a prediction lock. Each live stream owns a separate predictor and tracking state. See the [architecture diagram and data contracts](docs/architecture.md).

## Object Detection Pipeline

1. Validate the upload and decode the image or sample video frames at the chosen stride.
2. Pass BGR pixels to the detector. Ultralytics resizes and pads the input, normalizes it and runs YOLO11n.
3. Apply the confidence cutoff and non-maximum suppression. Map boxes back to the supplied frame and clamp coordinates to its bounds.
4. Draw labels, save the result in session memory and prepare exports.

## Real-Time Webcam Pipeline

Open **Live Webcam → Live stream → Start Camera** and grant video access. The browser requests 640 × 480 at 30 FPS where supported. WebRTC carries frames to the Python process. PyAV converts the newest frame in each batch for detection after model warm-up. The worker returns annotated video and publishes measurements to a thread-safe registry.

**Stop Camera** ends the stream and clears the crops. **Reset live session** restarts tracking and counters while preserving saved history. **Reset Session Data** also clears saved results across sources. The live pipeline does not record a video file. See [camera privacy and retention](docs/security.md).

## Object Tracking

ByteTrack associates high-confidence boxes with predicted track positions. Weaker matches can maintain an existing track. A lost track can expire after 30 processed frames. A new stream starts its own ID sequence. Use the source name and track ID together when examining exports. Turning tracking off keeps the boxes and removes ID-based features. See the [tracking experiment](docs/vision-audit.md).

## Live Analytics

The dashboard refreshes metrics and cards every second and updates charts and the activity log every five seconds. These updates consume cached results without running YOLO again.

- **Current** counts boxes in the latest prediction. **Active IDs** counts confirmed tracks in that prediction.
- **Total detections** sums boxes across frames. **Unique tracked IDs** counts track births, which can include the same physical object more than once.
- **Incoming FPS** measures worker arrivals. **Processing FPS** measures completed predictions. Home estimates throughput from model latency alone.
- **Analytics** filters the latest 2,000 retained frame results across sources. CSV contains detection rows and JSON preserves the frame structure.

## Project Structure

| Path | Purpose |
|---|---|
| [app/main.py](app/main.py) | Entry point and navigation |
| [app/pages/](app/pages/) and [app/components/](app/components/) | Pages, settings, upload validation, WebRTC and tracking |
| [src/](src/) | Detection, media processing, contracts and analysis |
| [tests/](tests/) and [pytest.ini](pytest.ini) | Tests and discovery settings |
| [tools/](tools/) | Offline and browser profilers |
| [docs/](docs/) and [assets/screenshots/](assets/screenshots/) | Guides, measurement notes and actual UI captures |
| [models/](models/) | Local weights and setup instructions |
| [.streamlit/](.streamlit/) | Theme and runtime settings |

Local design guidance under `.agents/` is optional. The application runs without the external reference archives.

## Installation

Run from the repository root. The verified environment uses Windows and CPython 3.14.2 with CPU PyTorch. Check [development notes](docs/development.md) for version details and compatibility.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

On macOS or Linux, activate with `source .venv/bin/activate`. Binary package availability depends on your platform.

## Model Weights Setup

For local use, obtain the YOLO11n detection checkpoint separately from [Ultralytics](https://docs.ultralytics.com/models/yolo11/) and follow the [model setup and checksum guide](models/README.md). Local inference reads `models/yolo11n.pt` without requiring cloud credentials or downloading weights. Keep the checkpoint out of Git.

### Hugging Face Private Model Setup

For Streamlit Community Cloud, follow the [private repository and Secrets guide](models/README.md#hugging-face-private-model-setup). The app offers **yolo11n.pt (Hugging Face private)** when the settings match the approved pin. Home checks configuration only. The first inference request or **Load YOLO11n** on Live Webcam retrieves the pinned checkpoint and checks its SHA-256 before loading. The physical webcam results below were recorded locally. Validate cloud inference and WebRTC separately after deployment.

## Running the Application

```shell
python -m streamlit run app/main.py --server.address 127.0.0.1
```

Open the localhost URL printed in the terminal. For a first check, choose **Image**, upload a supported photo and select **Run Detection**. Use **Analytics** to inspect the recorded results.

## Configuration

Use **Settings** on file pages or **Model & Inference** on Live Webcam. Stop the stream before changing weights, enabling or disabling tracking, or changing its threshold.

| Control | Default | Effect |
|---|---:|---|
| Confidence | 0.25 | Minimum detection score |
| NMS IoU | 0.45 | Overlap threshold for suppressing duplicate boxes |
| Inference image size | 640 px | Model input setting, independent of preview width |
| ByteTrack threshold | 0.40 | Score needed to start a new track |
| Frame skip | 0 | Number of worker frames to skip after each prediction |

Local use requires no environment file. For remote cameras use HTTPS and configure `VISIONX_ICE_SERVERS` if needed. The optional host camera requires `VISIONX_ALLOW_HOST_CAMERA=1` and explicit UI confirmation. See [security guidance](docs/security.md) before deployment.

## Running Tests

```shell
python -m pytest -q -ra
```

The suite covers contracts, media processing, analytics, dashboard actions, tracking and WebRTC callbacks. Private Hub tests use simulated downloads and require no credentials. Real inference tests require local weights and the Ultralytics sample photo. Check skip reasons. A separate browser run exercises camera negotiation and the returned video.

## Performance Benchmark

### Controlled virtual camera

Local Chrome virtual camera at 30 FPS on an AMD Ryzen 9 6900HS with 16 GB RAM. Each CPU run used the full dashboard, tracking on and frame skip zero, measured for 45 seconds after 10 completed predictions.

| Input | Reference FPS | Cleanup FPS | Battery FPS | AC power FPS |
|---:|---:|---:|---:|---:|
| 320 px | 29.54 | 24.94 | 23.58 | 26.03 |
| 480 px | 24.75 | 17.74 | 17.06 | 24.54 |
| 640 px | 19.78 | 14.20 | 13.62 | 18.44 |

Reference and cleanup values are [single historical trials](docs/performance.md). The follow-up rates combine three runs per power source and size, except 480 on battery, which has two. One 480 run crossed a power change and is listed separately. The current app reached the reference rates in two AC rounds, then slowed under higher system load. See the [investigation](docs/performance-investigation.md) for all 18 trials, callback latency, drops, memory and limitations.

At 480 px on AC power, the three virtual camera trials processed **23.70 to 25.05 FPS** with about 30 incoming FPS.

### Physical laptop webcam

In a separate manual check reported by the project owner, YOLO11n detected a person and displayed a box, confidence score and ByteTrack ID. At 480 px, the live dashboard showed **15.0 incoming FPS** and **15.3 processing FPS**. These are rolling readings. Inference averaged **40.6 ms** with a **50.5 ms** P95. Mean processing latency was **43.0 ms**.

Opening **Analytics** stopped the camera and preserved session history. **Disconnected** is expected on that page. Analytics estimated **22.6 FPS** from the history's mean inference time of 44.3 ms. This estimate excludes camera timing and other pipeline work and cannot measure streaming throughput. See the [physical webcam readings and metric definitions](docs/performance.md#physical-laptop-webcam-validation).

## Limitations

- This repository has no labeled validation split. Confidence scores and box counts cannot establish accuracy.
- Occlusion, blur and missed detections can break track continuity. Track IDs are temporary.
- Camera performance depends on the source, network and server load. The manual webcam check had no recorded duration and cannot establish sustained throughput.
- Session history is bounded and held in memory. Export results you need to keep.
- [Upload limits](docs/security.md) and available video codecs constrain file processing.

## Future Improvements

- Repeat paired benchmarks on physical cameras, including longer runs to measure memory growth.
- Evaluate per-class detection and tracking quality on labeled clips.
- Extend browser coverage across devices and network conditions.

## License and Acknowledgments

VisionX AI's original software is licensed under the [GNU Affero General Public License, version 3 only](LICENSE). You may redistribute and modify it under those terms. It comes without warranty to the extent permitted by law.

`SPDX-License-Identifier: AGPL-3.0-only`

Third-party dependencies retain their own licenses. Models and trademarks belong to their respective owners. See [third-party notices and asset permissions](ATTRIBUTIONS.md).

VisionX AI integrates Ultralytics YOLO11n and the Ultralytics implementation of ByteTrack. [Ultralytics' AGPL-3.0 terms](https://www.ultralytics.com/license) apply to its software and model. Excluding the checkpoint from Git does not remove obligations for the integrated software.

**Screenshot media — OWNER-CONFIRMED PERMISSION FOR VISIONX AI PORTFOLIO PUBLICATION**

The project owner confirmed permission to publish the London photo, traffic footage and physical webcam capture as shown in the [screenshot gallery](#application-screenshots). This permission covers the public VisionX AI portfolio only. It grants no broader rights to reuse the underlying media.

The inference tests and virtual camera benchmark use `bus.jpg` from the installed Ultralytics package.

VisionX uses Ultralytics YOLO and its ByteTrack integration, OpenCV, PyTorch, Streamlit, streamlit-webrtc, PyAV and Plotly. A Stitch design informed the layout. PaddleDetection was consulted during the vision review and is outside the runtime dependencies.
