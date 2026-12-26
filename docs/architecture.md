# Architecture

VisionX has one Streamlit entry point. Page code decides when to run inference. The vision modules do not import Streamlit. The browser camera follows a different execution path from an uploaded file because its callbacks run on worker threads.

```mermaid
flowchart LR
    UI[Streamlit pages] --> Check[Upload and model checks]
    Check --> Media[ImageProcessor or VideoProcessor]
    Media --> Shared[Cached ObjectDetector]
    Camera[Browser camera] --> RTC[WebRTC and PyAV]
    RTC --> Worker[Latest frame in batch]
    Worker --> Live[Stream-specific inference settings]
    Live -->|Private checkpoint| Shared
    Live --> Track[Optional ByteTrack]
    Track --> Overlay[Draw current boxes]
    Overlay --> RTC
    Track --> Reg[Session registry]
    Reg --> UI
    Reg -->|Drain metadata| Session[Session history]
    Shared -->|DetectionResult| Session
    Session --> Analytics[Pandas and Plotly]
    Analytics --> Export[CSV and JSON]
```

## Boundaries

| Location | Responsibility |
|---|---|
| `app/main.py` | Configure Streamlit, register pages, render navigation and stop live processing when leaving the camera |
| `app/components/controls.py`, `theme.py`, `visionx.css` | Shared settings, visual tokens, reusable views and responsive layout |
| `app/components/security.py` | Validate local model names and uploads, resolve cached models and prepare spreadsheet exports |
| `app/components/cloud_model.py` | Validate Streamlit Secrets, fetch the pinned Hub snapshot on demand and verify its digest |
| `src/contracts.py` | Validate results, source metadata and thresholds, define errors and the detector protocol |
| `src/detector.py` | Lazy local YOLO loading, prediction lock, result extraction and coordinate bounds |
| `src/image_processor.py`, `video_processor.py`, `webcam.py`, `capture.py` | Pixel conversion, sampling, annotation, optional host capture and source FPS |
| `app/components/live_dashboard.py`, `live_camera.html` | Configure the WebRTC component, style its same-origin video and render periodic views |
| `app/components/webrtc_processor.py`, `tracker.py` | Serialize frame processing, associate detections, maintain crops, counters and events |
| `app/components/state.py`, `src/analytics.py` | Session history, summaries, tables and chart data |

## Model lifecycle and frame contract

Image, video, snapshot and optional host capture cache local detectors by resolved path. The private Hub detector is keyed by repository, filename, revision and SHA-256. The UI thread validates configuration before reuse. A per-pin lock serializes download and verification. Only a successfully initialized detector is retained. Credentials, trackers and frame processors stay out of the resource cache.

Initialization is serialized. Configured views share the loaded model and its prediction lock while keeping image size and NMS IoU separate. Confidence is a call parameter. Changing a control does not rerun detection on an existing upload. Restart the app after replacing weights at the same path.

The lock covers YOLO prediction, extraction of metadata and [release of per-call predictor references](security.md#predictor-memory-and-session-data) in a `finally` block. Inference timing still measures the model call alone. Annotation and ByteTrack association use the original caller-owned frame and copied detection data outside this lock. Stopping a stream or clearing history only changes that session's state.

Pillow reads image orientation and supplies RGB. The image processor converts RGB to BGR once. OpenCV video and camera sources and PyAV `bgr24` already supply BGR. The detector expects an H × W × 3 array of unsigned bytes. Ultralytics handles letterboxing, normalization, inference, suppression and mapping back to the supplied image. VisionX clamps coordinates. File annotations return RGB for Streamlit, and video encoding converts those pixels back to BGR. The WebRTC path draws directly in BGR.

A validated `DetectionResult` holds detections, their count, model call duration in seconds, a UTC timestamp and optional source metadata. Each detection has a class ID, name, confidence in [0, 1], integer pixel bounds [x1, y1, x2, y2] and an optional positive track ID. Bounds must be ordered and nonnegative. Metadata can include source type (image, video or webcam), name, zero-based frame index, width, height and source FPS. Unknown FPS stays null. `ProcessedFrame` pairs a result with optional annotated pixels. Errors derive from `VisionXError` and distinguish invalid input, model load, inference and stream failures.

See [the validated contract](../src/contracts.py) for the full field definitions. The exported `total_objects` must match the length of `detections`. Source metadata accepts only `source_type`, `source_name`, `frame_index`, `frame_width`, `frame_height` and `fps`. When present, dimensions and known source rates must be positive.

## Live camera and isolation

1. The browser requests video only. Every stream owns its tracker, frame processor and registry generation. Local streams initialize their own detector. Cloud streams reuse the verified detector and serialize predictions through its lock. A background worker warms the model on a blank input without creating detections in history.
2. The callback selects the latest frame in the batch. Older arrivals count as dropped. Preview frames during startup and configured skips have separate counters. Downscaling above the 1280-pixel long edge is independent of the YOLO input size and CSS display width.
3. ByteTrack associates strong detections first. Remaining weaker detections above 0.10 that passed the YOLO cutoff can maintain existing tracks. New IDs use the selected threshold, initially 0.40. Empty detections advance the tracker's lost-track bookkeeping. The buffer is 30 processed frames. With tracking off, detections and boxes continue without track IDs.
4. Annotations use the same frame as their coordinates and retain the input timestamp. The transport can hold a completed frame between callbacks. Skipped frames carry a visible indicator. Workers do not call Streamlit.
5. The registry lock protects counters, snapshots and pending results. A generation check prevents an old stream from writing to a new one. Configuration and frame locks serialize changes and shutdown. Stop releases the tracker and crop cache. The browser view stops when leaving Live Webcam.

## Analytics and retention

The UI drains at most 300 pending results into the current session's 2,000-frame history. If the UI falls behind, older pending entries can expire. Stream totals can therefore exceed the retained history. The latest image, video and snapshot outputs are separate from the history.

The grid keeps up to 24 cards. A per-ID visual signature limits JPEG recompression. Lost cards expire after five seconds of continued updates. The log records tracking transitions and retains up to 300 events. Charts retain 60 completed predictions and 500 confidence values. The metrics fragment updates cards and drains pending results about once a second. The chart and activity log fragment runs about every five seconds.

Filter operations create a derived view. CSV contains detection rows, while JSON preserves frame results, including frames with no matching detections. Pair track IDs with the source name because IDs can restart. For timing definitions see [Performance](performance.md).
