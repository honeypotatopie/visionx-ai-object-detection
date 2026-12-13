# visionx-ai-object-detection

Real-Time Object Detection & Analytics Platform using YOLO, OpenCV, Python, and Streamlit.

---

## Architecture Overview

VisionX AI separates **Computer Vision inference & media handling** (`src/detector.py`, `src/image_processor.py`, `src/video_processor.py`, `src/webcam.py`) from **Analytics & Dashboard presentation** (`src/analytics.py`, `app/`) through a shared, framework-agnostic contract in `src/contracts.py`.

```text
visionx-ai-object-detection/
├── app/
│   ├── main.py              # Streamlit entry point (Developer B)
│   ├── pages/               # Multi-page Streamlit views (Developer B)
│   └── components/          # Reusable UI widgets (Developer B)
├── src/
│   ├── contracts.py         # Shared detection contract, types, exceptions, validators
│   ├── detector.py          # Ultralytics YOLO wrapper (Developer A)
│   ├── image_processor.py   # Single-image processing & color boundary (Developer A)
│   ├── video_processor.py   # Video file frame processing (Developer A)
│   ├── webcam.py            # Live webcam capture & detection (Developer A)
│   └── analytics.py         # Pandas metrics & Plotly charts (Developer B)
├── tests/
│   ├── test_detector.py     # Contract & CV interface tests
│   └── test_analytics.py    # Analytics & chart tests
├── assets/
│   └── screenshots/         # Documentation screenshots
├── models/
│   └── README.md            # Local model weight instructions (weights gitignored)
├── .streamlit/
│   └── config.toml          # Streamlit UI & server configuration
├── requirements.txt
└── .gitignore
```

---

## Recommended Environment

- **Recommended Python version:** **Python 3.12 – 3.14** (excluding `3.14.1` due to `torchvision` constraint; verified locally on **Python 3.14.2** with prebuilt Windows binary wheels).
- Note: `numpy>=2.2.0` / `2.5.x` requires Python `>=3.12`, and `pandas>=3.0.0` / `streamlit>=1.55.0` require Python `>=3.11`. Both developers should use the same Python minor version (3.12 or 3.14.2) to reproduce identical package resolutions.

### Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Shared Detection Contract (`src/contracts.py`)

Both Computer Vision and Dashboard layers communicate using validated `DetectionResult` dictionaries (JSON-serializable) and `ProcessedFrame` containers.

### `DetectionResult` Schema

```json
{
  "detections": [
    {
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.95,
      "bbox": [100, 120, 250, 400]
    }
  ],
  "total_objects": 1,
  "inference_time": 0.025,
  "timestamp": "2026-01-01T00:00:00+00:00",
  "source": {
    "source_type": "image",
    "source_name": "sample.jpg",
    "frame_index": null,
    "frame_width": 640,
    "frame_height": 480,
    "fps": null
  }
}
```

### Image Color-Space Convention

| Boundary / Interface | Color Space (`uint8`, `(H, W, 3)`) | Conversion Behavior |
|---|---|---|
| `ImageProcessor.process_image()` input | **RGB** (default) or **BGR** (`input_color_space="BGR"`) | Converts `RGB -> BGR` once at entry only when `input_color_space="RGB"`. |
| `ObjectDetector.detect(frame)` input | **BGR** | No internal conversion (matches OpenCV and Ultralytics NumPy arrays). |
| OpenCV video frames (`VideoProcessor`) | **BGR** | Passed directly from `cv2.VideoCapture` to `detector.detect()`. |
| Webcam frames (`WebcamStreamProcessor`) | **BGR** | Passed directly from `cv2.VideoCapture` to `detector.detect()`. |
| `ProcessedFrame.annotated_frame` output | **RGB** | OpenCV annotates in BGR and converts `BGR -> RGB` once via `bgr_to_rgb()`. |
| Streamlit `st.image()` rendering (`app/`) | **RGB** | Consumes `ProcessedFrame.annotated_frame` directly with zero conversion. |

### Contract Rules

- **`bbox`**: `[x1, y1, x2, y2]` integer pixel coordinates (`0 <= x1 <= x2`, `0 <= y1 <= y2`).
- **`confidence`**: Float in `[0.0, 1.0]`.
- **`total_objects`**: Must equal `len(detections)`.
- **`inference_time`**: Non-negative float in seconds.
- **`timestamp`**: ISO-8601 UTC timestamp string.
- **`source` (`SourceMetadata`)**: Strictly validated via `validate_source_metadata()`:
  - Allowed keys only: `source_type`, `source_name`, `frame_index`, `frame_width`, `frame_height`, `fps`.
  - `source_type` must be `"image"`, `"video"`, or `"webcam"`.
  - `source_name` must be a non-empty string.
  - `frame_index` must be `None` or an `int >= 0`.
  - `frame_width` and `frame_height` must be positive integers (`> 0`).
  - `fps` must be `None` or a positive float (`> 0.0`).
- **`Error handling`**: All modules raise domain exceptions from `src.contracts`:
  - `VisionXError` (base)
  - `ModelLoadError` (missing weights or unloaded detector)
  - `InvalidInputError` (invalid frames, paths, thresholds, or malformed payloads/metadata)
  - `InferenceError` (runtime inference failures)
  - `StreamError` (video/webcam capture failures)

---

## Development Ownership & Git Workflow

- **Developer A (Computer Vision):** `src/detector.py`, `src/image_processor.py`, `src/video_processor.py`, `src/webcam.py`
- **Developer B (Application & Analytics):** `app/`, `src/analytics.py`
- **Shared:** `src/contracts.py`, `tests/`, integration, and documentation

Work on feature branches branched from `develop` and open pull requests back into `develop` (never commit `.venv/`, model weights, temporary media, or secrets).

---

## Running & Testing

```powershell
# Run unit tests
python -m pytest -v

# Launch Streamlit dashboard
streamlit run app/main.py
```
