"""Security, trusted model loading, and upload validation helpers for VisionX AI.

Ownership: Developer B (Application and Analytics).

Input handling:
    - Local files stay inside ``models/``. The only external checkpoint is
      pinned and independently verified before it reaches the detector.
    - Model initialization uses ``threading.Lock`` together with
      ``@st.cache_resource`` so concurrent Streamlit sessions do not race while
      loading weights.
    - Image and video uploads enforce extension allowlists, byte-size caps,
      resolution limits (decompression-bomb guard), and video duration caps.
    - Video uploads are written only to ``tempfile.TemporaryDirectory`` during
      processing and are never saved permanently in the repository.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import logging
import math
import os
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

from app.components import cloud_model
from src.capture import capture_fps
from src.contracts import InvalidInputError, ModelLoadError, StreamError
from src.detector import ObjectDetector

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"

ALLOWED_MODEL_EXTENSIONS: tuple[str, ...] = (".pt", ".onnx", ".engine", ".tflite")

ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
MAX_IMAGE_BYTES: int = 15 * 1024 * 1024  # 15 MB
MAX_IMAGE_DIMENSION: int = 4096
MAX_IMAGE_PIXELS: int = 16_777_216  # 16 MP

ALLOWED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm")
MAX_VIDEO_BYTES: int = 100 * 1024 * 1024  # 100 MB
MAX_VIDEO_WIDTH: int = 3840
MAX_VIDEO_HEIGHT: int = 2160
MAX_VIDEO_DURATION_SEC: float = 120.0
MAX_PROCESSED_FRAMES_CAP: int = 300

_MODEL_LOAD_LOCK = threading.Lock()
# Ultralytics always receives a local file, including verified Hub snapshots.
os.environ["YOLO_AUTOINSTALL"] = "False"
os.environ["YOLO_OFFLINE"] = "True"
os.environ["ULTRALYTICS_SAFE_LOAD"] = "True"


@dataclass(frozen=True, slots=True)
class VideoMetadataInfo:
    """Validated metadata inspected from an uploaded video file."""

    width: int
    height: int
    fps: float | None
    frame_count: int | None
    duration_sec: float | None


def report_processing_error(operation: str, exc: Exception) -> None:
    """Show actionable feedback without exposing server paths or library exception text."""
    logging.getLogger(__name__).warning("%s failed (%s)", operation, type(exc).__name__)
    if isinstance(exc, cloud_model.CloudModelError):
        reason = str(exc)
    elif isinstance(exc, ModelLoadError):
        reason = "Check the selected local weights and model runtime."
    elif isinstance(exc, StreamError):
        reason = "Check the media format, codec or camera availability."
    elif isinstance(exc, InvalidInputError):
        reason = "Check the input dimensions, duration and detection settings."
    else:
        reason = "Check the input and selected model, then try again."
    st.error(f"{operation} failed. {reason}")


def detections_csv(data: pd.DataFrame) -> bytes:
    """Neutralize formula prefixes in text fields without altering analytics or JSON."""
    def safe_text(value: object) -> object:
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    export = data.copy(deep=False)
    for column in ("source_name", "class_name"):
        if column in export:
            export[column] = export[column].map(safe_text)
    return export.to_csv(index=False).encode("utf-8")


def sanitize_filename(filename: str, *, fallback: str = "upload") -> str:
    """Return a safe display basename free of directory separators or control chars."""
    raw = Path(filename or fallback).name
    cleaned = "".join(ch for ch in raw if ch.isprintable() and ch not in '<>:"/\\|?*`').strip()
    return cleaned or fallback


def list_available_models(models_dir: Path = MODELS_DIR) -> list[Path]:
    """List trusted model weight files residing strictly inside ``models_dir``.

    Excludes directories, unsupported extensions, and symlinks whose resolved
    targets escape ``models_dir``.
    """
    root = models_dir.resolve()
    if not root.is_dir():
        return []

    trusted: list[Path] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if entry.suffix.lower() not in ALLOWED_MODEL_EXTENSIONS:
            continue
        try:
            resolved = entry.resolve(strict=True)
        except OSError:
            continue
        if resolved.parent != root or resolved.suffix.lower() not in ALLOWED_MODEL_EXTENSIONS:
            continue
        if not resolved.is_file():
            continue
        trusted.append(resolved)

    return trusted


def resolve_trusted_model_path(
    selected_name: str,
    models_dir: Path = MODELS_DIR,
) -> Path:
    """Validate and resolve a selected model filename strictly inside ``models_dir``.

    Raises:
        InvalidInputError: If ``selected_name`` attempts traversal, uses an
            unsupported extension, escapes ``models_dir``, or does not exist.
    """
    if not isinstance(selected_name, str) or not selected_name.strip():
        raise InvalidInputError("Model selection cannot be empty.")

    name = selected_name.strip()
    if "\x00" in name or "/" in name or "\\" in name or name in {".", ".."}:
        raise InvalidInputError(
            f"Invalid model name '{name}'. Select a filename listed in models/."
        )
    if Path(name).name != name:
        raise InvalidInputError(
            f"Invalid model name '{name}'. Subdirectories and absolute paths are not allowed."
        )
    if Path(name).suffix.lower() not in ALLOWED_MODEL_EXTENSIONS:
        raise InvalidInputError(
            f"Unsupported model extension for '{name}'. "
            f"Allowed extensions: {ALLOWED_MODEL_EXTENSIONS}."
        )

    root = models_dir.resolve()
    if not root.is_dir():
        raise InvalidInputError("Trusted models directory does not exist.")

    candidate = (root / name).resolve()
    if candidate.parent != root or candidate.suffix.lower() not in ALLOWED_MODEL_EXTENSIONS:
        raise InvalidInputError(
            f"Resolved model path for '{name}' escapes the trusted models directory."
        )
    if not candidate.is_file():
        raise InvalidInputError(f"Selected model file not found in models/: '{name}'.")
    return candidate


def _initialize_detector(path: Path) -> ObjectDetector:
    with _MODEL_LOAD_LOCK:
        detector = ObjectDetector(model_path=path, device=None)
        detector.load_model()
        return detector


@st.cache_resource(show_spinner=False)
def _load_cached_detector(resolved_model_path: str) -> ObjectDetector:
    """Load and cache one detector per trusted local path."""
    return _initialize_detector(Path(resolved_model_path))


@dataclass
class _CloudResource:
    lock: threading.Lock = field(default_factory=threading.Lock)
    detector: ObjectDetector | None = None


@st.cache_resource(show_spinner=False)
def _cloud_resource(pin: cloud_model.ModelPin) -> _CloudResource:
    """Key only on public pins. Keep Streamlit progress messages outside cached code."""
    return _CloudResource()


def cloud_model_ready() -> bool:
    return _cloud_resource(cloud_model.PIN).detector is not None


def get_cloud_detector() -> ObjectDetector:
    """Run on the UI thread. Never pass credentials or callbacks into the worker."""
    issue = cloud_model.configuration_issue()
    if issue:
        raise cloud_model.CloudModelError(issue)
    resource = _cloud_resource(cloud_model.PIN)
    with resource.lock:
        if resource.detector is None:
            status = st.empty()
            try:
                path = cloud_model.download_verified(status.info)
                status.info("Loading YOLO11n")
                resource.detector = _initialize_detector(path)
            except cloud_model.CloudModelError:
                status.empty()
                raise
            except Exception:
                status.empty()
                raise cloud_model.CloudModelError(
                    "Cannot load YOLO11n. Check for a corrupted or unsupported checkpoint and runtime."
                ) from None
            status.success("Model Ready")
        return resource.detector


def get_cached_detector(
    selected_model_name: str,
    *,
    models_dir: Path = MODELS_DIR,
) -> ObjectDetector:
    """Validate ``selected_model_name`` inside ``models_dir`` and return cached detector.

    Callers should pass per-request ``conf_threshold`` values into processor
    methods rather than mutating ``detector.conf_threshold`` so concurrent
    sessions remain isolated.
    """
    resolved = resolve_trusted_model_path(selected_model_name, models_dir=models_dir)
    return _load_cached_detector(str(resolved))


def get_dashboard_detector(name: str) -> ObjectDetector:
    """Apply the current inference settings on the UI thread without changing the cached detector."""
    detector = get_cloud_detector() if name == cloud_model.CLOUD_MODEL else get_cached_detector(name)
    iou = st.session_state.get("visionx_iou", 0.45)
    size = st.session_state.get("visionx_imgsz", 640)
    if (iou, size) == (0.45, 640):
        return detector
    return detector.configured(iou_threshold=iou, image_size=size)


def validate_upload_extension(
    filename: str,
    allowed_extensions: tuple[str, ...],
    *,
    kind: str,
) -> str:
    """Validate upload filename extension against ``allowed_extensions``."""
    safe_name = sanitize_filename(filename, fallback="")
    if not safe_name:
        raise InvalidInputError(f"Uploaded {kind} must have a valid filename.")
    suffix = Path(safe_name).suffix.lower()
    if suffix not in allowed_extensions:
        raise InvalidInputError(
            f"Unsupported {kind} format '{suffix or '(none)'}'. "
            f"Allowed formats: {', '.join(allowed_extensions)}."
        )
    return suffix


def decode_uploaded_image(filename: str, raw_bytes: bytes) -> np.ndarray:
    """Validate and decode an uploaded image into an **RGB** ``uint8`` ndarray.

    Checks extension, byte size, and image header dimensions BEFORE decoding
    pixel buffers to protect against decompression-bomb memory exhaustion.
    """
    validate_upload_extension(filename, ALLOWED_IMAGE_EXTENSIONS, kind="image")

    if not raw_bytes:
        raise InvalidInputError("Uploaded image file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        max_mb = MAX_IMAGE_BYTES / (1024 * 1024)
        raise InvalidInputError(
            f"Image file exceeds the {max_mb:.0f} MB limit "
            f"({len(raw_bytes) / (1024 * 1024):.1f} MB uploaded)."
        )

    # Pillow settings are process-wide. Keep the project limits local to this upload.
    try:
        with Image.open(io.BytesIO(raw_bytes), formats=("JPEG", "PNG", "WEBP", "BMP")) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise InvalidInputError(f"Invalid image dimensions: {width}x{height}.")
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise InvalidInputError(
                    f"Image resolution {width}x{height} exceeds max allowed "
                    f"{MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION} px."
                )
            if width * height > MAX_IMAGE_PIXELS:
                raise InvalidInputError(
                    f"Image pixel count ({width * height:,}) exceeds max allowed "
                    f"{MAX_IMAGE_PIXELS:,} pixels."
                )
            transposed = ImageOps.exif_transpose(img)
            rgb_image = transposed.convert("RGB")
            array = np.asarray(rgb_image, dtype=np.uint8)
            return np.ascontiguousarray(array)
    except InvalidInputError:
        raise
    except ModuleNotFoundError as exc:
        # Ultralytics retries unidentified files with an optional HEIF plugin.
        if exc.name != "pi_heif":
            raise
        raise InvalidInputError("Unrecognized image format or corrupt file.") from exc
    except Image.DecompressionBombError as exc:
        raise InvalidInputError("Image dimensions exceed the decoder safety limit.") from exc
    except OSError as exc:
        # Pillow errors can include file paths or in-memory object addresses.
        raise InvalidInputError("Unable to decode image. Check the format and file integrity.") from exc


def encode_rgb_image_png(image_rgb: np.ndarray) -> bytes:
    """Encode an **RGB** ``uint8`` NumPy array into PNG bytes in memory."""
    buffer = io.BytesIO()
    Image.fromarray(image_rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def validate_video_upload(filename: str, size_bytes: int) -> str:
    """Validate uploaded video extension and file size before writing to temp storage."""
    suffix = validate_upload_extension(filename, ALLOWED_VIDEO_EXTENSIONS, kind="video")
    if size_bytes <= 0:
        raise InvalidInputError("Uploaded video file is empty.")
    if size_bytes > MAX_VIDEO_BYTES:
        max_mb = MAX_VIDEO_BYTES / (1024 * 1024)
        raise InvalidInputError(
            f"Video file exceeds the {max_mb:.0f} MB limit "
            f"({size_bytes / (1024 * 1024):.1f} MB uploaded)."
        )
    return suffix


def inspect_video_metadata(video_path: Path) -> VideoMetadataInfo:
    """Inspect and enforce resolution/duration limits on a temporary video file."""
    capture: Any = None
    try:
        capture = cv2.VideoCapture(str(video_path))
        if capture is None or not capture.isOpened():
            raise StreamError("Unable to open uploaded video file (unsupported or corrupt format).")

        dimensions = [capture.get(prop) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in dimensions):
            raise StreamError("Uploaded video reported invalid frame dimensions.")
        raw_width, raw_height = map(round, dimensions)
        fps = capture_fps(capture)
        raw_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        frame_count = (
            int(raw_count)
            if isinstance(raw_count, (int, float))
            and not isinstance(raw_count, bool)
            and not math.isnan(raw_count)
            and not math.isinf(raw_count)
            and raw_count > 0
            else None
        )
        duration_sec = (frame_count / fps) if (fps is not None and frame_count is not None) else None

        if raw_width <= 0 or raw_height <= 0:
            raise StreamError("Uploaded video reported invalid frame dimensions.")
        if raw_width > MAX_VIDEO_WIDTH or raw_height > MAX_VIDEO_HEIGHT:
            raise InvalidInputError(
                f"Video resolution {raw_width}x{raw_height} exceeds maximum allowed "
                f"{MAX_VIDEO_WIDTH}x{MAX_VIDEO_HEIGHT} px."
            )
        if duration_sec is not None and duration_sec > MAX_VIDEO_DURATION_SEC:
            raise InvalidInputError(
                f"Video duration ({duration_sec:.1f}s) exceeds maximum allowed "
                f"{MAX_VIDEO_DURATION_SEC:.0f}s."
            )

        return VideoMetadataInfo(
            width=raw_width,
            height=raw_height,
            fps=fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
        )
    finally:
        if capture is not None:
            capture.release()


def open_output_video_writer(
    output_dir: Path,
    *,
    width: int,
    height: int,
    fps: float,
) -> tuple[cv2.VideoWriter, Path, str]:
    """Open an OpenCV VideoWriter preferring ``mp4v`` (.mp4), falling back to ``MJPG`` (.avi)."""
    safe_fps = fps if (fps and not math.isnan(fps) and not math.isinf(fps) and fps > 0.0) else 15.0
    candidates = (
        ("mp4v", ".mp4", "video/mp4"),
        ("MJPG", ".avi", "video/x-msvideo"),
    )
    for codec, suffix, mime in candidates:
        out_path = output_dir / f"annotated{suffix}"
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*codec),
            safe_fps,
            (width, height),
        )
        if writer.isOpened():
            return writer, out_path, mime
        writer.release()

    raise StreamError("Unable to initialize an output video encoder on this system.")
