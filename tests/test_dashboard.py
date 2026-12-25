"""Unit and AppTest checks for VisionX AI Streamlit dashboard and security helpers."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from app.components import security
from src.analytics import (
    build_class_distribution_chart,
    build_confidence_histogram,
    build_detection_timeline,
    compute_summary_metrics,
    detections_to_dataframe,
)
from src.contracts import (
    DetectionResult,
    DetectorProtocol,
    InvalidInputError,
    SourceMetadata,
    StreamError,
    build_detection_result,
)
from src.image_processor import ImageProcessor


def _make_png_bytes(width: int = 80, height: int = 60, color: tuple[int, int, int] = (200, 100, 50)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_video(path: Path, width: int = 64, height: int = 64, fps: float = 10.0, frames: int = 6) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened()
    try:
        for i in range(frames):
            frame = np.full((height, width, 3), fill_value=20 + i * 20, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_list_and_resolve_trusted_models(tmp_path: Path) -> None:
    """Model listing and resolution strictly confine paths inside models_dir."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "yolo11n.pt").write_bytes(b"pt-bytes")
    (models_dir / "custom.onnx").write_bytes(b"onnx-bytes")
    (models_dir / "README.md").write_text("docs", encoding="utf-8")
    (models_dir / "nested").mkdir()
    (models_dir / "nested" / "hidden.pt").write_bytes(b"hidden")

    outside = tmp_path / "evil.pt"
    outside.write_bytes(b"outside")

    listed = security.list_available_models(models_dir)
    assert [p.name for p in listed] == ["custom.onnx", "yolo11n.pt"]

    resolved = security.resolve_trusted_model_path("yolo11n.pt", models_dir=models_dir)
    assert resolved == (models_dir / "yolo11n.pt").resolve()

    for bad_name in (
        "",
        "   ",
        "../evil.pt",
        "..\\evil.pt",
        "nested/hidden.pt",
        str(outside),
        "yolo11n.pt\x00.txt",
        "README.md",
        "payload.pkl",
        "missing.pt",
    ):
        with pytest.raises(InvalidInputError):
            security.resolve_trusted_model_path(bad_name, models_dir=models_dir)


def test_sanitize_filename() -> None:
    """sanitize_filename removes directory components and unsafe characters."""
    assert security.sanitize_filename("../../secret/photo.jpg") == "photo.jpg"
    assert security.sanitize_filename('bad<>:"name?.png') == "badname.png"
    assert security.sanitize_filename("") == "upload"


def test_decode_and_encode_uploaded_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """Image upload decoding validates format, size, and resolution and outputs RGB uint8."""
    raw = _make_png_bytes(64, 48, (210, 90, 40))
    rgb = security.decode_uploaded_image("photo.png", raw)
    assert rgb.shape == (48, 64, 3)
    assert rgb.dtype == np.uint8
    assert np.array_equal(rgb[0, 0], np.array([210, 90, 40], dtype=np.uint8))

    encoded = security.encode_rgb_image_png(rgb)
    round_trip = security.decode_uploaded_image("out.png", encoded)
    assert np.array_equal(round_trip, rgb)

    with pytest.raises(InvalidInputError):
        security.decode_uploaded_image("script.svg", raw)
    with pytest.raises(InvalidInputError):
        security.decode_uploaded_image("empty.png", b"")
    with pytest.raises(InvalidInputError):
        security.decode_uploaded_image("corrupt.png", b"not-an-image")

    monkeypatch.setattr(security, "MAX_IMAGE_BYTES", 10)
    with pytest.raises(InvalidInputError):
        security.decode_uploaded_image("big.png", raw)

    monkeypatch.setattr(security, "MAX_IMAGE_BYTES", 15 * 1024 * 1024)
    monkeypatch.setattr(security, "MAX_IMAGE_DIMENSION", 32)
    with pytest.raises(InvalidInputError):
        security.decode_uploaded_image("huge.png", raw)


def test_video_upload_validation_metadata_and_writer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Video helpers enforce size/extension/resolution/duration limits and open writers."""
    assert security.validate_video_upload("clip.mp4", 1024) == ".mp4"
    with pytest.raises(InvalidInputError):
        security.validate_video_upload("malware.exe", 1024)
    with pytest.raises(InvalidInputError):
        security.validate_video_upload("empty.mp4", 0)
    with pytest.raises(InvalidInputError):
        security.validate_video_upload("huge.mp4", security.MAX_VIDEO_BYTES + 1)

    video_path = tmp_path / "sample.avi"
    _make_synthetic_video(video_path, width=64, height=64, fps=10.0, frames=6)
    info = security.inspect_video_metadata(video_path)
    assert info.width == 64
    assert info.height == 64
    assert info.fps == pytest.approx(10.0)
    assert info.duration_sec is not None and info.duration_sec <= security.MAX_VIDEO_DURATION_SEC

    # Corrupt file raises StreamError
    bad_video = tmp_path / "bad.mp4"
    bad_video.write_bytes(b"corrupt")
    with pytest.raises(StreamError):
        security.inspect_video_metadata(bad_video)

    # Duration limit check
    monkeypatch.setattr(security, "MAX_VIDEO_DURATION_SEC", 0.1)
    with pytest.raises(InvalidInputError):
        security.inspect_video_metadata(video_path)

    # Output writer opens and writes cleanly
    writer, out_path, mime = security.open_output_video_writer(
        tmp_path,
        width=64,
        height=64,
        fps=10.0,
    )
    try:
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    finally:
        writer.release()
    assert out_path.is_file() and out_path.stat().st_size > 0
    assert mime in {"video/mp4", "video/x-msvideo"}


def test_cached_detector_rejects_untrusted_path_and_reuses_instance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_cached_detector rejects traversal and reuses a single cached instance."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "safe.pt").write_bytes(b"stub")

    with pytest.raises(InvalidInputError):
        security.get_cached_detector("../outside.pt", models_dir=models_dir)

    security._load_cached_detector.clear()
    mock_det_instance = MagicMock()
    mock_det_cls = MagicMock(return_value=mock_det_instance)
    monkeypatch.setattr(security, "ObjectDetector", mock_det_cls)

    first = security.get_cached_detector("safe.pt", models_dir=models_dir)
    second = security.get_cached_detector("safe.pt", models_dir=models_dir)
    assert first is second
    mock_det_cls.assert_called_once()
    mock_det_instance.load_model.assert_called_once()
    security._load_cached_detector.clear()


@pytest.fixture
def mock_detector() -> DetectorProtocol:
    """Keep dashboard regression tests independent of local model weights."""

    class _MockDet:
        @property
        def is_loaded(self) -> bool:
            return True

        def load_model(self) -> None:
            return None

        def detect(
            self,
            frame: object,
            *,
            conf_threshold: float | None = None,
            source: SourceMetadata | None = None,
        ) -> DetectionResult:
            return build_detection_result(
                detections=[
                    {
                        "class_id": 0,
                        "class_name": "person",
                        "confidence": 0.87,
                        "bbox": [5, 5, 40, 40],
                    }
                ],
                inference_time=0.02,
                source=source,
            )

        def get_class_names(self) -> dict[int, str]:
            return {0: "person"}

    return _MockDet()


def test_dashboard_pipeline_integration_with_mock_detector(mock_detector: DetectorProtocol) -> None:
    """Upload decode -> ImageProcessor -> PNG encode -> analytics runs cleanly."""
    rgb = security.decode_uploaded_image("test.png", _make_png_bytes(80, 60))
    processed = ImageProcessor(mock_detector).process_image(
        rgb,
        input_color_space="RGB",
        source_name="test.png",
        annotate=True,
    )
    assert processed.annotated_frame is not None
    png = security.encode_rgb_image_png(processed.annotated_frame)
    assert len(png) > 0

    metrics = compute_summary_metrics([processed.result])
    df = detections_to_dataframe([processed.result])
    assert metrics["total_detections"] == 1
    assert len(df) == 1
    assert build_class_distribution_chart(df).data
    assert build_confidence_histogram(df).data
    assert build_detection_timeline([processed.result]).data


def test_all_streamlit_pages_render_without_exceptions_or_fake_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every Streamlit page renders cleanly with zero exceptions and no default fake data."""
    # AppTest lacks the live session manager used by streamlit-webrtc. Keep the real
    # widget and navigation, only substitute its optional session info lookup.
    monkeypatch.setattr("streamlit_webrtc.component.get_this_session_info", lambda: None)
    app_path = str(Path(__file__).resolve().parent.parent / "app" / "main.py")
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception, f"Home page exception: {at.exception}"
    assert not at.error
    cards = [m.value for m in at.main.markdown if 'class="vx-action-card"' in m.value]
    assert len(cards) == 4
    assert all('class="vx-action-title"' in c and 'class="vx-action-desc"' in c for c in cards)
    assert any('class="vx-header-badges"' in m.value and "Dashboard Home" in m.value for m in at.main.markdown)
    assert {link.proto.page for link in at.get("page_link")} == {
        "image-detection", "video-detection", "live-webcam", "analytics"
    }
    # No free-form text_input for arbitrary model path
    assert len(at.text_input) == 0
    # Session history must start strictly empty
    assert at.session_state["visionx_detection_history"] == []

    # Verify each page switches and renders without exception
    for page_file, title in {
        "pages/image_detection.py": "Image Detection",
        "pages/video_detection.py": "Video Detection",
        "pages/webcam_detection.py": "Live Webcam Detection",
        "pages/analytics.py": "Detection Analytics",
    }.items():
        at.switch_page(page_file)
        at.run()
        assert not at.exception, f"{page_file} exception: {at.exception}"
        assert not at.error
        assert any(
            f"<h1>{title}</h1>" in m.value and 'class="vx-header-badges"' in m.value
            for m in at.main.markdown
        )

        if page_file == "pages/webcam_detection.py":
            assert at.radio[0].value == "Live browser stream"
            assert len(at.get("component_instance")) == 1
            assert not at.get("camera_input")
            assert all(cb.value is False for cb in at.checkbox)


def test_dashboard_sidebar_upload_and_analytics(
    monkeypatch: pytest.MonkeyPatch, mock_detector: DetectorProtocol
) -> None:
    """Exercise shared sidebar state, image results, filters and reset across reruns."""
    from app import main

    monkeypatch.setattr(main, "list_available_models", lambda: [Path("a.pt"), Path("b.pt")])
    load = MagicMock(return_value=mock_detector)
    monkeypatch.setattr(security, "get_cached_detector", load)

    # Keep AppTest's automatic pages/ discovery from bypassing the shared entrypoint on reruns.
    at = AppTest.from_string("from app.main import main\nmain()", default_timeout=15).run()
    at.sidebar.selectbox[0].select("b.pt").run()
    at.sidebar.slider[0].set_value(0.5).run()
    at.switch_page(str(main.PAGES_DIR / "image_detection.py")).run()
    assert at.sidebar.selectbox[0].value == "b.pt"
    assert at.sidebar.slider[0].value == 0.5
    at.file_uploader[0].upload("sample.png", _make_png_bytes(), "image/png").run()
    assert len(at.get("image")) == 1
    at.main.button[0].click().run()
    assert not at.exception and not at.error
    load.assert_called_once_with("b.pt")
    assert len(at.get("image")) == 2
    assert len(at.download_button) == 2
    assert "**1** frame(s) · **1** object(s)" in at.sidebar.caption[0].value
    at.sidebar.slider[0].set_value(0.9).run()
    assert any("Threshold ≥ 0.50" in m.value for m in at.main.markdown)
    assert len(at.session_state["visionx_detection_history"]) == 1
    at.file_uploader[0].set_value(("sample.png", _make_png_bytes(width=90), "image/png")).run()
    assert len(at.get("image")) == 1
    assert not at.download_button

    at.switch_page(str(main.PAGES_DIR / "analytics.py")).run()
    assert not at.exception and not at.error
    assert len(at.get("plotly_chart")) == 3
    assert len(at.download_button) == 2
    assert at.dataframe[-1].value["class_name"].tolist() == ["person"]
    at.main.slider[0].set_value(0.9).run()
    assert any("No detections match" in item.value for item in at.info)
    at.sidebar.button[0].click().run()
    assert not at.exception and not at.error
    assert at.session_state["visionx_detection_history"] == []
    assert not at.download_button


def test_video_dashboard_progress_preview_and_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_detector: DetectorProtocol
) -> None:
    """Check real video decoding and encoding through the page with a deterministic detector."""
    from app import main

    monkeypatch.setattr(main, "list_available_models", lambda: [Path("a.pt")])
    monkeypatch.setattr(security, "get_cached_detector", lambda name: mock_detector)
    clip = tmp_path / "clip.avi"
    _make_synthetic_video(clip)
    at = AppTest.from_string("from app.main import main\nmain()", default_timeout=15).run()
    at.switch_page(str(main.PAGES_DIR / "video_detection.py")).run()
    at.file_uploader[0].upload(clip.name, clip.read_bytes(), "video/x-msvideo").run()
    at.main.button[0].click().run()
    assert not at.exception and not at.error
    output = at.session_state["visionx_last_video_output"]
    assert [r["source"]["frame_index"] for r in output["results"]] == [0, 2, 4]
    assert output["meta"]["processing_seconds"] > 0
    assert output["video_bytes"]
    assert at.get("progress")[0].proto.value == 100
    assert len(at.get("image")) == 1
    assert len(at.download_button) == 3
    assert len(at.get("plotly_chart")) == 2


def test_webcam_settings_and_modes_persist_across_navigation(monkeypatch):
    from app import main

    monkeypatch.setattr("streamlit_webrtc.component.get_this_session_info", lambda: None)
    monkeypatch.setattr(main, "list_available_models", lambda: [Path("yolo11n.pt")])
    monkeypatch.setattr("app.components.security.list_available_models", lambda: [Path("yolo11n.pt")])
    at = AppTest.from_string("from app.main import main\nmain()", default_timeout=20).run()
    at.sidebar.selectbox[1].select(480).run()
    at.sidebar.slider[1].set_value(0.60).run()
    at.switch_page(str(main.PAGES_DIR / "webcam_detection.py")).run()
    assert not at.exception and not at.error
    assert at.session_state["visionx_imgsz"] == 480 and at.session_state["visionx_iou"] == 0.60
    at.selectbox(key="vx_size_input").select(320).run()
    at.toggle(key="vx_track_enabled").set_value(False).run()
    assert at.selectbox(key="visionx_track_threshold").disabled
    at.radio[0].set_value("Browser snapshot").run()
    assert not at.exception and not at.get("component_instance")
    assert not at.get("camera_input")
    at.switch_page(str(main.PAGES_DIR / "image_detection.py")).run()
    assert not at.exception and at.sidebar.selectbox[1].value == 320
    assert at.session_state["visionx_detection_history"] == []


def test_upload_limits_do_not_mutate_pillow_settings(monkeypatch):
    raw = _make_png_bytes()
    previous = Image.MAX_IMAGE_PIXELS
    original = Image.open

    def check_limit(*args, **kwargs):
        assert Image.MAX_IMAGE_PIXELS == previous
        return original(*args, **kwargs)

    monkeypatch.setattr(Image, "open", check_limit)
    assert security.decode_uploaded_image("photo.png", raw).shape == (60, 80, 3)
    disguised = io.BytesIO()
    Image.new("RGB", (10, 10)).save(disguised, format="GIF")
    with pytest.raises(InvalidInputError):
        security.decode_uploaded_image("photo.png", disguised.getvalue())


def test_spreadsheet_export_preserves_source_and_numeric_values():
    import csv
    import pandas as pd

    data = pd.DataFrame({"source_name": ["=1+2.png", "street.jpg"], "class_name": [" @value", "bus"],
                         "confidence": [0.8, 0.91]})
    rows = list(csv.DictReader(io.StringIO(security.detections_csv(data).decode("utf-8"))))
    assert rows[0] == {"source_name": "'=1+2.png", "class_name": "' @value", "confidence": "0.8"}
    assert rows[1]["source_name"] == "street.jpg"
    assert data.iloc[0]["source_name"] == "=1+2.png"


def test_processing_errors_do_not_leak_server_details(monkeypatch, caplog):
    errors = []
    monkeypatch.setattr(security.st, "error", errors.append)
    security.report_processing_error("Video processing", StreamError("private-server-path"))
    assert "codec" in errors[0]
    assert "private-server-path" not in errors[0] + caplog.text


def test_decoder_details_stay_out_of_upload_feedback(monkeypatch):
    decoder = MagicMock(side_effect=OSError("private-server-path"))
    monkeypatch.setattr(Image, "open", decoder)
    with pytest.raises(InvalidInputError, match="Unable to decode image") as error:
        security.decode_uploaded_image("photo.png", b"broken")
    assert "private-server-path" not in str(error.value)


def test_nonfinite_video_dimensions_release_capture(monkeypatch, tmp_path):
    capture = MagicMock()
    capture.get.return_value = float("nan")
    monkeypatch.setattr(security.cv2, "VideoCapture", lambda path: capture)
    with pytest.raises(StreamError, match="dimensions"):
        security.inspect_video_metadata(tmp_path / "video.mp4")
    capture.release.assert_called_once()
