"""Offline checks for the private model boundary, selector and resource sharing."""

from concurrent.futures import ThreadPoolExecutor
import logging
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from unittest.mock import Mock

from app import main  # Apply the same transport policy as the Streamlit entry point.

import av
import httpx
import huggingface_hub
from huggingface_hub.errors import (
    HfHubHTTPError, LocalEntryNotFoundError, RemoteEntryNotFoundError, RevisionNotFoundError,
)
import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.components import cloud_model as cloud, security
from src.contracts import InvalidInputError


@pytest.fixture
def config(monkeypatch):
    settings = dict(cloud.PIN._asdict(), token="offline-test", sha256=cloud.PIN.sha256.upper())
    monkeypatch.setattr(st, "secrets", {"huggingface": settings})
    return settings


@pytest.fixture(autouse=True)
def hub(monkeypatch):
    # Fail closed even if a test unexpectedly reaches the Hub client.
    download = Mock(side_effect=AssertionError("Unexpected download"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    security._cloud_resource.clear()
    yield download
    security._cloud_resource.clear()


@pytest.fixture
def checkpoint(tmp_path, monkeypatch, config, hub):
    # Standard SHA-256 vector for the three ASCII bytes "abc".
    pin = cloud.PIN._replace(sha256="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    monkeypatch.setattr(cloud, "PIN", pin)
    config["sha256"] = pin.sha256.upper()
    path = tmp_path / pin.filename
    path.write_bytes(b"abc")
    hub.side_effect = None
    hub.return_value = str(path)
    return path


def test_published_pin_and_normalized_digest(config, hub):
    assert cloud.PIN == (
        "perkedelkentang/visionx-ai-weights", "yolo11n.pt",
        "cde91c3097d514e22a6a6c8a5f4d3d8fe730e3c0",
        "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    )
    assert cloud.configuration_issue() is None
    hub.assert_not_called()


@pytest.mark.parametrize("startup", ["entry", "state-first", "sdk-first"])
def test_transport_in_fresh_interpreter(startup):
    script = dedent("""
        import os, sys
        from unittest.mock import Mock

        mode = sys.argv[1]
        assert "huggingface_hub" not in sys.modules
        class WatchImports:
            def find_spec(self, fullname, path, target=None):
                if fullname == "huggingface_hub" or (mode == "entry" and fullname == "streamlit"):
                    if mode != "sdk-first":
                        assert os.environ.get("HF_HUB_DISABLE_XET") == "1"

        sys.meta_path.insert(0, WatchImports())
        if mode == "state-first":
            import app.components.state
        elif mode == "sdk-first":
            from huggingface_hub import constants
            assert not constants.HF_HUB_DISABLE_XET

        from app import main
        from app.components import cloud_model as cloud
        assert os.environ["HF_HUB_DISABLE_XET"] == "1"
        import huggingface_hub as hub
        from huggingface_hub import constants
        from huggingface_hub.utils._runtime import is_xet_available
        cloud.st.secrets = {"huggingface": dict(cloud.PIN._asdict(), token="offline-test")}
        hub.hf_hub_download = Mock(side_effect=ConnectionError())
        try:
            cloud.download_verified(lambda message: None)
        except cloud.CloudModelError as exc:
            if mode == "sdk-first":
                assert "Restart" in str(exc)
                hub.hf_hub_download.assert_not_called()
            else:
                assert constants.HF_HUB_DISABLE_XET and not is_xet_available()
                assert "network" in str(exc)
                hub.hf_hub_download.assert_called_once()
        else:
            raise AssertionError("Expected simulated failure")
    """)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "HUGGING_FACE_"))}
    env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, startup], cwd=Path(__file__).resolve().parents[1],
        env=env, capture_output=True, timeout=90,
    )
    assert result.returncode == 0, f"Transport startup failed for {startup}"


@pytest.mark.parametrize("key,value", [
    ("token", None), ("token", ""), ("token", " \n"), ("token", "PASTE_YOUR_READ_TOKEN_HERE"),
    ("repo_id", None), ("repo_id", "third-party/weights"), ("filename", None),
    ("filename", "../yolo11n.pt"), ("filename", "yolo11s.pt"), ("revision", None),
    ("revision", "main"), ("revision", "0" * 40), ("sha256", None),
    ("sha256", "?" * 64), ("sha256", "a" * 64), ("sha256", 123),
])
def test_configuration_rejects_unapproved_values(config, hub, key, value):
    if value is None:
        config.pop(key)
    else:
        config[key] = value
    assert cloud.configuration_issue()
    with pytest.raises(cloud.CloudModelError):
        security.get_dashboard_detector(cloud.CLOUD_MODEL)
    hub.assert_not_called()


def test_invalid_toml_does_not_escape(monkeypatch, hub):
    class BrokenSecrets:
        def __getitem__(self, key):
            raise ValueError("private parse details")

    monkeypatch.setattr(st, "secrets", BrokenSecrets())
    issue = cloud.configuration_issue()
    assert "TOML" in issue and "private parse details" not in issue
    hub.assert_not_called()


def test_missing_secrets_local_only(monkeypatch, tmp_path, hub):
    monkeypatch.setattr(st, "secrets", {})
    assert "Not Configured" in cloud.configuration_issue()
    with pytest.raises(cloud.CloudModelError):
        security.get_cloud_detector()
    local = tmp_path / "trusted.onnx"
    local.write_bytes(b"local")
    load = Mock()
    monkeypatch.setattr(security, "_load_cached_detector", load)
    security.get_cached_detector(local.name, models_dir=tmp_path)
    load.assert_called_once_with(str(local.resolve()))
    for name in (cloud.CLOUD_MODEL, "../outside.pt", "https://example.invalid/model.pt"):
        with pytest.raises(InvalidInputError):
            security.get_cached_detector(name, models_dir=tmp_path)
    hub.assert_not_called()


def test_verified_download_and_reruns(checkpoint, hub, monkeypatch, config):
    status = Mock()
    monkeypatch.setattr(st, "empty", lambda: status)
    initialize = Mock()
    monkeypatch.setattr(security, "_initialize_detector", initialize)
    assert not security.cloud_model_ready()
    first = security.get_cloud_detector()
    assert security.cloud_model_ready()
    config["token"] = "rotated-test"
    assert security.get_cloud_detector() is first
    hub.assert_called_once_with(
        repo_id=cloud.PIN.repo_id, revision=cloud.PIN.revision, filename="yolo11n.pt",
        token="offline-test", repo_type="model", endpoint="https://huggingface.co",
    )
    initialize.assert_called_once_with(checkpoint)
    assert [c.args[0] for c in status.info.call_args_list] == [
        "Downloading YOLO11n · Checking the Hugging Face cache", "Verifying Model Integrity", "Loading YOLO11n",
    ]
    status.success.assert_called_once_with("Model Ready")
    assert security._cloud_resource(cloud.PIN._replace(revision="0" * 40)).detector is None
    assert security._cloud_resource(cloud.PIN._replace(sha256="0" * 64)).detector is None
    config.pop("token")
    with pytest.raises(cloud.CloudModelError):
        security.get_cloud_detector()


def test_concurrent_first_requests_load_once(checkpoint, hub, monkeypatch):
    monkeypatch.setattr(st, "empty", Mock())
    initialize = Mock()
    monkeypatch.setattr(security, "_initialize_detector", initialize)
    with ThreadPoolExecutor(max_workers=4) as pool:
        requests = [pool.submit(security.get_cloud_detector) for _ in range(4)]
        assert all(request.result() is initialize.return_value for request in requests)
    hub.assert_called_once()
    initialize.assert_called_once_with(checkpoint)


@pytest.mark.parametrize("case,reason", [
    ("corrupt", "Integrity Verification Failed"), ("missing", "missing"), ("format", "Unsupported"),
])
def test_file_rejected_before_yolo(checkpoint, hub, monkeypatch, case, reason):
    if case == "corrupt":
        checkpoint.write_bytes(b"abc" + bytes(1024 * 1024))
    elif case == "missing":
        hub.return_value = str(checkpoint.parent / "missing" / checkpoint.name)
    else:
        hub.return_value = str(checkpoint.with_suffix(".onnx"))
    initialize = Mock()
    monkeypatch.setattr(security, "_initialize_detector", initialize)
    with pytest.raises(cloud.CloudModelError, match=reason):
        security.get_cloud_detector()
    assert not security.cloud_model_ready()
    initialize.assert_not_called()


def test_bad_checkpoint_is_not_cached(checkpoint, monkeypatch):
    initialize = Mock(side_effect=RuntimeError("internal runtime details"))
    monkeypatch.setattr(security, "_initialize_detector", initialize)
    with pytest.raises(cloud.CloudModelError, match="corrupted") as caught:
        security.get_cloud_detector()
    assert "runtime details" not in str(caught.value)
    assert not security.cloud_model_ready()
    initialize.side_effect = None
    assert security.get_cloud_detector() is initialize.return_value


@pytest.mark.parametrize("error,code,reason", [
    (HfHubHTTPError, 401, "Authentication"), (HfHubHTTPError, 403, "Access denied"),
    (RevisionNotFoundError, 404, "revision not found"), (RemoteEntryNotFoundError, 404, "file not found"),
    (ConnectionError, None, "network"), (httpx.ReadTimeout, None, "timed out"),
])
def test_private_download_errors(config, hub, caplog, monkeypatch, error, code, reason):
    private = f"Authorization: {config['token']} https://example.invalid/?signature=private"

    def fail(**kwargs):
        for name in ("httpx", "huggingface_hub.utils._http", "huggingface_hub.file_download"):
            logging.getLogger(name).warning(private)
        if code:
            response = httpx.Response(code, request=httpx.Request("GET", "https://example.invalid"))
            raise error(private, response=response)
        raise LocalEntryNotFoundError(private) from error(private)

    hub.side_effect = fail
    feedback = Mock()
    monkeypatch.setattr(st, "error", feedback)
    with pytest.raises(cloud.CloudModelError, match=reason) as caught:
        security.get_cloud_detector()
    security.report_processing_error("Inference", caught.value)
    assert caught.value.__context__ is None
    assert reason in feedback.call_args.args[0]
    output = caplog.text + str(caught.value) + feedback.call_args.args[0]
    assert all(s not in output for s in (config["token"], "signature=", "Authorization:", "example.invalid"))
    assert not security.cloud_model_ready()


def test_cloud_only_selector_and_live_activation(checkpoint, monkeypatch, hub, config):
    monkeypatch.setattr(main, "list_available_models", lambda: [])
    monkeypatch.setattr(security, "list_available_models", lambda: [])
    monkeypatch.setattr("streamlit_webrtc.component.get_this_session_info", lambda: None)
    initialize = Mock()
    monkeypatch.setattr(security, "_initialize_detector", initialize)
    at = AppTest.from_string("from app.main import main\nmain()", default_timeout=20)
    at.secrets["huggingface"] = config
    at.run()
    assert not at.exception and at.sidebar.selectbox[0].options == [cloud.CLOUD_MODEL]
    assert at.session_state["visionx_selected_model"] == cloud.CLOUD_MODEL
    at.switch_page(str(main.PAGES_DIR / "webcam_detection.py")).run()
    assert not at.get("component_instance")
    hub.assert_not_called()
    next(button for button in at.button if button.label == "Load YOLO11n").click().run()
    at.run()
    assert not at.exception and not at.error and at.get("component_instance")
    assert any(item.value == "Model Ready" for item in at.caption)
    hub.assert_called_once()
    initialize.assert_called_once_with(checkpoint)


def test_live_failure_requires_explicit_retry(checkpoint, monkeypatch, hub, config):
    monkeypatch.setattr(main, "list_available_models", lambda: [])
    monkeypatch.setattr(security, "list_available_models", lambda: [])
    hub.side_effect = TimeoutError("private transport detail")
    at = AppTest.from_string("from app.main import main\nmain()", default_timeout=20)
    at.secrets["huggingface"] = config
    at.run().switch_page(str(main.PAGES_DIR / "webcam_detection.py")).run()
    next(button for button in at.button if button.label == "Load YOLO11n").click().run()
    assert not at.exception and not at.get("component_instance")
    assert "timed out" in at.error[0].value and "private transport detail" not in at.error[0].value
    at.run()
    hub.assert_called_once()
    assert not security.cloud_model_ready()


def test_local_preferred_with_both_sources(config, hub):
    at = AppTest.from_string(
        "from pathlib import Path\nfrom app.components.controls import render_settings\n"
        "render_settings([Path('yolo11n.pt')])"
    )
    at.secrets["huggingface"] = config
    at.run()
    assert at.selectbox[0].options == ["yolo11n.pt", cloud.CLOUD_MODEL]
    assert at.selectbox[0].value == "yolo11n.pt"
    at.selectbox[0].select(cloud.CLOUD_MODEL).run()
    assert at.session_state["visionx_selected_model"] == cloud.CLOUD_MODEL
    config.pop("token")
    at.run()
    assert not at.exception and at.session_state["visionx_selected_model"] is None
    at.selectbox[0].select("yolo11n.pt").run()
    assert at.session_state["visionx_selected_model"] == "yolo11n.pt"
    hub.assert_not_called()


def test_cloud_streams_share_only_detector_and_lock(checkpoint, monkeypatch):
    from app.components import live_dashboard as live, webrtc_processor

    monkeypatch.setattr(webrtc_processor._startup, "submit", Mock())
    base = security.ObjectDetector(checkpoint)
    monkeypatch.setattr(security, "_initialize_detector", lambda path: base)
    shared = security.get_dashboard_detector(cloud.CLOUD_MODEL)
    view = shared.configured(iou_threshold=0.6, image_size=320)
    assert view._predict_lock is base._predict_lock and base.image_size == 640
    a, b = [live._new_processor(shared, live.ObjectRegistry(), live.LiveConfig(), 0.4, True) for _ in range(2)]
    assert a.registry is not b.registry
    assert a._detector is not b._detector
    assert a._detector.detector is b._detector.detector is base
    for stream in (a, b):
        stream._detector._associate([], (480, 640))
    assert a._detector._tracker is not b._detector._tracker


@pytest.mark.parametrize("private", [False, True], ids=["local", "cloud"])
def test_live_preparation_error_is_source_independent(private, checkpoint, monkeypatch):
    from app.components import live_dashboard as live

    monkeypatch.setattr("ultralytics.YOLO", lambda path: Mock(task="detect", names={0: "person"}))
    monkeypatch.setattr(security.ObjectDetector, "detect", Mock(side_effect=RuntimeError("private details")))
    source = security.get_cloud_detector() if private else checkpoint
    stream = live._new_processor(source, live.ObjectRegistry(), live.LiveConfig(), 0.4, True)
    with pytest.raises(RuntimeError, match="private details"):
        stream._startup.result(timeout=10)
    frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="bgr24")
    assert stream.recv(frame) is frame
    assert stream.registry.get_snapshot().last_error == (
        "Model preparation failed. Stop the camera, check the selected model and try again."
    )
    stream.on_ended()


def test_verified_cloud_detector_releases_frames_and_reuses_weights(config, hub):
    # Exercise the installed predictor with the local copy of the pinned model.
    path = Path(__file__).resolve().parents[1] / "models" / cloud.PIN.filename
    if not path.is_file():
        pytest.skip("Local checkpoint required. No downloads.")
    hub.side_effect = None
    hub.return_value = str(path)
    shared = security.get_cloud_detector()
    for value in (31, 77):
        view = shared.configured(iou_threshold=0.45, image_size=320)
        view.detect(np.full((120, 160, 3), value, np.uint8))
        predictor = shared._model.predictor
        assert predictor.results is predictor.batch is predictor.dataset is predictor.plotted_img is None
        assert security.get_cloud_detector() is shared and shared.is_loaded
    hub.assert_called_once()
