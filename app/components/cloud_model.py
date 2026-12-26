"""Allow one operator-pinned checkpoint from the private Hugging Face Hub."""

from collections.abc import Callable, Mapping
from contextlib import contextmanager
import hashlib
import logging
from pathlib import Path
import threading
from typing import NamedTuple

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from src.contracts import ModelLoadError


class ModelPin(NamedTuple):
    repo_id: str
    filename: str
    revision: str
    sha256: str


PIN = ModelPin(
    "perkedelkentang/visionx-ai-weights",
    "yolo11n.pt",
    "cde91c3097d514e22a6a6c8a5f4d3d8fe730e3c0",
    "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
)
CLOUD_MODEL = "yolo11n.pt (Hugging Face private)"
NO_MODEL = "Select a model in settings. Add trusted weights to `models/` or configure [huggingface] in Streamlit Secrets."


class CloudModelError(ModelLoadError):
    """Only static, operator-safe messages may cross the Hub boundary."""


def _read_token() -> str:
    try:
        config = st.secrets["huggingface"]
    except (KeyError, FileNotFoundError, StreamlitSecretNotFoundError) as exc:
        if exc.__cause__ is None:
            raise CloudModelError("Cloud Model Not Configured. Set [huggingface] in Streamlit Secrets.") from None
        raise CloudModelError("Check the TOML syntax in Streamlit Secrets.") from None
    except Exception:
        raise CloudModelError("Cannot read Streamlit Secrets. Check TOML syntax and permissions.") from None

    if not isinstance(config, Mapping):
        raise CloudModelError("Use a [huggingface] table in Streamlit Secrets.")
    # Exact equality to the approved hex literals also enforces length and format.
    if config.get("repo_id") != PIN.repo_id or config.get("filename") != PIN.filename:
        raise CloudModelError("Check the approved Hugging Face repo_id and filename in Secrets.")
    if config.get("revision") != PIN.revision:
        raise CloudModelError("Set revision to the pinned 40-character commit in Secrets.")
    digest = config.get("sha256")
    if not isinstance(digest, str) or digest.lower() != PIN.sha256:
        raise CloudModelError("Set sha256 to the approved 64-character digest in Secrets.")
    token = config.get("token")
    if (not isinstance(token, str) or not token.isascii() or not token.isprintable()
            or not token or " " in token or token in {
                "PASTE_YOUR_READ_TOKEN_HERE", "OWNER_WILL_CONFIGURE_THIS_DIRECTLY_IN_STREAMLIT_SECRETS",
            }):
        raise CloudModelError("Configure a private repository read token in Streamlit Secrets.")
    return token


def configuration_issue() -> str | None:
    """Check the selector without opening a connection or retaining a credential."""
    try:
        _read_token()
    except CloudModelError as exc:
        return str(exc)
    return None


@contextmanager
def _private_transfer():
    # Retry diagnostics can include signed CDN URLs. Limit filtering to this
    # thread and transfer, leaving other sessions' logging settings intact.
    owner = threading.get_ident()

    def keep_other_threads(record: logging.LogRecord) -> bool:
        return record.thread != owner

    loggers = [logging.getLogger(name) for name in (
        "huggingface_hub.file_download", "huggingface_hub.utils._http",
        "httpx", "httpcore.http11", "httpcore.http2", "httpcore.connection",
    )]
    for logger in loggers:
        logger.addFilter(keep_other_threads)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(keep_other_threads)


def _download_error(exc: Exception) -> str:
    from httpx import TimeoutException
    from huggingface_hub.errors import (
        GatedRepoError, LocalEntryNotFoundError, RemoteEntryNotFoundError,
        RepositoryNotFoundError, RevisionNotFoundError,
    )

    if isinstance(exc, LocalEntryNotFoundError) and exc.__cause__ is not None:
        exc = exc.__cause__
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 401:
        return "Authentication failed. Check the read token in Streamlit Secrets."
    if status == 403 or isinstance(exc, GatedRepoError):
        return "Access denied. Grant read access to the private model repository."
    if isinstance(exc, RevisionNotFoundError):
        return "Pinned revision not found. Check the private repository commit."
    if isinstance(exc, RepositoryNotFoundError):
        return "Private repository unavailable. Check repository access and read permission."
    if status == 404 or isinstance(exc, RemoteEntryNotFoundError):
        return "Model file not found at the pinned revision."
    if isinstance(exc, (TimeoutException, TimeoutError)) or status in (408, 504):
        return "Connection timed out. Retry the model download."
    return "Check network access to Hugging Face and retry."


def download_verified(progress: Callable[[str], None]) -> Path:
    """Return the Hub snapshot path only after verifying its bytes on disk."""
    token = _read_token()
    from huggingface_hub import constants, hf_hub_download

    # A host can preload the SDK before app/main.py. Keep private transfers
    # on the Python transport covered by the log filters in that case too.
    if not constants.HF_HUB_DISABLE_XET:
        raise CloudModelError("Restart the server with HF_HUB_DISABLE_XET=1 before importing Hugging Face Hub.")

    progress("Downloading YOLO11n · Checking the Hugging Face cache")
    failure = None
    try:
        with _private_transfer():
            path = Path(hf_hub_download(
                repo_id=PIN.repo_id, filename=PIN.filename, revision=PIN.revision,
                token=token, repo_type="model", endpoint="https://huggingface.co",
            ))
    except Exception as exc:
        failure = _download_error(exc)
    if failure:
        # Discard the client's exception context, which can carry request headers.
        raise CloudModelError(f"Model Download Failed. {failure}")

    progress("Verifying Model Integrity")
    # Preserve the snapshot's .pt name even when it points to a hash-named blob.
    if path.name != PIN.filename:
        raise CloudModelError("Unsupported model file. Expected the pinned yolo11n.pt checkpoint.")
    if not path.is_file():
        raise CloudModelError("Model file missing from the Hub cache. Retry the download.")
    digest = hashlib.sha256()
    try:
        with path.open("rb") as checkpoint:
            for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        raise CloudModelError("Cannot read the checkpoint. Check Hub cache permissions.") from None
    if digest.hexdigest() != PIN.sha256:
        raise CloudModelError("Model Integrity Verification Failed. Check the pinned file and Hub cache.")
    return path
