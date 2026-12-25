# Development guide

## Environment

Run commands from the repository root. The local reference environment is Windows, CPython 3.14.2 and CPU PyTorch. Use a separate virtual environment. Avoid Python 3.14.1 with torchvision 0.29.2. Package availability on other platforms depends on compatible binary wheels.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app/main.py --server.address 127.0.0.1
```

On POSIX shells activate with `source .venv/bin/activate`. If activation is unavailable, call the environment's Python executable directly. Follow [model setup](../models/README.md) before running inference.

The single requirements file keeps the existing install workflow for the application, tests and benchmark tools. It specifies ranges. For a reproducibility report record the interpreter, OS, processor, model provenance and resolved package versions. Review any local paths or credentials before sharing environment reports.

| Component | Verified local version |
|---|---|
| Ultralytics / torch / torchvision | 8.4.236 / 2.15.0 / 0.29.2 |
| OpenCV / Pillow / NumPy | 5.1.0.95 / 13.0.0 / 2.5.5 |
| Streamlit / streamlit-webrtc | 1.68.0 / 0.79.1 |
| PyAV / aiortc / lap | 19.1.0 / 1.18.0 / 0.5.14 |
| pandas / Plotly | 3.1.2 / 7.2.0 |
| pytest / psutil | 9.2.0 / 7.2.2 |

The dashboard styles the current WebRTC component's same-origin frame. Verify controls, keyboard access and video sizing before changing Streamlit or streamlit-webrtc. ByteTrack uses Ultralytics and lap. Verify per-stream ID isolation after tracker updates. The optional profiling server instruments aiortc in its own process and samples memory with psutil.

## Project workflow

The computer vision work covers detection and media processing in `src/`. Dashboard and analytics changes span `app/` and `src/analytics.py`. Coordinate changes to `src/contracts.py`, integration tests and documentation across both areas.

1. Reproduce the issue on the relevant page. Check session state and distinguish source, inference and display dimensions.
2. Keep UI changes under `app/` and shared processing in `src/`. Keep Streamlit calls on the UI thread. Update contract tests if result fields change.
3. For media changes, verify the [color and data boundaries](architecture.md). Avoid running model inference from a metrics timer.
4. Run the suite and exercise affected pages with local weights. For timing changes repeat the [browser benchmark](performance.md) using the same input and settings.

## Checks

```shell
python -m pytest -q -ra
python -m pytest tests/test_dashboard.py -q
python -m pytest tests/test_live.py -q -ra
python -m compileall -q app src tests tools
python -m pip check
git diff --check
git diff --cached --check
```

Pytest discovery starts at `tests/`. It excludes independent suites inside local reference projects. Tests include detector doubles, contract checks, real media decoding, Streamlit AppTest and local YOLO integration. The real inference fixture requires both local weights and the packaged Ultralytics bus photo. Review skipped tests. AppTest substitutes the unavailable WebRTC session manager and cannot prove browser capture.

In Chrome, check navigation, file replacement, corrupt input, preview, filtering and downloads. Start and stop the camera, reconnect, try tracking off, reset live counters and change pages. Compare incoming and completed FPS. Test denied permissions, a narrow phone viewport and a tablet layout separately. A virtual source validates transport but physical devices need their own test.

## Git workflow

Use a focused feature branch based on `develop` and open a pull request back to `develop`. Review the complete working tree, including untracked paths, before selecting files. Verify the proposed diff and asset sizes. Keep local weights, archives, environment settings, browser profiles and private footage out of Git. See the [publishing checks](security.md).
