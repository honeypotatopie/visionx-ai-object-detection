# Security and privacy

Bind a local demo to loopback. Before remote use, provide access controls, request and resource limits, HTTPS, and an isolated processing environment. A private model repository controls checkpoint access. The deployed dashboard needs its own access policy for uploads and inference.

## Uploaded media

| Input | Application checks |
|---|---|
| Image | JPEG, PNG, WebP or BMP extension, up to 15 MiB, allowed Pillow decoder, maximum 4096 pixels per side and 16,777,216 pixels |
| Video | MP4, AVI, MOV, MKV or WebM extension, up to 100 MiB, readable OpenCV capture, reported dimensions up to 3840 × 2160, reported duration up to 120 seconds when known |
| Processing | A maximum of 300 sampled video frames per run, initially 120. Frame stride defaults to 2. |

Image dimensions are checked before EXIF orientation and RGB conversion. The uploader filename is sanitized for display. Video processing uses a generated directory and a fixed input basename with a validated suffix. The writer closes before the output is read and before temporary directory cleanup. The browser can preview MP4 or WebM before the server-side metadata check. Container metadata may be missing or inaccurate. Sampling limits the number of processed frames, not the total decoded bytes or wall time. Native media libraries still parse untrusted content.

CSV exports prefix a single quote on source names and class labels that look like spreadsheet formulas. JSON preserves the original structured result. Review both for identifying information before sharing.

## Model trust

Use detection weights of known provenance. Check the distributor, version and published digest when available. The dashboard resolves local names inside `models/` and rejects paths that escape it. It sets `YOLO_OFFLINE=True`, `YOLO_AUTOINSTALL=False` and `ULTRALYTICS_SAFE_LOAD=True`. These settings do not sandbox model execution. Restart after replacing a local model to clear cached resources.

The [private Hub option](../models/README.md#hugging-face-private-model-setup) accepts one pinned repository, checkpoint, revision and SHA-256. Only the server reads the scoped credential from Streamlit Secrets. The detector receives a verified filesystem path. Download failures use fixed messages and never trigger an automatic fallback. Protect the server's cache and restrict its writers. Revoking a credential does not revoke already cached weights.

## Predictor memory and session data

Ultralytics reuses its predictor between calls. Its last batch, results and NumPy input loader can keep the original frame alive after a stream ends. For local and cloud inference, VisionX copies the detection fields and timings it needs, then detaches the predictor's `batch`, `results`, `dataset` (including the loader's reference to `im0`) and `plotted_img` if present. The same cleanup runs when prediction or parsing raises an exception. The prediction lock covers extraction and cleanup, so the next user cannot start a prediction on that model during cleanup.

The model weights remain loaded. Annotation and tracking use the caller's frame and extracted detections. Session history, crops and downloadable outputs have their own lifetimes described below. Releasing these predictor references does not guarantee erasure of copies in process memory, native allocators, transport buffers, the browser or operating-system caches.

## Cameras and sessions

- The browser grants access to video. Frames travel to the Streamlit server for inference. The live processing path does not record a video file. Stop the camera and close the browser session when finished.
- `VISIONX_ALLOW_HOST_CAMERA=1` enables the separate server camera option, which also requires UI confirmation. Leave it unset on shared hosts.
- By default ICE servers are empty. `VISIONX_ICE_SERVERS` accepts a JSON list of server objects with a `urls` field. Browser peers receive this configuration. Use short-lived credentials if deploying a TURN relay. Keep permanent secrets outside source control.
- Session memory can include source names, timestamps, boxes, crops, uploaded content and annotated results. **Stop Camera** clears live crops. **Reset live session** clears live counters, tracks and events while retaining history. **Reset Session Data** clears recorded results across sources. Remove uploader selections and close the session separately. Downloaded files and browser caches are outside these controls.

## Before publishing

Review tracked and untracked paths, staged changes, all local refs and screenshot pixels. Exclude secrets, environment files, credential files, local weights, reference archives, private media, browser profiles and logs. Ignore rules only affect untracked paths. Run a secret scanner on the exact publication candidate and review matches privately. If a secret is discovered, notify its owner and plan revocation separately. History cleanup needs explicit coordination.
