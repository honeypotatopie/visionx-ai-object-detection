# Security and privacy

VisionX is a local portfolio application. A public source repository does not make a running dashboard safe for anonymous uploads. Bind a local demo to loopback. Before remote use, provide access controls, request and resource limits, HTTPS, and an isolated processing environment.

## Uploaded media

| Input | Application checks |
|---|---|
| Image | JPEG, PNG, WebP or BMP extension, up to 15 MiB, allowed Pillow decoder, maximum 4096 pixels per side and 16,777,216 pixels |
| Video | MP4, AVI, MOV, MKV or WebM extension, up to 100 MiB, readable OpenCV capture, reported dimensions up to 3840 × 2160, reported duration up to 120 seconds when known |
| Processing | A maximum of 300 sampled video frames per run, initially 120. Frame stride defaults to 2. |

Image dimensions are checked before EXIF orientation and RGB conversion. The uploader filename is sanitized for display. Video processing uses a generated directory and a fixed input basename with a validated suffix. The writer closes before the output is read and before temporary directory cleanup. The browser can preview MP4 or WebM before the server-side metadata check. Container metadata may be missing or inaccurate. Sampling limits the number of processed frames, not the total decoded bytes or wall time. Native media libraries still parse untrusted content.

CSV exports prefix a single quote on source names and class labels that look like spreadsheet formulas. JSON preserves the original structured result. Review both for identifying information before sharing.

## Model trust

Use only local detection weights of known provenance. Check the distributor, version and published digest when available. Filename checks cannot establish a model's trustworthiness. The dashboard resolves names inside `models/` and rejects paths that escape it. It sets `YOLO_OFFLINE=True`, `YOLO_AUTOINSTALL=False` and `ULTRALYTICS_SAFE_LOAD=True`. These settings do not sandbox model execution. Restart after replacing a model to clear cached resources. See [model setup](../models/README.md).

## Cameras and sessions

- The browser grants access to video. Frames travel to the Streamlit server for inference. The live processing path does not record a video file. Stop the camera and close the browser session when finished.
- `VISIONX_ALLOW_HOST_CAMERA=1` enables the separate server camera option, which also requires UI confirmation. Leave it unset on shared hosts.
- By default ICE servers are empty. `VISIONX_ICE_SERVERS` accepts a JSON list of server objects with a `urls` field. Browser peers receive this configuration. Use short-lived credentials if deploying a TURN relay. Keep permanent secrets outside source control.
- Session memory can include source names, timestamps, boxes, crops, uploaded content and annotated results. **Stop Camera** clears live crops. **Reset live session** clears live counters, tracks and events while retaining history. **Reset Session Data** clears recorded results across sources. Remove uploader selections and close the session separately. Downloaded files and browser caches are outside these controls.

## Before publishing

Review tracked and untracked paths, staged changes, all local refs and screenshot pixels. Exclude secrets, environment files, credential files, local weights, reference archives, private media, browser profiles and logs. Ignore rules only affect untracked paths. Run a secret scanner on the exact publication candidate and review matches privately. If a secret is discovered, notify its owner and plan revocation separately. History cleanup needs explicit coordination.
