# VisionX detection and tracking audit

## Reference inspected

The local archive `references/PaddleDetection-release-2.9.zip` contained 2,487 entries under `PaddleDetection-release-2.9/`. Python ZipFile checked every entry without a CRC failure. The SHA-256 digest was `bc4e6aff2c276b07be65cce1aaeb6d7fdf878ce63db5a369d39e0e209379f3e6`. The archive includes Apache License 2.0. VisionX uses the engineering concepts below with the installed Ultralytics implementation. The reference files are neither imported nor redistributed by this change.

All paths in the table are relative to the archive root.

| Reference | Observed behavior |
| --- | --- |
| `configs/ppyoloe/README.md`, `configs/ppyoloe/_base_/ppyoloe_plus_reader.yml` lines 32–39 | This PP-YOLOE+ test reader resizes without preserving aspect ratio, configures NormalizeImage with norm_type none and permutes axes. |
| `configs/yolox/README.md`, `configs/yolox/_base_/yolox_reader.yml` lines 36–43 | The YOLOX test reader keeps the aspect ratio, pads to 640 with 114 and permutes axes. |
| `deploy/python/preprocess.py` lines 36–40, 117–153, 273–306 and 362–412 | Model-specific decode, RGB conversion, resize metadata, optional scaling and letterbox padding. |
| `ppdet/modeling/heads/ppyoloe_head.py` lines 532–551, `ppdet/modeling/heads/yolo_head.py` lines 404–415, `ppdet/modeling/layers.py` lines 511–577 | Both heads rescale coordinates and invoke configured NMS. The multiclass wrapper dispatches to the underlying NMS operator. |
| `configs/mot/bytetrack/README_cn.md`, `configs/mot/bytetrack/bytetrack_yolox.yml` lines 42–63 | ByteTrack via JDETracker with use_byte enabled. The English README here is a short placeholder. |
| `ppdet/modeling/mot/tracker/jde_tracker.py` lines 152–315 | Class-wise association, recovery by IoU with weaker detections, confirmation, reactivation, lost and removed states. |
| `ppdet/metrics/map_utils.py`, `coco_utils.py` and `mot_metrics.py` in the same folder | Detection precision and recall, AP aggregation and COCOeval. MOTAccumulator uses IoU distances and reports MOTA, IDF1 and switches. The KITTI evaluator also computes F1. |

## VisionX pipeline

PIL corrects EXIF orientation and decodes uploads as RGB. ImageProcessor converts RGB to BGR once. OpenCV video and PyAV bgr24 frames already supply BGR. Live frames are only downscaled above a 1280-pixel long edge. In Ultralytics 8.4.236, `engine/predictor.py` handles stride-aware letterboxing, BGR to RGB and floating-point scaling by 255. The detection predictor applies NMS using the requested confidence and IoU, then maps xyxy coordinates back to the supplied frame. VisionX clamps coordinates and uses the same pixels for display and crops. There is no additional Paddle preprocessing, normalization or inverse scaling.

The tracker uses public BYTETracker.update with Boxes. Results are mapped by the original detection index. All accepted YOLO boxes remain visible. Only confirmed tracks receive IDs and cards. Ultralytics processes scores at or above the high threshold in the first pass. Scores above 0.10 and below that threshold can maintain an existing visible track through IoU. They cannot initialize or independently revive a lost track. A track can expire after 30 processed frames. The UI locks the association threshold during streaming and allows the YOLO confidence to change on the next inference.

## Tracking experiment

The same 66 frames were replayed through the installed ByteTrack implementation for each threshold. A 360 × 480 version of the bundled bus image moved on a 640 × 480 black canvas with horizontal origin `int(140 + 55 * sin(i * pi / 24))`. Frames 20–31 included a 100 × 165 black patch starting at the image's left edge at y=160. Frames 45–51 used 28% brightness. YOLO11n predictions at 640 and IoU 0.45 were cached in memory at confidence 0.10, then filtered consistently for each row.

| Detection cutoff | First pass and new ID | Boxes | Matched boxes | Second pass matches | Distinct IDs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 0.25 | 323 | 300 | 0 | 10 |
| 0.25 | 0.40 | 323 | 298 | 8 | 8 |
| 0.25 | 0.50 | 323 | 286 | 15 | 8 |
| 0.10 | 0.25 | 380 | 305 | 3 | 9 |
| 0.10 | 0.40 | 380 | 311 | 19 | 7 |

The 0.40 default enables both passes at the existing 0.25 detection cutoff with two fewer matched boxes than the previous setting. A more conservative new-ID threshold can leave weak objects without IDs. The bus retained ID 1 throughout this experiment. Distinct IDs alone cannot measure identity switches. There is no labeled validation split or ground-truth trajectory file for this scene. Detection AP, F1, MOTA, IDF1 and switch counts remain unmeasured.

## Operational checks

- Run `python -m pytest -q` for the VisionX suite. Test discovery starts at `tests/` so the extracted reference project's independent Paddle tests are outside this suite.
- Run `python -m tools.benchmark_live 640` for 5 warm-up and 60 measured callbacks on the bundled image. Repeat in a fresh process for each size. Process RSS is sampled after callbacks if psutil is available. This includes the Python runtime and loaded libraries and can miss short peaks.
- For browser verification, grant permission on localhost, move an object, observe its ID and crop, change confidence, reset, stop, and reconnect. The video and cards should disappear on stop. Verify permission denial in a fresh profile. The browser trial used a virtual source. The project owner later [checked detection, tracking and navigation on a physical laptop camera](performance.md#physical-laptop-webcam-validation). Remote ICE connectivity requires separate testing.

## Detection quality checks

The repository has no labeled validation split. Use the bundled Ultralytics `bus.jpg` as a smoke test only. Compare 0.25 against 0.95 to see missed detections. Compare the original against a deliberately distorted 320 × 240 version to inspect the false dog label around the partly visible pedestrian. Results vary with weights and backend. Preserve aspect ratio in normal use.

Run `python -m pytest -s tests/test_live.py -k false_positive` to reproduce the confidence check. With the local YOLO11n weights, Ultralytics 8.4.236 and a 640 input size, the default returned one bus and four people. At 0.10 an extra skateboard was reported near a shoe. At 0.95 even the bus was missed. With IoU raised to 0.90 an additional person box appeared. Strong horizontal blur removed all detections in this example.

Collect consented, labeled examples from target cameras covering distance, low light, motion blur, overlaps, partial occlusions, empty scenes and small objects. Include class labels and tight boxes, keep clips from the same scene in one split, and reserve a held-out test split. Measure per-class precision, recall, F1, mAP@50 and mAP@50:95 before changing defaults. Confidence alone cannot establish accuracy.
