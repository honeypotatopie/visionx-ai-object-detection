# Models Directory

Store local YOLO weight files (such as `yolo11n.pt` or `yolov8n.pt`) in this directory during local development and testing.

## Rules

- **Do not commit model weights** (`.pt`, `.pth`, `.onnx`, `.engine`, `.tflite`, `.weights`) to Git. All weight files in this folder are excluded by `.gitignore`.
- **Do not download weights automatically during project setup.** `ObjectDetector` in `src/detector.py` should load weights explicitly when invoked at runtime.
- Keep this `README.md` tracked so the directory exists for all contributors.
