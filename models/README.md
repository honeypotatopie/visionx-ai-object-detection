# Local model weights

VisionX AI uses the **YOLO11n detection model** published by [Ultralytics](https://github.com/ultralytics/ultralytics). The software and pretrained model are subject to [Ultralytics' AGPL-3.0 terms](https://www.ultralytics.com/license). VisionX AI's original code is [AGPL-3.0-only](../LICENSE). See the [model and software attributions](../ATTRIBUTIONS.md).

## Obtain and verify the checkpoint

1. Check the [YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/) for the detection variant. Download `yolo11n.pt` manually from the [official Ultralytics asset releases](https://github.com/ultralytics/assets/releases). Check the publisher, release and license. The checkpoint is excluded from this repository.
2. Place the file directly at `models/yolo11n.pt`. Keep the filename intact. Avoid links and subdirectories.
3. Before loading the model, run this command from the repository root in PowerShell.

   ```powershell
   Get-FileHash -Algorithm SHA256 -LiteralPath .\models\yolo11n.pt
   ```

   On Linux use `sha256sum models/yolo11n.pt`. On macOS use `shasum -a 256 models/yolo11n.pt`. Compare the entire digest against a trusted publisher checksum for that release when available. Stop on a mismatch. A local digest alone can detect later changes but cannot establish origin.

4. [Start the dashboard](../README.md#running-the-application) from the repository root and confirm the selected model. Stop the camera before switching models. Restart the server if replacing a file at the same path.

## Local loading policy

The dashboard lists local `.pt`, `.onnx`, `.engine` and `.tflite` files. The tested workflow uses `.pt`. Other formats may require separate runtimes or specific hardware. If the model list is empty, check the directory, extension and file permissions.

Setup does not fetch weights. The dashboard sets `YOLO_OFFLINE=True`, `YOLO_AUTOINSTALL=False` and `ULTRALYTICS_SAFE_LOAD=True` before loading Ultralytics. Only use operator-provided files you trust. Keep weights out of Git and commit only this guide in the directory.
