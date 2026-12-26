# Model weights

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

Local development needs no Streamlit Secrets. If both sources are available, the selector defaults to local weights on first use. Choose the private option explicitly to switch sources.

## Hugging Face Private Model Setup

The owner has already uploaded this checkpoint. To reproduce the deployment, create a **private model** repository named `perkedelkentang/visionx-ai-weights` on Hugging Face. Upload the verified `yolo11n.pt` at the repository root. Record the full commit ID and check the digest against the trusted source file. Keep the weights outside GitHub.

1. Create a [fine-grained read token](https://huggingface.co/docs/hub/security-tokens) scoped to this private model repository. Keep write permission disabled.
2. Open **Streamlit Community Cloud → Manage app → Settings → Secrets**. Add this table once, preserving other settings. Replace the placeholder only in the [Streamlit Secrets editor](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management). Save the settings. Keep credentials out of code, logs, chat and Git.

   ```toml
   [huggingface]
   repo_id = "perkedelkentang/visionx-ai-weights"
   filename = "yolo11n.pt"
   revision = "cde91c3097d514e22a6a6c8a5f4d3d8fe730e3c0"
   token = "PASTE_YOUR_READ_TOKEN_HERE"
   sha256 = "0EBBC80D4A7680D14987A577CD21342B65ECFD94632BD9A8DA63AE6417644EE1"
   ```

3. Review and merge the implementation into the deployed `main` branch. Use `app/main.py` as the entry point. Retain `requirements.txt` and the root `packages.txt` with `libgl1` and `libglib2.0-0t64` for OpenCV. Redeploy and check the build logs for dependency or import failures.
4. Select **yolo11n.pt (Hugging Face private)**. **Cloud Model Available** means the settings passed local validation. Run Image Detection with a small image. Look for **Model Ready** and check the output. Test Video Detection with a short clip. On Live Webcam, click **Load YOLO11n** if prompted, then **Start Camera**. Allow browser access over HTTPS and verify returned frames, tracking, stop and reconnect. Local webcam observations and mocked tests do not establish cloud performance or connectivity.

### Cache and recovery

The [Hub client](https://huggingface.co/docs/huggingface_hub/package_reference/file_download) uses its native server cache. Keep the cache private and outside the checkout. A fresh instance may need to download again. The loader reads the checkpoint in 1 MiB chunks, checks its SHA-256 and initializes YOLO only on a match. Streamlit reuses the loaded detector per process and pin. Each stream owns a separate tracker.

- If the cloud option is absent, check the TOML section, placeholder replacement and exact pins. Local weights remain available without Secrets.
- The entry point disables Xet before the Hub SDK imports so private downloads use the filtered Python transport. If a host preloads the SDK with Xet enabled, VisionX blocks the transfer. Set `HF_HUB_DISABLE_XET=1` in the server environment before process startup and restart. The [Hub reads environment variables at import time](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables).
- If access fails or the token expires, create a replacement with read access to this repository, update Secrets, revoke the old credential and restart. A warm disk cache can serve the exact revision without authenticating again. Verify new permissions on a cold instance.
- If integrity verification fails, stop and check the pinned commit and file against the original trusted digest. Rebuild with a fresh cache after resolving the cause. Never accept the observed digest automatically. A deliberate model update requires a reviewed change to the [code pin](../app/components/cloud_model.py), tests and Secrets together.
