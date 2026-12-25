# Recording a VisionX demo

Aim for about two minutes. Use authorized media, hide notifications, close unrelated tabs and prepare a fresh session. Record the actual application. If using a virtual camera, label it clearly throughout that segment. Avoid showing device identifiers or personal file paths.

| Time | Show | Explain |
|---|---|---|
| 0–10 s | Project introduction | VisionX detects objects in still images, video and browser streams. Name the selected model. |
| 10–20 s | Home | Show the session overview and the shortcuts. Empty values are expected on a new session. |
| 20–35 s | Image | Upload a photo, run detection, compare original and annotated views, and inspect one confidence score. |
| 35–55 s | Video | Set frame stride and the frame cap. Start processing and show the progress, annotated preview and downloads. |
| 55–80 s | Live Webcam | Start the camera with permission. Let the model warm up. Point out dimensions, incoming FPS and completed FPS. |
| 80–100 s | Tracking | Follow an object ID between frames and find its matching crop. Show the activity log if a track changes. |
| 100–120 s | Live analytics | Compare current boxes, active IDs and cumulative totals. Stop the camera, filter Analytics and export a CSV. |

Before sharing, inspect every visible crop and the exported filenames. Report latency in the context of the machine, inference size and source. Leave processing failures visible or explain edits. Never substitute prefilled counters or simulated clicks for a successful operation.

The [README gallery](../README.md#application-screenshots) shows actual UI captures. Recreate them with Home after a detection, Image after inference, Video with its frame preview expanded, Live Webcam after warm-up, the tracked grid and activity log, and the live charts after enough samples arrive.
