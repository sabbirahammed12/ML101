# rttrack — our own real-time tracker

A light multi-object tracker written from scratch (NumPy + SciPy), in the style of SORT and ByteTrack. It takes the boxes a detector finds in each frame and links them into tracks, so every object keeps one ID.

| File | What it does |
|---|---|
| `kalman.py` | Kalman filter for one object: predicts where its box will be in the next frame |
| `tracker.py` | The tracker: matches predicted boxes to new detections, starts, keeps and ends tracks |

## How it works, every frame
1. **Predict** — each track's Kalman filter predicts its new box. State: box centre, aspect ratio, height and their speeds `[cx, cy, a, h, vcx, vcy, va, vh]`. The noise grows with box height, so near and far objects use the same settings.
2. **Match strong boxes** — confident detections (score ≥ 0.4) are matched to the predictions with the **Hungarian algorithm** on `1 − IoU` (+0.25 if the class differs). A pair is not allowed if the Mahalanobis distance is too large or the centre jumps more than 3.5 box heights.
3. **Match weak boxes** — tracks still unmatched get a second chance with low-score detections (0.1–0.4). This is ByteTrack's idea: a half-hidden object gives a weak box, and using it keeps the ID alive.
4. **Update and manage** — matched tracks are corrected by the Kalman filter. A new track needs 3 hits before it gets an ID (no ghost IDs from flicker). A lost track coasts on its prediction for up to 30 frames and can take back its ID. A new box that overlaps a live track (IoU > 0.45) is treated as a duplicate, not a new object.

Used by `pipeline.py` / `run_tracking.py` (real-time CPU pipeline): a detector thread works on the newest frame only, and between detections every box is moved with optical flow.

## Results
* **Real time on a CPU:** 59.7 FPS on average over all 10 videos on 2 CPU cores, no GPU — **2.16× real time** (with YOLO11n ONNX; see `RESULTS.md`).
* **Robust to bad detections** (ground-truth boxes with noise added):

| Detector noise | MOTA | IDF1 | ID switches |
|---|---|---|---|
| none | 0.996 | 0.998 | 0 |
| 40% of detections dropped | 0.986 | 0.891 | 2 |
| 1 false box per frame | 0.965 | 0.983 | 0 |
| 10% box jitter | 0.922 | 0.837 | 30 |

* **Against ByteTrack and BoT-SORT** on the same detections of our 5 hand-labelled videos: higher HOTA than ByteTrack (0.437 vs 0.430) at almost the same speed (0.84 ms per frame), and in the crowded store aisle only **7 ID switches vs 18–19**. BoT-SORT is more accurate (0.506) but about 7× slower.

**Limitations:** no appearance model and no camera-motion compensation, so objects that cross can swap IDs, and box jitter above about 10% causes swaps.
