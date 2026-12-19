# Ground truth (hand-labelled) — Anika Afrin Toma

Five videos labelled by hand in **CVAT**, used to test how well the trackers keep IDs on real footage.
Every moving object has a box in every frame it is visible, and one ID for its whole life. Only objects that **move** are labelled, and a cyclist and their bicycle share one box.

| Video | Size, fps | Frames | Objects | Boxes |
|---|---|---|---|---|
| one-by-one-person-detection | 768×432, 10 | 1394 | 6 | 1090 |
| people-detection | 768×432, 12 | 596 | 7 | 467 |
| person-bicycle-car-detection | 768×432, 12 | 647 | 6 | 388 |
| store-aisle-detection | 720×404, 60 | 3921 | 6 | 13875 |
| street-pedestrian | 768×576, 25 | 100 | 7 | 564 |
| **Total** | | **6658** | **32** | **16384** |

## Files
* `main_videos/` — the five videos
* `gt_files/<video>_gt.txt` — the labels in **MOT 1.1** format, one line per box:
  `frame, id, x, y, width, height, visible(1), class(1), visibility(1.0)`
* `labels/<video>_labels.txt` — the CVAT label name of each video

## Tracker comparison on this ground truth
Our tracker (**rttrack**), ByteTrack and BoT-SORT on exactly the same YOLO11s detections (score ≥ 0.1), no clean-up, averaged over the 5 videos:

| Tracker | HOTA | IDF1 | ID switches (mean) | ID switches, store aisle | IDs created, store aisle | ms per frame |
|---|---|---|---|---|---|---|
| **rttrack (ours)** | 0.437 | 0.498 | 5 | **7** | **30** | 0.84 |
| ByteTrack | 0.430 | 0.490 | 6 | 19 | 61 | 0.68 |
| BoT-SORT | **0.506** | **0.561** | 5 | 18 | 57 | 6.15 |

rttrack beats ByteTrack at almost the same cost and keeps IDs far more stable in the crowded store aisle; BoT-SORT is more accurate but about 7× slower.
(MOTA is negative for all three because the raw trackers also follow objects that stand still, which this ground truth leaves out on purpose.)
