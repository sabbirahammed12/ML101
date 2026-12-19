# Automatically annotated videos — Anika Afrin Toma

Six more videos labelled **automatically** with our Colab notebook (`support/auto_annotation/` in this branch):
YOLO11s finds the objects, MOG2 catches other moving things, BoT-SORT follows them, and a clean-up step joins broken tracks, fills short gaps and keeps only objects that move.
The result is written in CVAT's own formats, so it can be opened in CVAT and corrected.

| Video | Size, fps | Frames | Objects | Boxes |
|---|---|---|---|---|
| basketball-1 | 1920×1080, 60 | 477 | 2 | 653 |
| face-demographics-walking | 768×432, 12 | 732 | 7 | 527 |
| milk-bottling-plant | 1920×1080, 25 | 188 | 6 bottles | 575 |
| skiing | 1920×1080, 25 | 353 | 8 | 1037 |
| street_traffic | 1920×1080, 25 | 349 | 18 (13 people, 5 cars) | 3299 |
| vehicles | 3840×2160, 25 | 538 | 10 (8 cars, 2 trucks) | 2114 |
| **Total** | | **2637** | **51** | **8205** |

## Files (`Auto_Annotated_videos/<video>/`)
`Raw_video/` holds the original video, `Other_files/` the results:
* `<video>_gt.txt` (and the same file as `<video>.txt`) — labels in **MOT 1.1** format (same as `Dataset/gt_files`)
* `<video>_preview.mp4` — the video with the automatic boxes drawn on it
* `annotations.xml` — **CVAT for video 1.1** (tracks with keyframes, easy to correct in CVAT)
* `<video>_labels.txt` — label name for the CVAT task
* `<video>_objects.csv` — one row per object: name, first/last frame, boxes
* `<video>_summary.json` — settings and counts of the run

## How good is the automatic labelling?
Checked against the hand-made ground truth (`Dataset/`):

| Video | Objects found | Extra objects | Boxes found | Automatic boxes correct | HOTA | IDF1 |
|---|---|---|---|---|---|---|
| one-by-one-person | 6/6 | 0 | 98% | 100% | 0.89 | 0.99 |
| people | 7/7 | 0 | 89% | 100% | 0.73 | 0.94 |
| person-bicycle-car | 6/6 | 0 | 92% | 96% | 0.77 | 0.94 |
| store-aisle | 6/6 | 1 | 92% | 94% | 0.60 | 0.79 |
| street-pedestrian | 7/7 | 0 | 56% | 59% | 0.49 | 0.58 |

**All 32 of 32 objects found, 1 extra.** The street video scores lowest because its hand-drawn boxes are about 1.5× wider than the objects, so many correct boxes overlap less than 50%.
Automatic labels should still be checked by a person before they are used as test data.
