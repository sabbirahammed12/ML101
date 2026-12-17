# Auto Annotations: Detection + Tracking on Short Video Clips

Automatic object annotations for 6 videos (basketball-1, face-demographics-walking, milk-bottling-plant, skiing, street_traffic, vehicles), in CVAT video 1.1 and MOT 1.1 formats, plus a comparison of two detector/tracker pairs.

## Result

Best pair: **YOLO12 + OC-SORT**. Both pairs were scored against my own hand-drawn CVAT boxes (street_traffic and skiing). Quick test length: 10 seconds per video.

| Rank | Detector | Tracker | HOTA | MOTA | IDF1 | ID switches | My boxes found % | Auto boxes correct % | My objects found | Extra objects | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | YOLO12 | OC-SORT | 61.5 | 31.5 | 65.0 | 5 | 87.4 | 61.1 | 23 of 24 | 11 | 22.9 |
| 2 | YOLO12 | ByteTrack | 56.0 | 30.2 | 65.9 | 9 | 85.4 | 60.8 | 22 of 24 | 11 | 24.1 |

![comparison](comparison_chart.png)

## Files (all in one folder, no subfolders)

For each video `<video>`:
- `<video>_CVAT_annotations.xml` : CVAT for video 1.1 annotations
- `<video>_MOT_gt.txt` : MOT 1.1 boxes (gt/gt.txt)
- `<video>_MOT_labels.txt` : MOT 1.1 labels (gt/labels.txt)
- `<video>_preview.mp4` : video with the auto boxes drawn on it

Results: `comparison_summary.csv`, `comparison_per_video.csv`, `comparison_chart.png`.

## Notes

- Label name = video name (one class per video).
- Frame numbers: MOT starts at 1, CVAT XML starts at 0.
