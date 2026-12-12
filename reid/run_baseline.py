"""Step 3: run the standard tracker (YOLO11n + ByteTrack) as our BASELINE.

Run from the project folder and give a short video name:
    python reid/run_baseline.py street

It saves the tracker's answer in MOT format (one line per box):
    frame, id, x, y, w, h, confidence, -1, -1, -1
to reid/out/baseline/<name>.txt, then prints a short summary and the speed.
"""

import os
import sys
import time
from ultralytics import YOLO   # the detector + tracker library we installed

# short name -> (video file, which object classes to look for)
# COCO class numbers: 0 = person, 1 = bicycle, 2 = car
VIDEOS = {
    "street":   ("videos/street-pedestrians-768x576.avi", [0]),
    "people":   ("videos/people-detection.mp4", [0]),
    "pbc":      ("videos/person-bicycle-car-detection.mp4", [0, 1, 2]),
    "store":    ("videos/store-aisle-detection.mp4", [0]),
    "onebyone": ("videos/one-by-one-person-detection.mp4", [0]),
}

# ---- read the video name typed after the script name ----
if len(sys.argv) < 2 or sys.argv[1] not in VIDEOS:
    print("Usage: python reid/run_baseline.py <name>")
    print("Names:", ", ".join(VIDEOS))
    sys.exit(1)

name = sys.argv[1]
video_path, class_ids = VIDEOS[name]

# The first time, this downloads the small model file yolo11n.pt (about 5 MB).
# Our .gitignore skips *.pt, so it will never be committed.
model = YOLO("yolo11n.pt")

os.makedirs("reid/out/baseline", exist_ok=True)
out_path = "reid/out/baseline/%s.txt" % name

lines = []            # one text line per tracked box
frame_number = 0      # we count frames from 1, like the GT files
start_time = time.perf_counter()

# stream=True gives us the frames one at a time, in order. The tracker
# remembers earlier frames, which is how it keeps the same ID on an object.
results = model.track(
    source=video_path,
    tracker="bytetrack.yaml",   # ByteTrack, settings shipped with Ultralytics
    classes=class_ids,
    conf=0.25,                  # ignore detections below 25 % confidence
    stream=True,
    verbose=False,
)

for result in results:
    frame_number += 1
    boxes = result.boxes
    # If nothing is being tracked in this frame, there is no ID list.
    if boxes is None or boxes.id is None:
        continue

    ids = boxes.id.int().tolist()
    corners = boxes.xyxy.tolist()     # x1, y1, x2, y2 of each box
    confidences = boxes.conf.tolist()

    for i in range(len(ids)):
        x1, y1, x2, y2 = corners[i]
        width = x2 - x1
        height = y2 - y1
        lines.append("%d,%d,%.2f,%.2f,%.2f,%.2f,%.3f,-1,-1,-1"
                     % (frame_number, ids[i], x1, y1, width, height,
                        confidences[i]))

seconds = time.perf_counter() - start_time

with open(out_path, "w") as f:
    f.write("\n".join(lines) + "\n")

different_ids = set()
for line in lines:
    different_ids.add(line.split(",")[1])

print("video: %s" % video_path)
print("frames processed: %d" % frame_number)
print("tracked boxes: %d, different IDs: %d" % (len(lines), len(different_ids)))
print("time: %.1f s  ->  %.1f frames per second" % (seconds, frame_number / seconds))
print("saved to:", out_path)