"""Step 7 (event detection): draw the lines, zones and boxes on one video frame.

Use it to CHECK that the lines and zones in events/config.py sit in the right
place, and to make a picture for your report.

Run from the project folder:
    python events/preview_frame.py street gt            busiest frame of the GT
    python events/preview_frame.py street gt 73         frame number 73
    python events/preview_frame.py store baseline 1673  tracker output instead of GT

What you see:
  yellow line       a counting line (its two direction names are printed on it)
  blue outline      a zone
  coloured boxes    the objects, with their IDs
  white dot         the single point of each box that the events use
Saved to events/out/ (that folder is ignored by git).
"""

import os
import sys

import cv2

from config import VIDEOS
from detect_events import read_mot
from geometry import box_point

COLOURS = [(0, 0, 255), (0, 200, 0), (255, 0, 0),
           (0, 200, 255), (255, 0, 255), (255, 255, 0)]


def get_frame(video_path, frame_number):
    """Return the picture at frame_number (counting from 1), or None."""
    cap = cv2.VideoCapture(video_path)
    picture = None
    for i in range(frame_number):
        ok, picture = cap.read()
        if not ok:
            picture = None
            break
    cap.release()
    return picture


if len(sys.argv) < 3 or sys.argv[1] not in VIDEOS:
    print("Usage: python events/preview_frame.py <video> <label> [frame]")
    print("videos:", ", ".join(VIDEOS))
    print("label: gt, or the folder name under reid/out/ (for example baseline)")
    sys.exit(1)

video = sys.argv[1]
label = sys.argv[2]
config = VIDEOS[video]

if label == "gt":
    data_path = config["gt"]
else:
    data_path = "reid/out/%s/%s.txt" % (label, video)
if not os.path.exists(data_path):
    print("File not found:", data_path)
    sys.exit(1)
frames = read_mot(data_path)

if len(sys.argv) >= 4:
    frame_number = int(sys.argv[3])
else:
    frame_number = max(frames, key=lambda f: len(frames[f]))   # busiest frame

picture = get_frame(config["video"], frame_number)
if picture is None:
    print("Could not read frame", frame_number, "of", config["video"])
    sys.exit(1)

# zones: a blue outline
for zone in config["zones"]:
    corners = [(int(x), int(y)) for x, y in zone["polygon"]]
    for i in range(len(corners)):
        cv2.line(picture, corners[i], corners[(i + 1) % len(corners)],
                 (255, 120, 0), 2)
    cv2.putText(picture, zone["name"], (corners[0][0] + 4, corners[0][1] + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 120, 0), 2)

# lines: yellow, with the two direction names
for line in config["lines"]:
    a = (int(line["a"][0]), int(line["a"][1]))
    b = (int(line["b"][0]), int(line["b"][1]))
    cv2.line(picture, a, b, (0, 255, 255), 2)
    cv2.putText(picture, "%s: plus = %s, minus = %s"
                % (line["name"], line["plus"], line["minus"]),
                (a[0] + 6, a[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 255), 1)

# objects: box, ID and the event point
for obj_id, x, y, w, h in frames.get(frame_number, []):
    colour = COLOURS[obj_id % len(COLOURS)]
    cv2.rectangle(picture, (int(x), int(y)), (int(x + w), int(y + h)), colour, 2)
    cv2.putText(picture, "ID %d" % obj_id, (int(x), max(15, int(y) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    px, py = box_point(x, y, w, h, config["point"])
    cv2.circle(picture, (int(px), int(py)), 4, (255, 255, 255), -1)

os.makedirs("events/out", exist_ok=True)
out_path = "events/out/preview_%s_%s_frame%d.png" % (video, label, frame_number)
cv2.imwrite(out_path, picture)
print("frame %d, %d objects -> %s"
      % (frame_number, len(frames.get(frame_number, [])), out_path))