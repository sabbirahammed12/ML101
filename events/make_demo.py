"""Step 11 (event detection): draw zones, lines, counters and alerts onto a video.

This is the presentation piece: it plays the video with the zones and lines
drawn on it, boxes and IDs on every tracked object, running totals in the
corner, and a flashing banner whenever an event happens.

    python events/make_demo.py street gt          events are "perfect" (from GT)
    python events/make_demo.py street baseline     events as our tracker sees them
    python events/make_demo.py store baseline

Saves an .mp4 to events/out/demo_<video>_<label>.mp4 (ignored by git -- so for
the presentation, copy it out of events/out and attach or upload it directly).
"""

import os
import sys

import cv2

from config import VIDEOS
from detect_events import read_mot, find_events
from geometry import box_point

COLOURS = [(0, 0, 255), (0, 200, 0), (255, 0, 0),
           (0, 200, 255), (255, 0, 255), (255, 255, 0)]
BANNER_FRAMES = 20          # how many frames an event banner stays on screen


if len(sys.argv) < 3 or sys.argv[1] not in VIDEOS:
    print("Usage: python events/make_demo.py <video> <label>")
    print("videos:", ", ".join(VIDEOS))
    print("label: gt, or the folder name under reid/out/ (for example baseline)")
    sys.exit(1)

video = sys.argv[1]
label = sys.argv[2]
config = VIDEOS[video]

data_path = config["gt"] if label == "gt" else "reid/out/%s/%s.txt" % (label, video)
if not os.path.exists(data_path):
    print("File not found:", data_path)
    sys.exit(1)
if not os.path.exists(config["video"]):
    print("Video not found:", config["video"])
    sys.exit(1)

frames = read_mot(data_path)
first = min(frames)
last = max(frames)
events = find_events(frames, config)
# quick lookup: which events happened on exactly this frame?
events_by_frame = {}
for e in events:
    events_by_frame.setdefault(e["frame"], []).append(e)

cap = cv2.VideoCapture(config["video"])
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

os.makedirs("events/out", exist_ok=True)
out_path = "events/out/demo_%s_%s.mp4" % (video, label)
writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                         (width, height))

# running totals, and the banners currently on screen
totals = {"line_cross": 0, "zone_enter": 0, "zone_exit": 0, "zone_dwell": 0}
active_banners = []          # list of [text, frames_left]

frame_number = 0
while True:
    ok, picture = cap.read()
    if not ok:
        break
    frame_number += 1
    if frame_number < first or frame_number > last:
        writer.write(picture)          # outside the scored range: just copy it
        continue

    # zones
    for zone in config["zones"]:
        corners = [(int(x), int(y)) for x, y in zone["polygon"]]
        for i in range(len(corners)):
            cv2.line(picture, corners[i], corners[(i + 1) % len(corners)],
                     (255, 120, 0), 2)
        cv2.putText(picture, zone["name"], (corners[0][0] + 4, corners[0][1] + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 2)

    # lines
    for line in config["lines"]:
        a = (int(line["a"][0]), int(line["a"][1]))
        b = (int(line["b"][0]), int(line["b"][1]))
        cv2.line(picture, a, b, (0, 255, 255), 2)

    # boxes, IDs and the point we follow
    for obj_id, x, y, w, h in frames.get(frame_number, []):
        colour = COLOURS[obj_id % len(COLOURS)]
        cv2.rectangle(picture, (int(x), int(y)), (int(x + w), int(y + h)), colour, 2)
        cv2.putText(picture, "ID %d" % obj_id, (int(x), max(15, int(y) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
        px, py = box_point(x, y, w, h, config["point"])
        cv2.circle(picture, (int(px), int(py)), 3, (255, 255, 255), -1)

    # new events on this frame: update totals and start a banner
    for e in events_by_frame.get(frame_number, []):
        totals[e["type"]] += 1
        if e["type"] == "line_cross":
            text = "ID %d crossed %s (%s)" % (e["id"], e["name"], e["detail"])
        elif e["type"] == "zone_dwell":
            text = "ALERT: ID %d %s" % (e["id"], e["detail"])
        else:
            text = "ID %d %s %s" % (e["id"], e["type"].replace("zone_", ""), e["name"])
        active_banners.append([text, BANNER_FRAMES])

    # corner panel: running totals
    panel_lines = [
        "frame %d / %d" % (frame_number, last),
        "line crossings: %d" % totals["line_cross"],
        "zone enters: %d   exits: %d" % (totals["zone_enter"], totals["zone_exit"]),
        "dwell alerts: %d" % totals["zone_dwell"],
    ]
    cv2.rectangle(picture, (0, 0), (260, 18 + 20 * len(panel_lines)), (0, 0, 0), -1)
    for i, text in enumerate(panel_lines):
        cv2.putText(picture, text, (8, 20 + 20 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # event banners near the bottom, newest first, each fading out after a while
    still_active = []
    for i, (text, frames_left) in enumerate(active_banners):
        y = height - 15 - 22 * i
        cv2.rectangle(picture, (0, y - 16), (width, y + 6), (0, 0, 180), -1)
        cv2.putText(picture, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2)
        if frames_left - 1 > 0:
            still_active.append([text, frames_left - 1])
    active_banners = still_active

    writer.write(picture)

cap.release()
writer.release()
print("%s / %s: wrote %d frames (frames %d-%d had zones/events drawn) -> %s"
      % (video, label, frame_number, first, last, out_path))
print("totals:", totals)