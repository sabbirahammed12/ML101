"""Step 9 (event detection): which errors are caused by broken IDs?

Event detection follows ONE ID over time (to see it cross a line or enter a
zone). When the tracker breaks an ID into two pieces, events get lost or
duplicated. To measure how much that matters we make an "oracle" version of
the tracker's output: the SAME boxes, but every box that matches a ground-truth
object gets that object's correct ID. Boxes that match nothing keep a unique
ID of their own (they stay false detections). Missed detections stay missed.

If events get much better with the oracle, broken IDs are the problem.
If they stay bad, missed or wrong detections are the problem.

    python events/make_oracle.py street baseline
    python events/compare_events.py street oracle

Writes reid/out/oracle/<video>.txt (that folder is ignored by git).
"""

import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from config import VIDEOS
from detect_events import read_mot

IOU_THRESHOLD = 0.5


def iou_of(a, b):
    """Overlap of two boxes (id, x, y, w, h): intersection area / union area."""
    ax2, ay2 = a[1] + a[3], a[2] + a[4]
    bx2, by2 = b[1] + b[3], b[2] + b[4]
    inter_w = min(ax2, bx2) - max(a[1], b[1])
    inter_h = min(ay2, by2) - max(a[2], b[2])
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    return inter / (a[3] * a[4] + b[3] * b[4] - inter)


if len(sys.argv) < 3 or sys.argv[1] not in VIDEOS:
    print("Usage: python events/make_oracle.py <video> <label of the tracker output>")
    print("videos:", ", ".join(VIDEOS))
    sys.exit(1)

video = sys.argv[1]
label = sys.argv[2]
source_path = "reid/out/%s/%s.txt" % (label, video)
if not os.path.exists(source_path):
    print("Tracker output not found:", source_path)
    sys.exit(1)

gt_frames = read_mot(VIDEOS[video]["gt"])
tracker_frames = read_mot(source_path)

lines = []
relabelled = 0
total = 0
for frame in sorted(tracker_frames):
    preds = tracker_frames[frame]
    gts = gt_frames.get(frame, [])
    new_id = {}                                  # position in preds -> new ID
    if len(gts) > 0:
        cost = np.ones((len(gts), len(preds)))
        for g in range(len(gts)):
            for p in range(len(preds)):
                cost[g, p] = 1.0 - iou_of(gts[g], preds[p])
        rows, cols = linear_sum_assignment(cost)
        for g, p in zip(rows, cols):
            if 1.0 - cost[g, p] >= IOU_THRESHOLD:
                new_id[p] = gts[g][0]            # use the correct GT ID
    for p in range(len(preds)):
        obj_id, x, y, w, h = preds[p]
        total += 1
        if p in new_id:
            obj_id = new_id[p]
            relabelled += 1
        else:
            obj_id = 100000 + obj_id             # unmatched: stays a false detection
        lines.append("%d,%d,%.2f,%.2f,%.2f,%.2f,1,-1,-1,-1" % (frame, obj_id, x, y, w, h))

os.makedirs("reid/out/oracle", exist_ok=True)
out_path = "reid/out/oracle/%s.txt" % video
with open(out_path, "w") as f:
    f.write("\n".join(lines) + "\n")
print("%s: %d of %d tracker boxes matched a GT object and got its correct ID"
      % (video, relabelled, total))
print("saved", out_path)