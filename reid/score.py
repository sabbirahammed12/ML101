"""Step 4: score a tracker's output against the ground truth (GT).

Usage:
    python reid/score.py selftest            check the scorer on tiny made-up data
    python reid/score.py street baseline     score reid/out/baseline/street.txt

The second word is the video's short name, the third is the folder name
(the "label") under reid/out/ where the tracker saved its answer.

We only score the frames from the first to the last frame that has a GT
box, because outside that range nobody wrote down the correct answer.

Numbers printed (IoU = how much a tracker box overlaps a GT box, 0 to 1;
a pair counts as a hit when IoU >= 0.5):
    missed       GT boxes the tracker did not find
    false alarms tracker boxes that match no GT box
    ID switches  a GT object gets a different tracker ID than before
    MOTA         1 - (missed + false alarms + ID switches) / GT boxes
    IDF1         how consistently ONE tracker ID follows ONE real object
                 (1.0 = perfect; ID breaks and swaps push it down)
"""

import os
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment   # best one-to-one pairing

IOU_THRESHOLD = 0.5

GT_FILES = {
    "street":   "Dataset/gt_files/street-pedestrian_gt.txt",
    "people":   "Dataset/gt_files/people-detection_gt.txt",
    "pbc":      "Dataset/gt_files/person-bicycle-car-detection_gt.txt",
    "store":    "Dataset/gt_files/store-aisle-detection_gt.txt",
    "onebyone": "Dataset/gt_files/one-by-one-person-detection_gt.txt",
}


def read_mot(path):
    """Read a MOT file. Returns {frame: [(id, x, y, w, h), ...]}."""
    frames = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line == "":
                continue
            p = line.split(",")
            frame = int(p[0])
            box = (int(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5]))
            if frame not in frames:
                frames[frame] = []
            frames[frame].append(box)
    return frames


def iou_of(a, b):
    """Overlap of two boxes (id, x, y, w, h): intersection area / union area."""
    ax1, ay1 = a[1], a[2]
    ax2, ay2 = a[1] + a[3], a[2] + a[4]
    bx1, by1 = b[1], b[2]
    bx2, by2 = b[1] + b[3], b[2] + b[4]
    inter_w = min(ax2, bx2) - max(ax1, bx1)
    inter_h = min(ay2, by2) - max(ay1, by1)
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    union = a[3] * a[4] + b[3] * b[4] - inter
    return inter / union


def score(gt_frames, pred_frames, first, last):
    """Compare GT and predictions frame by frame. Returns a dictionary."""
    num_gt = 0
    num_pred = 0
    hits = 0
    id_switches = 0
    last_pred_of_gt = {}   # GT id -> tracker id it was matched to last time
    overlap_frames = {}    # (GT id, tracker id) -> frames where they overlap

    for frame in range(first, last + 1):
        gts = gt_frames.get(frame, [])
        preds = pred_frames.get(frame, [])
        num_gt += len(gts)
        num_pred += len(preds)
        if len(gts) == 0 or len(preds) == 0:
            continue

        # IoU of every GT box with every tracker box in this frame
        iou = np.zeros((len(gts), len(preds)))
        for g in range(len(gts)):
            for p in range(len(preds)):
                iou[g, p] = iou_of(gts[g], preds[p])
                if iou[g, p] >= IOU_THRESHOLD:        # for IDF1 later
                    key = (gts[g][0], preds[p][0])
                    overlap_frames[key] = overlap_frames.get(key, 0) + 1

        pairs = []
        used_g = set()
        used_p = set()

        # 1) first keep the pairings that were already made in earlier frames
        for g in range(len(gts)):
            gid = gts[g][0]
            if gid in last_pred_of_gt:
                for p in range(len(preds)):
                    if (preds[p][0] == last_pred_of_gt[gid]
                            and iou[g, p] >= IOU_THRESHOLD and p not in used_p):
                        pairs.append((g, p))
                        used_g.add(g)
                        used_p.add(p)
                        break

        # 2) pair up whatever is left in the best overall way
        left_g = [g for g in range(len(gts)) if g not in used_g]
        left_p = [p for p in range(len(preds)) if p not in used_p]
        if len(left_g) > 0 and len(left_p) > 0:
            cost = 1.0 - iou[np.ix_(left_g, left_p)]
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if iou[left_g[r], left_p[c]] >= IOU_THRESHOLD:
                    pairs.append((left_g[r], left_p[c]))

        # 3) count hits and ID switches
        for g, p in pairs:
            gid = gts[g][0]
            pid = preds[p][0]
            hits += 1
            if gid in last_pred_of_gt and last_pred_of_gt[gid] != pid:
                id_switches += 1
            last_pred_of_gt[gid] = pid

    missed = num_gt - hits
    false_alarms = num_pred - hits
    mota = 1.0 - (missed + false_alarms + id_switches) / max(num_gt, 1)

    # IDF1: pair each GT ID with ONE tracker ID so the most frames agree.
    gt_ids = sorted(set(k[0] for k in overlap_frames))
    pred_ids = sorted(set(k[1] for k in overlap_frames))
    idtp = 0
    if len(gt_ids) > 0:
        table = np.zeros((len(gt_ids), len(pred_ids)))
        for (gid, pid), count in overlap_frames.items():
            table[gt_ids.index(gid), pred_ids.index(pid)] = count
        rows, cols = linear_sum_assignment(-table)       # maximise agreement
        idtp = int(table[rows, cols].sum())
    idfn = num_gt - idtp
    idfp = num_pred - idtp
    idf1 = 2.0 * idtp / max(2 * idtp + idfp + idfn, 1)

    return {"gt_boxes": num_gt, "pred_boxes": num_pred, "hits": hits,
            "missed": missed, "false_alarms": false_alarms,
            "id_switches": id_switches,
            "mota": mota, "idf1": idf1}


def show(name, r):
    print("-- %s" % name)
    print("   GT boxes %d | tracker boxes %d | hits %d"
          % (r["gt_boxes"], r["pred_boxes"], r["hits"]))
    print("   missed %d | false alarms %d | ID switches %d"
          % (r["missed"], r["false_alarms"], r["id_switches"]))
    print("   MOTA %.3f | IDF1 %.3f" % (r["mota"], r["idf1"]))
    # Detection-only score: how good the boxes are, ignoring IDs completely.
    # IDF1 can never be higher than this, so the gap between the two shows
    # how much is lost to ID mistakes rather than to missed/extra boxes.
    det_f1 = 2.0 * r["hits"] / max(2 * r["hits"] + r["false_alarms"] + r["missed"], 1)
    print("   detection-only F1 %.3f  (IDF1 can never beat this)" % det_f1)


def self_test():
    """Tiny made-up cases where we KNOW the right answer."""
    # Two objects, 4 frames, boxes (id, x, y, w, h)
    gt = {}
    for f in range(1, 5):
        gt[f] = [(1, 10, 10, 50, 100), (2, 200, 10, 50, 100)]

    # 1) perfect tracker -> no errors, MOTA = 1, IDF1 = 1
    r = score(gt, gt, 1, 4)
    show("perfect tracker", r)
    assert r["missed"] == 0 and r["false_alarms"] == 0
    assert r["id_switches"] == 0 and r["mota"] == 1.0 and r["idf1"] == 1.0

    # 2) same boxes, but the tracker renames object 1 from frame 3 on
    renamed = {}
    for f in range(1, 5):
        pid = 10 if f < 3 else 99
        renamed[f] = [(pid, 10, 10, 50, 100), (20, 200, 10, 50, 100)]
    r = score(gt, renamed, 1, 4)
    show("ID changes once (10 -> 99)", r)
    assert r["id_switches"] == 1 and r["missed"] == 0
    assert 0.5 < r["idf1"] < 1.0          # identity score must drop

    # 3) the tracker never sees object 2 -> half the GT boxes are missed
    half = {}
    for f in range(1, 5):
        half[f] = [(10, 10, 10, 50, 100)]
    r = score(gt, half, 1, 4)
    show("object 2 never found", r)
    assert r["missed"] == 4 and r["id_switches"] == 0
    print("self-test: all checks passed")


# ---- main program ----
if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
    self_test()
    sys.exit(0)

if len(sys.argv) < 3 or sys.argv[1] not in GT_FILES:
    print("Usage: python reid/score.py selftest")
    print("       python reid/score.py <name> <label>")
    print("names:", ", ".join(GT_FILES))
    sys.exit(1)

name = sys.argv[1]
label = sys.argv[2]
pred_path = "reid/out/%s/%s.txt" % (label, name)
if not os.path.exists(pred_path):
    print("Tracker output not found:", pred_path)
    sys.exit(1)

gt_frames = read_mot(GT_FILES[name])
pred_frames = read_mot(pred_path)
first = min(gt_frames)
last = max(gt_frames)
print("scoring frames %d to %d (the range that has GT boxes)" % (first, last))

result = score(gt_frames, pred_frames, first, last)
show("%s / %s" % (name, label), result)

# Keep every result in one small table so we can compare runs later.
table_path = "reid/out/scores.csv"
new_file = not os.path.exists(table_path)
with open(table_path, "a") as f:
    if new_file:
        f.write("video,label,gt_boxes,pred_boxes,missed,false_alarms,"
                "id_switches,mota,idf1\n")
    f.write("%s,%s,%d,%d,%d,%d,%d,%.4f,%.4f\n"
            % (name, label, result["gt_boxes"], result["pred_boxes"],
               result["missed"], result["false_alarms"],
               result["id_switches"], result["mota"], result["idf1"]))
print("added to", table_path)