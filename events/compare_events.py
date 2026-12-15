"""Step 8 (event detection): how good are the TRACKER's events?

We find the events twice:
  1. from the ground truth (GT)  -> the events that REALLY happened
  2. from the tracker's output   -> the events our system reported
and then compare them. Tracker IDs differ from GT IDs, so we cannot match by
ID. Instead two events match when they are the same kind (same type, same
line/zone, same direction) and happen within TOLERANCE_SECONDS of each other.

    python events/compare_events.py selftest
    python events/compare_events.py street baseline
    python events/compare_events.py store baseline 2.0     (2 s tolerance)

Only frames inside the range that has GT boxes are used (like score.py).
Saves every event with its status to events/out/compare_<video>_<label>.csv
    matched = reported and real     missed = real but not reported
    extra   = reported but not real (a false alarm)
"""

import csv
import os
import sys

from config import VIDEOS
from detect_events import read_mot, find_events

TOLERANCE_SECONDS = 1.0


def same_kind(a, b):
    """Two events are the same kind if type, line/zone name and direction agree."""
    return (a["type"], a["name"], a["detail_key"]) == (b["type"], b["name"], b["detail_key"])


def match_events(gt_events, tr_events, fps, tolerance_seconds):
    """Pair each GT event with at most one tracker event of the same kind.

    Returns (pairs, missed, extra). Simple method: go through the GT events in
    time order and take the closest unused tracker event within the tolerance.
    """
    tolerance_frames = tolerance_seconds * fps
    used = set()                  # positions of tracker events already paired
    pairs = []
    missed = []
    for g in gt_events:
        best = None
        best_gap = None
        for j in range(len(tr_events)):
            if j in used or not same_kind(g, tr_events[j]):
                continue
            gap = abs(tr_events[j]["frame"] - g["frame"])
            if gap <= tolerance_frames and (best is None or gap < best_gap):
                best = j
                best_gap = gap
        if best is None:
            missed.append(g)
        else:
            used.add(best)
            pairs.append((g, tr_events[best]))
    extra = [tr_events[j] for j in range(len(tr_events)) if j not in used]
    return pairs, missed, extra


def prepare(events):
    """Zone events carry a changing text in 'detail' (like 'stayed 2.0 s'), so we
    compare only the direction of line crossings: detail_key."""
    for e in events:
        e["detail_key"] = e["detail"] if e["type"] == "line_cross" else ""
    return events


def ratio(top, bottom):
    return (top / bottom) if bottom > 0 else None


def fmt(value):
    return "  n/a" if value is None else "%5.2f" % value


def f1_of(precision, recall):
    if precision is None or recall is None or precision + recall == 0:
        return None
    return 2 * precision * recall / (precision + recall)


def self_test():
    def ev(frame, kind, name, detail):
        return {"frame": frame, "type": kind, "name": name, "detail": detail,
                "id": 0, "time_s": 0}

    gt = prepare([ev(50, "line_cross", "L", "up"),
                  ev(100, "zone_enter", "Z", ""),
                  ev(200, "zone_exit", "Z", "stayed 5.0 s")])
    tr = prepare([ev(55, "line_cross", "L", "up"),        # close enough -> match
                  ev(50, "line_cross", "L", "down"),      # wrong direction -> extra
                  ev(130, "zone_enter", "Z", ""),         # 30 frames away -> too late
                  ev(300, "zone_exit", "Z", "stayed 1.0 s")])  # far away -> extra
    pairs, missed, extra = match_events(gt, tr, fps=10.0, tolerance_seconds=1.0)
    print("matched %d, missed %d, extra %d" % (len(pairs), len(missed), len(extra)))
    assert len(pairs) == 1                       # only the first line_cross
    assert len(missed) == 2                      # zone_enter and zone_exit
    assert len(extra) == 3                       # wrong direction, late enter, far exit

    # the same events must match perfectly with themselves
    pairs, missed, extra = match_events(gt, gt, fps=10.0, tolerance_seconds=0.0)
    assert len(pairs) == 3 and len(missed) == 0 and len(extra) == 0
    print("compare self-test: all checks passed")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        self_test()
        sys.exit(0)

    if len(sys.argv) < 3 or sys.argv[1] not in VIDEOS:
        print("Usage: python events/compare_events.py selftest")
        print("       python events/compare_events.py <video> <label> [tolerance_seconds]")
        print("videos:", ", ".join(VIDEOS))
        sys.exit(1)

    video = sys.argv[1]
    label = sys.argv[2]
    tolerance = float(sys.argv[3]) if len(sys.argv) >= 4 else TOLERANCE_SECONDS
    config = VIDEOS[video]
    tracker_path = "reid/out/%s/%s.txt" % (label, video)
    if not os.path.exists(tracker_path):
        print("Tracker output not found:", tracker_path)
        sys.exit(1)

    gt_frames = read_mot(config["gt"])
    first = min(gt_frames)
    last = max(gt_frames)
    all_tracker_frames = read_mot(tracker_path)
    tracker_frames = {}                       # keep only frames that have GT
    for frame in all_tracker_frames:
        if first <= frame <= last:
            tracker_frames[frame] = all_tracker_frames[frame]

    gt_events = prepare(find_events(gt_frames, config))
    tr_events = prepare(find_events(tracker_frames, config))
    pairs, missed, extra = match_events(gt_events, tr_events, config["fps"], tolerance)

    print("%s / %s vs ground truth   (frames %d-%d, tolerance %.1f s)"
          % (video, label, first, last, tolerance))
    print("%-12s %4s %8s %8s %10s %7s %5s"
          % ("type", "GT", "tracker", "matched", "precision", "recall", "F1"))
    kinds = ["line_cross", "zone_enter", "zone_exit", "zone_dwell"]
    totals = [0, 0, 0]
    for kind in kinds + ["ALL"]:
        if kind == "ALL":
            n_gt, n_tr, n_match = totals
        else:
            n_gt = len([e for e in gt_events if e["type"] == kind])
            n_tr = len([e for e in tr_events if e["type"] == kind])
            n_match = len([p for p in pairs if p[0]["type"] == kind])
            totals[0] += n_gt
            totals[1] += n_tr
            totals[2] += n_match
        precision = ratio(n_match, n_tr)
        recall = ratio(n_match, n_gt)
        print("%-12s %4d %8d %8d %10s %7s %5s"
              % (kind, n_gt, n_tr, n_match, fmt(precision), fmt(recall),
                 fmt(f1_of(precision, recall))))

    os.makedirs("events/out", exist_ok=True)
    out_path = "events/out/compare_%s_%s.csv" % (video, label)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["status", "type", "name", "detail", "gt_frame", "gt_id",
                         "tracker_frame", "tracker_id"])
        for g, t in pairs:
            writer.writerow(["matched", g["type"], g["name"], g["detail_key"],
                             g["frame"], g["id"], t["frame"], t["id"]])
        for g in missed:
            writer.writerow(["missed", g["type"], g["name"], g["detail_key"],
                             g["frame"], g["id"], "", ""])
        for t in extra:
            writer.writerow(["extra", t["type"], t["name"], t["detail_key"],
                             "", "", t["frame"], t["id"]])
    print("saved", out_path)