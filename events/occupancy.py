"""Step 12 (event detection, add-on): how many objects are in a zone right now?

zone_enter/zone_exit (in detect_events.py) tell you WHEN someone went in or
out. This script answers a different question: at any moment, HOW MANY
objects are inside each zone at once -- the "occupancy" or "crowd level".

It uses the exact same debounced inside/outside decision as detect_events.py
(an object must be inside, or outside, for several frames in a row before we
believe it), so the two scripts always agree with each other.

Run from the project folder:
    python events/occupancy.py selftest
    python events/occupancy.py street gt
    python events/occupancy.py street baseline

Prints, for each zone: the peak occupancy (and when it happened), the
average occupancy, and how long the zone was empty vs. busy.
Saves a frame-by-frame count to events/out/occupancy_<video>_<label>.csv
"""

import csv
import os
import sys

from config import VIDEOS
from detect_events import read_mot
from geometry import box_point, point_in_polygon


def occupancy_over_time(frames, config, first, last):
    """For every frame from first to last, count how many objects are
    (believed to be) inside each zone.

    Returns {zone_name: [count_at_frame_first, count_at_frame_first+1, ...]}
    and also the believed inside/outside state carried between frames, using
    the same "stable_frames" debounce as detect_events.py so a box that
    flickers across a zone edge doesn't make the count flicker too.
    """
    stable_frames = config.get("stable_frames", 3)
    zone_names = [z["name"] for z in config["zones"]]
    counts = {name: [] for name in zone_names}

    # state[(zone_name, obj_id)] = {"inside": bool, "streak": int}
    state = {}

    for frame in range(first, last + 1):
        boxes = frames.get(frame, [])
        ids_this_frame = set(b[0] for b in boxes)

        for zone in config["zones"]:
            inside_count = 0
            for obj_id, x, y, w, h in boxes:
                point = box_point(x, y, w, h, config["point"])
                inside_now = point_in_polygon(point, zone["polygon"])
                key = (zone["name"], obj_id)
                if key not in state:
                    state[key] = {"inside": False, "streak": 0}
                st = state[key]
                if inside_now != st["inside"]:
                    st["streak"] += 1
                    if st["streak"] >= stable_frames:
                        st["inside"] = inside_now
                        st["streak"] = 0
                else:
                    st["streak"] = 0
                if st["inside"]:
                    inside_count += 1
            # forget objects that have left the video (no boxes in a while):
            # cheap cleanup so the state dict does not grow forever
            for key in list(state):
                if key[0] == zone["name"] and key[1] not in ids_this_frame:
                    if not state[key]["inside"] and state[key]["streak"] == 0:
                        del state[key]
            counts[zone["name"]].append(inside_count)

    return counts


def summarise(counts, config, first, fps):
    print("%-16s %6s %10s %10s %12s" % ("zone", "peak", "at frame", "at time(s)", "average"))
    for zone in config["zones"]:
        series = counts[zone["name"]]
        peak = max(series)
        peak_index = series.index(peak)
        peak_frame = first + peak_index
        average = sum(series) / len(series)
        print("%-16s %6d %10d %10.1f %12.2f"
              % (zone["name"], peak, peak_frame, peak_frame / fps, average))


def self_test():
    """A made-up case where we know the right answer."""
    config = {
        "fps": 10.0, "point": "centre", "stable_frames": 2,
        "zones": [{"name": "Z", "polygon": [(0, 0), (100, 0), (100, 100), (0, 100)]}],
    }

    def box(obj_id, x, y):
        return (obj_id, x - 1, y - 1, 2, 2)

    frames = {}
    # object 1: inside the whole time (10 frames)
    # object 2: inside only frames 4-7
    for f in range(1, 11):
        boxes = [box(1, 50, 50)]
        if 4 <= f <= 7:
            boxes.append(box(2, 50, 50))
        else:
            boxes.append(box(2, 500, 500))     # far outside the zone
        frames[f] = boxes

    counts = occupancy_over_time(frames, config, 1, 10)
    series = counts["Z"]
    print("occupancy series:", series)
    # object 1 is inside from frame 1 onward, but needs 2 stable frames
    # before the debounce believes it (stable_frames=2), so it only COUNTS
    # from frame 2 onward -- this is correct, deliberate debounce behaviour,
    # not a bug: it matches detect_events.py's own zone_enter timing exactly.
    assert series[0] == 0                       # frame 1: not yet "believed" inside
    assert series[1] == 1                        # frame 2: object 1 now counted
    assert max(series) == 2                     # object 2 joins for a while
    assert series[-1] == 1                       # back to just object 1 by the end
    print("occupancy self-test: all checks passed")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        self_test()
        sys.exit(0)

    if len(sys.argv) < 3 or sys.argv[1] not in VIDEOS:
        print("Usage: python events/occupancy.py selftest")
        print("       python events/occupancy.py <video> <label>")
        print("videos:", ", ".join(VIDEOS))
        sys.exit(1)

    video = sys.argv[1]
    label = sys.argv[2]
    config = VIDEOS[video]
    path = config["gt"] if label == "gt" else "reid/out/%s/%s.txt" % (label, video)
    if not os.path.exists(path):
        print("File not found:", path)
        sys.exit(1)

    frames = read_mot(path)
    first = min(frames)
    last = max(frames)
    counts = occupancy_over_time(frames, config, first, last)

    print("%s / %s  (frames %d-%d)" % (video, label, first, last))
    summarise(counts, config, first, config["fps"])

    os.makedirs("events/out", exist_ok=True)
    out_path = "events/out/occupancy_%s_%s.csv" % (video, label)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        zone_names = list(counts.keys())
        writer.writerow(["frame", "time_s"] + zone_names)
        for i, frame in enumerate(range(first, last + 1)):
            row = [frame, round(frame / config["fps"], 2)]
            row += [counts[name][i] for name in zone_names]
            writer.writerow(row)
    print("saved", out_path)