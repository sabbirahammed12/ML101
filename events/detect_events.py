"""Step 6 (event detection): find events in a tracker's (or the GT's) output.

Events it finds:
  line_cross   an object's point crossed a line (with the direction)
  zone_enter   an object went into a zone
  zone_exit    an object left a zone
  zone_dwell   an object stayed in a zone longer than DWELL_SECONDS (an alert)

Run it from the project folder:
    python events/detect_events.py selftest        check the logic on made-up tracks
    python events/detect_events.py street gt       events from the ground truth
    python events/detect_events.py street baseline events from reid/out/baseline/street.txt

It prints a summary and saves every event to events/out/<video>_<label>.csv
"""

import csv
import math
import os
import sys

from geometry import box_point, point_in_polygon, crossed_line

# ---- settings (you can change these) ----
LINE_MARGIN = 6          # pixels: ignore points this close to a line (jitter)
ZONE_STABLE_FRAMES = 3   # frames in a row needed before we believe "inside/outside"
DWELL_SECONDS = 1.5      # staying in a zone this long raises a dwell alert

# ---- where the lines and zones are, for each video ----
# Lines: a and b are the two end points (x, y in pixels). "plus" and "minus"
# are the names of the two sides: "plus" is the side you end up on when
# side_of_line gives +1 (see geometry.py), "minus" the other side.
# For a line drawn from TOP (a) to BOTTOM (b): plus = left side, minus = right side.
VIDEOS = {
    "street": {
        "gt": "Dataset/gt_files/street-pedestrian_gt.txt",
        "fps": 25.0,
        "point": "bottom",
        "lines": [
            {"name": "gate", "a": (420, 150), "b": (420, 500),
             "plus": "to the left", "minus": "to the right"},
        ],
        "zones": [
            {"name": "lamp area",
             "polygon": [(330, 200), (560, 200), (560, 340), (330, 340)]},
        ],
    },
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


def distance_to_line(point, a, b):
    """How many pixels the point is from the (infinite) line through a and b."""
    cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    return abs(cross) / length


def find_events(frames, config, dwell_seconds=DWELL_SECONDS):
    """Go through every frame and every object and collect the events."""
    fps = config["fps"]
    events = []

    def add(frame, obj_id, kind, name, detail):
        events.append({"frame": frame, "time_s": round(frame / fps, 2),
                       "id": obj_id, "type": kind, "name": name,
                       "detail": detail})

    last_clear_point = {}   # (line name, id) -> last point clearly away from the line
    zone_state = {}         # (zone name, id) -> what we currently believe

    for frame in sorted(frames):
        for obj_id, x, y, w, h in frames[frame]:
            point = box_point(x, y, w, h, config["point"])

            # ---- lines ----
            for line in config["lines"]:
                if distance_to_line(point, line["a"], line["b"]) < LINE_MARGIN:
                    continue                      # too close to the line: undecided
                key = (line["name"], obj_id)
                if key in last_clear_point:
                    side = crossed_line(last_clear_point[key], point,
                                        line["a"], line["b"])
                    if side != 0:
                        label = line["plus"] if side == 1 else line["minus"]
                        add(frame, obj_id, "line_cross", line["name"], label)
                last_clear_point[key] = point

            # ---- zones ----
            for zone in config["zones"]:
                key = (zone["name"], obj_id)
                if key not in zone_state:
                    zone_state[key] = {"inside": False, "streak": 0,
                                       "streak_start": frame,
                                       "enter_frame": None, "dwell_done": False}
                st = zone_state[key]
                inside_now = point_in_polygon(point, zone["polygon"])

                if inside_now != st["inside"]:
                    if st["streak"] == 0:
                        st["streak_start"] = frame      # first frame that disagrees
                    st["streak"] += 1
                    if st["streak"] >= ZONE_STABLE_FRAMES:
                        st["inside"] = inside_now
                        st["streak"] = 0
                        if inside_now:
                            st["enter_frame"] = st["streak_start"]
                            st["dwell_done"] = False
                            add(st["streak_start"], obj_id, "zone_enter",
                                zone["name"], "")
                        else:
                            seconds = (st["streak_start"] - st["enter_frame"]) / fps
                            add(st["streak_start"], obj_id, "zone_exit",
                                zone["name"], "stayed %.1f s" % seconds)
                else:
                    st["streak"] = 0

                if st["inside"] and not st["dwell_done"]:
                    seconds = (frame - st["enter_frame"]) / fps
                    if seconds >= dwell_seconds:
                        st["dwell_done"] = True
                        add(frame, obj_id, "zone_dwell", zone["name"],
                            "stayed %.1f s so far" % seconds)

    events.sort(key=lambda e: (e["frame"], e["id"]))
    return events


def summarise(events, config):
    """Print how many events of each kind happened."""
    print("events found: %d" % len(events))
    for line in config["lines"]:
        for label in (line["plus"], line["minus"]):
            ids = [e["id"] for e in events if e["type"] == "line_cross"
                   and e["name"] == line["name"] and e["detail"] == label]
            print("  line '%s' crossed %s: %d times (IDs %s)"
                  % (line["name"], label, len(ids), sorted(set(ids))))
    for zone in config["zones"]:
        for kind in ("zone_enter", "zone_exit", "zone_dwell"):
            ids = [e["id"] for e in events
                   if e["type"] == kind and e["name"] == zone["name"]]
            print("  zone '%s' %s: %d (IDs %s)"
                  % (zone["name"], kind, len(ids), sorted(set(ids))))


def self_test():
    """Made-up tracks where we know exactly what should happen."""
    # In the test every box is 2 x 2 so its centre is exactly the point we give.
    def track(obj_id, points):
        return [(obj_id, px - 1, py - 1, 2, 2) for px, py in points]

    def build(tracks):
        frames = {}
        for obj_id, points in tracks.items():
            for i, p in enumerate(points):
                frames.setdefault(i + 1, []).extend(track(obj_id, [p]))
        return frames

    config = {
        "fps": 10.0, "point": "centre",
        "lines": [{"name": "L", "a": (200, 0), "b": (200, 400),
                   "plus": "left", "minus": "right"}],
        "zones": [{"name": "Z", "polygon": [(0, 0), (100, 0), (100, 100), (0, 100)]}],
    }

    # object 1 walks left -> right across the line, far from the zone
    walker = [(100 + 10 * i, 300) for i in range(21)]          # x from 100 to 300
    # object 2 hovers right next to the line (jitter) and returns: no crossing
    jitter = [(150, 300)] * 3 + [(198, 300), (202, 300)] * 5 + [(150, 300)] * 3
    # object 3 walks through the zone: outside, inside for 3 s, outside
    visitor = ([(-50 + 10 * i, 50) for i in range(5)]           # x -50..-10 outside
               + [(50, 50)] * 30                                # inside for 3 s
               + [(150 + 30 * i, 50) for i in range(5)])        # outside again, and
                                                                # on over x = 200
    # object 4 flickers over the zone border every frame: must not count
    flicker = [(95, 50), (105, 50)] * 10

    events = find_events(build({1: walker, 2: jitter, 3: visitor, 4: flicker}),
                         config, dwell_seconds=2.0)
    for e in events:
        print("  ", e)

    def of(obj_id, kind):
        return [e for e in events if e["id"] == obj_id and e["type"] == kind]

    assert len(of(1, "line_cross")) == 1 and of(1, "line_cross")[0]["detail"] == "right"
    assert len(of(2, "line_cross")) == 0              # jitter near the line ignored
    assert len(of(3, "zone_enter")) == 1
    assert len(of(3, "zone_dwell")) == 1              # stayed longer than 2 s
    assert len(of(3, "zone_exit")) == 1
    assert len(of(4, "zone_enter")) == 0              # flicker ignored
    assert len(of(3, "line_cross")) == 1              # it also walks across x = 200
    print("events self-test: all checks passed")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        self_test()
        sys.exit(0)

    if len(sys.argv) < 3 or sys.argv[1] not in VIDEOS:
        print("Usage: python events/detect_events.py selftest")
        print("       python events/detect_events.py <video> <label>")
        print("videos with lines/zones set up:", ", ".join(VIDEOS))
        sys.exit(1)

    video = sys.argv[1]
    label = sys.argv[2]
    config = VIDEOS[video]
    if label == "gt":
        path = config["gt"]
    else:
        path = "reid/out/%s/%s.txt" % (label, video)
    if not os.path.exists(path):
        print("File not found:", path)
        sys.exit(1)

    frames = read_mot(path)
    events = find_events(frames, config)
    print("%s / %s  (read %s)" % (video, label, path))
    summarise(events, config)

    os.makedirs("events/out", exist_ok=True)
    out_path = "events/out/%s_%s.csv" % (video, label)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["frame", "time_s", "id", "type", "name", "detail"])
        writer.writeheader()
        writer.writerows(events)
    print("saved", out_path)