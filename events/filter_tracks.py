"""Step 10 (event detection): do very short tracks cause false events?

A false detection (a box on empty floor) usually lives for only a few frames
and gets an ID of its own. If it flickers inside a zone it creates a false
"enter" event. A simple remedy: ignore every ID that is seen for less than
a minimum time. This script tries several minimum times and shows what happens
to the events (compared with the ground truth).

    python events/filter_tracks.py              uses reid/out/baseline/
    python events/filter_tracks.py oracle       uses reid/out/oracle/

min seconds = 0 means "no filter" and must match the compare_events.py result.

Note: this needs the whole track length, so it is an offline clean-up. A live
(real-time) version would instead wait min seconds before trusting a new ID,
which gives the same events but reports them that much later.
"""

import os
import sys

from config import VIDEOS
from detect_events import read_mot, find_events
from compare_events import prepare, match_events, ratio, f1_of

TOLERANCE = {"street": 1.0, "store": 2.0}          # seconds, like compare_events
MIN_SECONDS = [0, 0.25, 0.5, 1.0, 2.0]


def drop_short_tracks(frames, min_frames):
    """Remove every ID that appears in fewer than min_frames frames."""
    counts = {}
    for frame in frames:
        for box in frames[frame]:
            counts[box[0]] = counts.get(box[0], 0) + 1
    kept = {}
    for frame in frames:
        boxes = [b for b in frames[frame] if counts[b[0]] >= min_frames]
        if len(boxes) > 0:
            kept[frame] = boxes
    return kept


def show(value):
    return "  n/a" if value is None else "%5.2f" % value


if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) >= 2 else "baseline"
    print("tracker output used: reid/out/%s/   (precision/recall/F1 over ALL events)"
          % label)
    print("%-7s %12s %8s %8s %10s %7s %5s"
          % ("video", "min seconds", "tracker", "matched", "precision", "recall", "F1"))

    for video in ["street", "store"]:
        config = VIDEOS[video]
        path = "reid/out/%s/%s.txt" % (label, video)
        if not os.path.exists(path):
            print("%-7s file not found: %s" % (video, path))
            continue

        gt_frames = read_mot(config["gt"])
        first = min(gt_frames)
        last = max(gt_frames)
        gt_events = prepare(find_events(gt_frames, config))

        all_frames = read_mot(path)
        tracker_frames = {}
        for frame in all_frames:
            if first <= frame <= last:
                tracker_frames[frame] = all_frames[frame]

        for seconds in MIN_SECONDS:
            min_frames = int(seconds * config["fps"])
            kept = drop_short_tracks(tracker_frames, min_frames)
            tr_events = prepare(find_events(kept, config))
            pairs, missed, extra = match_events(gt_events, tr_events, config["fps"],
                                                TOLERANCE[video])
            precision = ratio(len(pairs), len(tr_events))
            recall = ratio(len(pairs), len(gt_events))
            print("%-7s %12.2f %8d %8d %10s %7s %5s"
                  % (video, seconds, len(tr_events), len(pairs), show(precision),
                     show(recall), show(f1_of(precision, recall))))