"""Where the lines and zones are, for each video.

You will edit THIS file when you move a line or a zone. Every number is a
pixel position in the video picture: x goes right, y goes DOWN, (0, 0) is the
top-left corner.

Lines: "a" and "b" are the two end points. "plus" and "minus" are the names we
print for the two directions. Which is which:
    * line drawn from LEFT (a) to RIGHT (b):  plus = moved DOWN,  minus = moved UP
    * line drawn from TOP (a) to BOTTOM (b):  plus = moved LEFT,  minus = moved RIGHT
Zones: a list of corner points. Dwell: how many seconds inside count as an alert.

These positions were chosen from the ground-truth paths. Check them on a real
frame with:  python events/preview_frame.py <video> gt
"""

VIDEOS = {
    "street": {
        "video": "videos/street-pedestrians-768x576.avi",
        "gt": "Dataset/gt_files/street-pedestrian_gt.txt",
        "fps": 25.0,
        "point": "bottom",
        "stable_frames": 3,
        "dwell_seconds": 1.5,
        "lines": [
            {"name": "gate", "a": (420, 150), "b": (420, 500),
             "plus": "to the left", "minus": "to the right"},
        ],
        "zones": [
            {"name": "lamp area",
             "polygon": [(330, 200), (560, 200), (560, 340), (330, 340)]},
        ],
    },
    "store": {
        "video": "videos/store-aisle-detection.mp4",
        "gt": "Dataset/gt_files/store-aisle-detection_gt.txt",
        "fps": 59.94,
        "point": "bottom",
        "stable_frames": 8,
        "dwell_seconds": 5.0,
        "lines": [
            {"name": "aisle entrance", "a": (0, 330), "b": (720, 330),
             "plus": "down (toward camera)", "minus": "up (into the aisle)"},
        ],
        "zones": [
            {"name": "back of aisle",
             "polygon": [(300, 90), (560, 90), (560, 240), (300, 240)]},
        ],
    },
    "pbc": {
        "video": "videos/person-bicycle-car-detection.mp4",
        "gt": "Dataset/gt_files/person-bicycle-car-detection_gt.txt",
        "fps": 12.0,
        "point": "bottom",
        "stable_frames": 3,
        "dwell_seconds": 2.0,
        "lines": [
            {"name": "mid field", "a": (0, 300), "b": (768, 300),
             "plus": "toward camera", "minus": "away from camera"},
        ],
        "zones": [
            {"name": "far lane",
             "polygon": [(400, 0), (768, 0), (768, 150), (400, 150)]},
        ],
    },
}