"""Step 2: draw ground-truth (GT) boxes on one busy frame of each video.

Run:  python reid/check_gt_overlay.py
Output: pictures in reid/out/   (that folder is ignored by git)

Open the pictures and check by eye: is each box sitting on a real person,
and does the ID label look sensible? If the boxes are clearly shifted,
the GT or the frame numbering is wrong, and we must find out before
measuring anything.
"""

import os
import cv2

PAIRS = [
    ("Dataset/gt_files/one-by-one-person-detection_gt.txt",
     "videos/one-by-one-person-detection.mp4"),
    ("Dataset/gt_files/people-detection_gt.txt",
     "videos/people-detection.mp4"),
    ("Dataset/gt_files/person-bicycle-car-detection_gt.txt",
     "videos/person-bicycle-car-detection.mp4"),
    ("Dataset/gt_files/store-aisle-detection_gt.txt",
     "videos/store-aisle-detection.mp4"),
    ("Dataset/gt_files/street-pedestrian_gt.txt",
     "videos/street-pedestrians-768x576.avi"),
]

OUT_FOLDER = "reid/out"

# A few bright colours; each ID gets one of them (ID number modulo 6).
COLOURS = [(0, 0, 255), (0, 200, 0), (255, 0, 0),
           (0, 200, 255), (255, 0, 255), (255, 255, 0)]


def read_gt(path):
    """Read a MOT GT file into a dictionary: frame number -> list of boxes.

    Each box is (id, x, y, w, h). Frame numbers in the file start at 1.
    """
    boxes_by_frame = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line == "":
                continue
            parts = line.split(",")
            frame = int(parts[0])
            obj_id = int(parts[1])
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            if frame not in boxes_by_frame:
                boxes_by_frame[frame] = []
            boxes_by_frame[frame].append((obj_id, x, y, w, h))
    return boxes_by_frame


def get_frame(video_path, frame_number):
    """Return the picture at frame_number (counting from 1), or None.

    We read the video one frame at a time from the start. This is slower
    than jumping, but it is always exact.
    """
    cap = cv2.VideoCapture(video_path)
    picture = None
    for i in range(frame_number):       # read frame 1, 2, ... frame_number
        ok, picture = cap.read()
        if not ok:
            picture = None
            break
    cap.release()
    return picture


os.makedirs(OUT_FOLDER, exist_ok=True)

for gt_path, video_path in PAIRS:
    name = os.path.splitext(os.path.basename(video_path))[0]
    boxes_by_frame = read_gt(gt_path)

    # Pick the busiest frame: the one with the most GT boxes.
    busiest_frame = None
    most_boxes = 0
    for frame in sorted(boxes_by_frame):
        count = len(boxes_by_frame[frame])
        if count > most_boxes:
            most_boxes = count
            busiest_frame = frame

    picture = get_frame(video_path, busiest_frame)
    if picture is None:
        print(name, ": could not read frame", busiest_frame)
        continue

    # Draw every GT box of that frame, with its ID.
    for obj_id, x, y, w, h in boxes_by_frame[busiest_frame]:
        colour = COLOURS[obj_id % len(COLOURS)]
        top_left = (int(x), int(y))
        bottom_right = (int(x + w), int(y + h))
        cv2.rectangle(picture, top_left, bottom_right, colour, 2)
        cv2.putText(picture, "ID %d" % obj_id, (int(x), max(15, int(y) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

    out_path = "%s/%s_frame%d.png" % (OUT_FOLDER, name, busiest_frame)
    cv2.imwrite(out_path, picture)
    print("%s: frame %d, %d boxes -> %s"
          % (name, busiest_frame, most_boxes, out_path))