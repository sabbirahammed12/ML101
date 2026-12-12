"""Step 1: look at the test videos and their ground-truth (GT) files.

Run from the project folder:   python reid/inspect_data.py

For every video that has a GT file, it prints the video's size, speed and
length, and what the GT file contains. We use this to check that the video
and its GT file really match before we measure anything.
"""

import os
import cv2   # OpenCV: reads video files

# Each pair is (ground-truth file, video file).
# Note: the street video's GT file name is slightly different from the video name.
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


def read_gt(path):
    """Read a MOT-format GT file. Each line is: frame, id, x, y, w, h, ...

    Returns a list of (frame, id) pairs, one per box.
    """
    boxes = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line == "":
                continue                      # skip empty lines
            parts = line.split(",")
            frame = int(parts[0])
            obj_id = int(parts[1])
            boxes.append((frame, obj_id))
    return boxes


for gt_path, video_path in PAIRS:
    print("=" * 60)
    print("video:", video_path)

    # ---- the video ----
    if not os.path.exists(video_path):
        print("  VIDEO NOT FOUND")
        continue
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print("  size: %d x %d, %.2f fps, %d frames" % (width, height, fps, total_frames))

    # ---- the ground truth ----
    if not os.path.exists(gt_path):
        print("  GT FILE NOT FOUND:", gt_path)
        continue
    boxes = read_gt(gt_path)
    frames_with_boxes = set()
    ids = set()
    for frame, obj_id in boxes:
        frames_with_boxes.add(frame)
        ids.add(obj_id)

    print("  GT boxes: %d, different object IDs: %d" % (len(boxes), len(ids)))
    print("  GT first frame: %d, last frame: %d"
          % (min(frames_with_boxes), max(frames_with_boxes)))
    print("  frames that have at least one GT box: %d" % len(frames_with_boxes))
    print("  average boxes per frame (where present): %.1f"
          % (len(boxes) / len(frames_with_boxes)))

    # A simple sanity check: the GT should not go past the end of the video.
    if max(frames_with_boxes) > total_frames:
        print("  WARNING: GT goes past the end of the video!")