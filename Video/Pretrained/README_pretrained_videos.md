# Pretrained model videos (`processed_videos\pretrained\`)

These videos show the **original, untrained (pretrained) models**, as downloaded and never trained on your videos, finding and following objects in the **exam part** of your three videos (the second half).
They are made by **Notebook 2** (Section 9) and show the best combination of Experiment A. They are the **"before training"** baseline for your trained models.

> Put this file in `D:\VIDEO TRAIN MODEL\processed_videos\pretrained\` (you can rename it to `README.md`).
> To compare with your trained models, see `README_fine_tuned_videos.md`.

---

## 1. The files

| File | Model + tracker | Made |
|---|---|---|
| `bolt-detection__YOLO11__pretrained___BoT-SORT.mp4` | YOLO11 (original) + BoT-SORT | 4 Dec, 18:27 |
| `bottle-detection__YOLO11__pretrained___BoT-SORT.mp4` | YOLO11 (original) + BoT-SORT | 4 Dec, 18:28 |
| `car-detection__YOLO11__pretrained___BoT-SORT.mp4` | YOLO11 (original) + BoT-SORT | 4 Dec, 18:28 |

**File name pattern:** `<video>__<model>__pretrained___<tracker>.mp4`

**Why YOLO11?** Notebook 2 draws the videos with the best original combination (highest HOTA score). YOLO11 + BoT-SORT scored 0.749. The other original models scored lower: YOLOv8 0.707, RT-DETR 0.477, Faster R-CNN 0.441, and MOG2 (no AI) 0.201.

**What "original" means here:** these models were trained by their makers on 80 everyday object types (COCO: person, car, bottle, ...), but never on your videos. In Notebook 2, **all 80 types are counted as one "object"**, so any box counts, even on things you didn't annotate, such as a hand.

### Which frames each video shows
| Video | Exam frames (original video) | Frames in the clip | Length | Size (side by side) | fps |
|---|---|---|---|---|---|
| bolt | 451 – 901 | 451 | 15.1 s | 2048 × 576 | 29.94 |
| bottle | 595 – 1189 | 595 | 19.9 s | 1280 × 360 | 29.83 |
| car | 189 – 377 | 189 | 15.1 s | 1536 × 432 | 12.5 |

The `frame N` counter starts at 1 at the start of the exam part. To get the frame number in the original video, add **450** (bolt), **594** (bottle) or **188** (car).

---

## 2. How to read a video

The layout is the same as the fine-tuned videos:

```
┌──────────────────────────┬──────────────────────────────────────────────┐
│                          │ ID 1: dist 2.4 px | v 0.12 px/f | max 0.12 |  │  <- movement panel
│      ORIGINAL VIDEO      │       Stationary | 72 f                       │
│      (unchanged)         │   ┌──────┐ ID 2                               │
│                          │   │  ●───┼──── trail (last 40 frames)         │
│                          │   │   ↘  │  <- white arrow = direction        │
│                          │   └──────┘                         frame 72   │
└──────────────────────────┴──────────────────────────────────────────────┘
        left half                         right half = tracked
```

| What you see | Meaning |
|---|---|
| **Box + `ID n`** | one object; the number stays the same while the tracker follows it |
| **Colour / trail / white arrow** | colour per ID / path of the last 40 frames / current direction while moving |
| **Panel** `ID 1: dist 2.4 px \| v 0.12 px/f \| max 0.12 \| Stationary \| 72 f` | distance so far (pixels) · speed now (pixels per frame; × fps = pixels per second) · top speed (pixels per frame) · direction from the first position · frames followed |
| **`frame N`** | frame number inside the exam part |

* **Boxes have no names**, because all 80 types are merged into one class here.
* **Still objects show a small distance.** Box wobble adds up a few pixels; Notebook 3 removes it.
* **Distances are in pixels**, measured directly in the picture, because the camera is fixed (`CAMERA_IS_FIXED = True`).

---

## 3. How good these videos are

Scores on the exam part (from Notebook 2, compared with your hand-made annotations):

| | HOTA (main score) | MOTA | IDF1 | ID switches | Speed |
|---|---|---|---|---|---|
| **YOLO11 original + BoT-SORT (these videos)** | **0.749** | 0.804 | 0.905 | 1 | 74 FPS |
| *for comparison: RT-DETR trained + BoT-SORT* | *0.829* | *0.921* | *0.960* | *0* | *34 FPS* |

Per video:

| Video | Real objects | Boxes found | Boxes correct | Extra boxes | IDs used | IDs per real object |
|---|---|---|---|---|---|---|
| bolt | 3 bolts | 78% | 96% | 6 | 3 | 1.0 |
| bottle | 4 bottles | 98% | **86%** | **224** | 9 | 1.0 |
| car | 3 cars | **73%** | 99% | 1 | 4 | **1.33** |

**IDs per real object** above 1.0 means an object's ID changed at least once: here, one car.

---

## 4. What to look for in each video

**Bolt: surprisingly good**
* The original model has never seen a bolt, but it still finds 78% of the bolt boxes. It thinks a bolt is an everyday thing (mostly a "toothbrush"). That still counts here, because all types are merged.
* So on bolts, training didn't add much (your trained RT-DETR: 76%). The real bolt problem is the standing bolts, which neither model learned well.

**Bottle: many extra boxes**
* The bottles themselves are found well (98%), and each keeps one ID.
* But there are **224 extra boxes**, mostly on the **hand and arm** lifting the bottles (the model sees a "person"). Those are real things, but not what you annotated, so they count as mistakes and make the video look busier. That's why only 86% of boxes are correct, and why 9 IDs are used for 4 bottles.
* Your trained models drew only 31–37 extra boxes here (97–98% correct).

**Car: misses and one ID change**
* Cars seen from above look different from the side views the original model mostly learned, so it finds only **73%** of the car boxes (trained models: 89%).
* One car **changes its ID** once (4 IDs for 3 cars).

**In short:** the original model is good at things it already knows (bottles) and decent at guessing (bolts), but draws boxes on everything (hands) and struggles with unusual views (cars from above). Training on your videos fixed the extra boxes and the car views. That is the jump from HOTA **0.749 → 0.829**.

---

## 5. Remaking the videos
* Run **Notebook 2** again (Run All). It reuses saved detections, so it's faster than the first time.
* These videos are overwritten each time. If a different original model becomes the best, its videos are added next to these ones.
