# Fine-tuned model videos (`processed_videos\fine_tuned\`)

These videos show **your trained (fine-tuned) models** finding and following objects in the **exam part** of your three videos: the second half, which the models never saw during training.
They are made by **Notebook 2** (Section 9) and show the best combination of Experiment B.

> Put this file in `D:\VIDEO TRAIN MODEL\processed_videos\fine_tuned\` (you can rename it to `README.md`).
> To compare with the original, untrained models, see `README_pretrained_videos.md`.

---

## 1. The files

| File | Model + tracker | Made | Status |
|---|---|---|---|
| `bolt-detection__RT-DETR__fine-tuned___BoT-SORT.mp4` | RT-DETR (trained) + BoT-SORT | 4 Dec, 18:28 | **current best** |
| `bottle-detection__RT-DETR__fine-tuned___BoT-SORT.mp4` | RT-DETR (trained) + BoT-SORT | 4 Dec, 18:28 | **current best** |
| `car-detection__RT-DETR__fine-tuned___BoT-SORT.mp4` | RT-DETR (trained) + BoT-SORT | 4 Dec, 18:28 | **current best** |
| `bolt-detection__FasterRCNN__fine-tuned___BoT-SORT.mp4` | Faster R-CNN (trained) + BoT-SORT | 4 Dec, 17:07 | older run (2nd best) |
| `bottle-detection__FasterRCNN__fine-tuned___BoT-SORT.mp4` | Faster R-CNN (trained) + BoT-SORT | 4 Dec, 17:07 | older run (2nd best) |
| `car-detection__FasterRCNN__fine-tuned___BoT-SORT.mp4` | Faster R-CNN (trained) + BoT-SORT | 4 Dec, 17:07 | older run (2nd best) |

**File name pattern:** `<video>__<model>__fine-tuned___<tracker>.mp4`

**Why two sets?** Notebook 2 always draws the videos with the **best** combination (highest HOTA score).
* At 17:07 that was Faster R-CNN, because RT-DETR's first training had failed.
* After RT-DETR was retrained, it became the best at 18:28.

Notebook 2 never deletes old videos, so both sets are here. Both are valid, and you can delete the Faster R-CNN set if you only want the current best.

### Which frames each video shows
| Video | Exam frames (original video) | Frames in the clip | Length | Size (side by side) | fps |
|---|---|---|---|---|---|
| bolt | 451 – 901 | 451 | 15.1 s | 2048 × 576 | 29.94 |
| bottle | 595 – 1189 | 595 | 19.9 s | 1280 × 360 | 29.83 |
| car | 189 – 377 | 189 | 15.1 s | 1536 × 432 | 12.5 |

The `frame N` counter in the video starts at 1 at the start of the exam part. To get the frame number in the original video, add **450** (bolt), **594** (bottle) or **188** (car).

The bolt videos are large (about 92 MB) because the dark, textured belt is hard to compress. That's normal.

---

## 2. How to read a video

```
┌──────────────────────────┬──────────────────────────────────────────────┐
│                          │ ID 1: dist 13.9 px | v 0.04 px/f | max 0.18 | │  <- movement panel
│      ORIGINAL VIDEO      │       Stationary | 328 f                      │
│      (unchanged)         │   ┌──────┐ ID 2                               │
│                          │   │      │  <- box: one colour per ID         │
│                          │   │  ●───┼──── trail (last 40 frames)         │
│                          │   │   ↘  │  <- white arrow = direction        │
│                          │   └──────┘                         frame 328  │
└──────────────────────────┴──────────────────────────────────────────────┘
        left half                         right half = tracked
```

| What you see | Meaning |
|---|---|
| **Box + `ID n`** | one object; the number stays the same while the model follows it |
| **Colour** | each ID has its own colour |
| **Trail** | where the object's centre was in the last 40 frames |
| **White arrow** | direction it is moving now (only shown while it moves) |
| **`frame N`** | frame number inside the exam part |

**The movement panel**, one line per object (up to 8):

`ID 2: dist 158.6 px | v 0.01 px/f | max 7.57 | Down | 259 f`

| Part | Meaning |
|---|---|
| `dist 158.6 px` | distance travelled since the object was first seen, in pixels |
| `v 0.01 px/f` | speed right now, in **pixels per frame** (multiply by the fps to get pixels per second: 0.01 × 29.83 ≈ 0.3 px/s) |
| `max 7.57` | top speed so far (pixels per frame) |
| `Down` | direction from where it was first seen (`Stationary` = hasn't really moved) |
| `259 f` | how many frames it has been followed |

* **Boxes have no names.** Your models learned one class (`object`). Notebook 3 adds names such as "person" or "bottle".
* **Still objects show a small distance.** Boxes wobble by a pixel or so every frame, and here that adds up (e.g. a still bottle reaching 10–40 px over 20 s). Notebook 3 has a wobble filter that removes this.
* **Distances are in pixels**, measured directly in the picture, because the camera is fixed (`CAMERA_IS_FIXED = True`).

---

## 3. How good these videos are

Scores on the exam part (from Notebook 2, compared with your hand-made annotations):

| Model + BoT-SORT | HOTA (main score) | MOTA | IDF1 | ID switches | Speed |
|---|---|---|---|---|---|
| **RT-DETR (trained)** | **0.829** | 0.921 | 0.960 | **0** | 34 FPS |
| Faster R-CNN (trained) | 0.822 | 0.930 | 0.965 | **0** | 20 FPS |
| *for comparison: YOLO11 original (pretrained videos)* | *0.749* | *0.804* | *0.905* | *1* | *74 FPS* |

Per video:

| Video | Model | Real objects | Boxes found | Boxes correct | Extra boxes | IDs used | IDs per real object |
|---|---|---|---|---|---|---|---|
| bolt | RT-DETR | 3 bolts | 76% | 91% | 14 | 3 | 1.0 |
| bolt | Faster R-CNN | 3 bolts | 77% | 97% | 5 | 3 | 1.0 |
| bottle | RT-DETR | 4 bottles | 99% | 97% | 37 | 7 | 1.0 |
| bottle | Faster R-CNN | 4 bottles | 99% | 98% | 31 | 6 | 1.0 |
| car | RT-DETR | 3 cars | 89% | 92% | 9 | 3 | 1.0 |
| car | Faster R-CNN | 3 cars | 89% | 92% | 10 | 4 | 1.0 |

**IDs per real object = 1.0** means every real object kept one ID the whole time: no ID swaps. Extra IDs are short extra tracks (for example on the hand that lifts a bottle).

---

## 4. What to look for in each video

**Bolt**
* The exam part has 3 bolts: **two standing upright** (exam frames ~53–112 and ~197–256) and **one lying flat** (~330–399).
* The training part had almost only lying bolts, so standing bolts are the hardest case. Expect some missed frames on them, mainly when a bolt enters or leaves the picture. The lying bolt is followed cleanly.
* Some "misses" are annotation mistakes: in this part, a few annotation boxes slide off the bolt as it tilts, or stay after the bolt has left.

**Bottle**
* 4 bottles. Each keeps one ID. Still bottles show `Stationary`; a bottle being lifted gets a moving arrow and `Up`, then leaves the picture.
* A short extra box can appear on the hand while it lifts a bottle.

**Car**
* 3 cars seen from above, driving through the picture (12.5 fps, so each frame is a bigger step).
* Each car keeps one ID. A few frames are missed when a car is only partly inside the picture.

---

## 5. Remaking the videos
* Run **Notebook 2** again (Run All). It reuses saved detections, so it's faster than the first time.
* The videos for the best combination are overwritten. Videos of other combinations stay until you delete them.
* For a tracked video of a **whole** video (not only the exam half), use `VIDEOS_TO_TRACK` in Notebook 2 (results in `processed_videos\custom\`), or use **Notebook 3**.
