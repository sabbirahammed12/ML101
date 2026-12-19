# RT-Track: Real-Time Tracking of Moving Objects

**CSE445 · Section 7 · Group 7** — North South University

| Member | ID | Main part |
|---|---|---|
| Sabbir Ahammed | 2131846042 | Model training and benchmarking (Notebooks 1–3), result videos |
| Anika Afrin Toma | 2132041642 | Hand-labelled ground truth (CVAT), automatic annotation, tracker comparison |
| Tahsina Mamun Niha | 2131302642 | Error analysis, event detection (line crossing, zones, dwell time) |
| Md. Maruf Parvez | 2211865042 | Camera Detector Android app, live phone tracking |

**Task:** find 10 videos online showing objects moving from one place to another, then build a machine learning model that accurately tracks the locations of these moving things in real time.

---

## What it does

RT-Track finds every moving object in a video or a live phone camera, gives each one a number (ID) that stays the same while it moves, and measures how far, how fast and in which direction it travels.

```
 video / phone camera
        │
        ▼
 ┌─────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────────────┐
 │   DETECT    │ → │   PREDICT    │ → │    MATCH     │ → │       TRACKS         │
 │ fine-tuned  │   │ Kalman filter│   │  Hungarian   │   │ ID, name, box, speed │
 │ RT-DETR,    │   │ per object   │   │ (BoT-SORT)   │   │ distance, direction  │
 │ YOLO11s,    │   └──────────────┘   └──────────────┘   └──────────────────────┘
 │ MOG2 motion │
 └─────────────┘
```

* **Your objects** (bolts, bottles, cars) are found by detectors we fine-tuned on our own labelled videos.
* **Everyday objects** (people, cups, bikes …) are found by YOLO11s, pretrained on 80 object types.
* **Anything else that moves** is caught by MOG2 background subtraction (fixed camera).
* **BoT-SORT** links the boxes from frame to frame so every object keeps its ID.

---

## Results

| Setup (fine-tuned, on unseen test video) | HOTA | IDF1 | ID switches | Speed |
|---|---|---|---|---|
| **RT-DETR + Faster R-CNN merged + BoT-SORT** | **0.831** | – | – | ~9 FPS (offline) |
| **RT-DETR + BoT-SORT** (used live) | 0.829 | 0.960 | 0 | 34 FPS |
| Faster R-CNN + BoT-SORT | 0.822 | 0.965 | 0 | 20 FPS |
| YOLOv8 + ByteTrack (fastest) | 0.791 | 0.924 | 2 | 120 FPS |
| MOG2 motion only (no training) | 0.201 | 0.176 | – | 73 FPS |

* Fine-tuning roughly **doubled** HOTA for RT-DETR (0.41 → 0.83) and Faster R-CNN (0.39 → 0.82).
* All four detectors reached about **0.9 mAP50** after training (F1 0.91–0.93).
* On a 2-core CPU with no GPU, our own tracker (YOLO11n ONNX + Kalman + Hungarian) runs at **2.16× real time** on all 10 videos (see `RESULTS.md`).

Full numbers, charts and discussion: `others/CSE445_Sec7_Group7_RT-Track_final-Report.pdf`.

---

## Run it

### 1. Install
Python 3.11 and an NVIDIA GPU are recommended.
```bash
pip install -r requirements.txt
```
`requirements.txt` installs PyTorch with CUDA 12.4 (GPU) and the versions we used (torch 2.6.0, ultralytics 8.4.226).

### 2. Start live tracking with the phone
1. Open the **Camera Detector** app on the Android phone and connect it to the PC with a USB cable (USB debugging on).
2. Run:
   ```bash
   python main.py
   ```
   `main.py` sets up the USB link (`adb forward`), checks that the app answers, loads the models and opens the live window.
3. Press **Start** on the phone to begin a session, **Cut** to end it, **Q** on the PC to quit.

Other sources:
```bash
python main.py --source http://192.168.0.105:8080/video   # phone over Wi-Fi (address shown in the app)
python main.py --source 0                                 # webcam
python main.py --source data/video/car-detection.mp4 --no-buttons   # a video file
python main.py --help                                     # all options
```

Useful options: `--live-models YOLOv8` (fastest), `--result-models RT-DETR+FasterRCNN` (most accurate result), `--output <folder>`, `--minutes 5`, `--rename toothbrush=bolt`.

**Trained models:** `main.py` reads the models trained in Notebook 1 from the project folder (default `D:\VIDEO TRAIN MODEL`; change it with `--project`). Without them it still tracks everyday objects and anything that moves.

### 3. Results
Each session is saved in `<project>/live_results/live_<date>_<time>/`:

| File | Content |
|---|---|
| `…_tracked.mp4` | video with boxes, IDs, names and trails |
| `…_movement.csv` | one row per object: distance, speed, top speed, direction, time moving |
| `…_tracks.csv` | one row per object per frame: position and box |
| `…_summary.json` | objects found, settings, files |

---

## Repository layout

```
main.py              starts live tracking (phone camera, webcam or video file)
README.md            this file
requirements.txt     libraries and versions
data/
  video/             the 3 training videos (bolt, bottle, car)
  Annotation/        their hand-made labels (MOT format, one .txt per video)
support/
  live_engine.py     the tracking engine used by main.py (from Notebook 4)
others/
  CSE445_Sec7_Group7_RT-Track_final-Report.pdf
  RT-Track_Group7_Final_Presentation.pptx
  CSE445_Sec7_Group7_Update_Report.pdf
  RT-Track_Group7_Update_Presentation.pptx
  1-minute demo video
RESULTS.md           CPU real-time benchmark of our own tracker
```

### The notebooks (project pipeline)

| Notebook | What it does | Main output |
|---|---|---|
| **01 Model Training** | Splits each labelled video in time (first half train, second half hidden test) and fine-tunes YOLOv8s, YOLO11s, RT-DETR-l and Faster R-CNN | trained models, `training_summary.csv` |
| **02 Model Benchmarking** | Tests every detector with ByteTrack, BoT-SORT, OC-SORT and DeepSORT, before and after training | `all_combinations.csv`, `benchmark_report.md`, charts |
| **03 Analyze Any Video** | Runs the best models on any new video: find, follow, measure | tracked video, movement table, model report |
| **04 Live Phone Camera** | The same, live from the phone; `main.py` is this notebook as a script | live window + saved sessions |

Other parts of the project: the **Camera Detector** Android app (Kotlin, CameraX), the **auto-annotation** Colab notebooks (YOLO11s + BoT-SORT → CVAT files), the **event layer** (line crossings, zone entry/exit, dwell alerts) and our own **rttrack** CPU tracker.

---

## Data

* **10 public videos** of moving objects (Intel IoT sample videos and OpenCV samples): bolts, bottles and produce on conveyor belts, cars, people, a store aisle, a street and a worker zone.
* **Training set:** bolt, bottle and car videos, labelled by hand in CVAT (`data/`).
* **Ground truth:** 5 more videos labelled by hand — 6,658 frames, 32 objects, 16,384 boxes — used to test the trackers.
* **Auto-annotated:** 6 extra videos labelled automatically (8,205 boxes), checked against the hand labels (all 32 of 32 objects found).

---

## Tools and references

YOLOv8 / YOLO11 / RT-DETR (Ultralytics), Faster R-CNN (torchvision), BoT-SORT, ByteTrack, OC-SORT, DeepSORT, MOG2 and optical flow (OpenCV), TrackEval (HOTA, MOTA, IDF1), CVAT (labelling), Android Studio / CameraX (app). Claude (Anthropic) was used as an AI assistant for coding help and drafting documents. Full reference list in the final report.
