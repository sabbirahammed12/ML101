# Motion Detection, Tracking and Movement Measurement

Find objects in a video, follow each one with a stable ID, and measure **how far, how fast and in which direction** it moves.
The project is three Jupyter notebooks that run locally on Windows with an NVIDIA RTX 4060 (8 GB).

```
 your videos + annotations
          │
          ▼
 ┌─────────────────────────┐   ┌──────────────────────────────┐   ┌──────────────────────────────┐
 │ 01  Model Training      │──►│ 02  Model Benchmarking       │──►│ 03  Analyze Any Video        │
 │ teach 4 detectors your  │   │ test them (+ 4 trackers) on  │   │ run the best combination on  │
 │ objects                 │   │ unseen frames, pick the best │   │ ANY video, no annotation     │
 └─────────────────────────┘   └──────────────────────────────┘   └──────────────────────────────┘
   "study"                        "exam"                             "use it"
```

| Notebook | What it does | Needs annotations? |
|---|---|---|
| `01_Model_Training.ipynb` | Prepares your data, trains (fine-tunes) YOLOv8, YOLO11, RT-DETR and Faster R-CNN on your objects | Yes |
| `02_Model_Benchmarking.ipynb` | Tests original vs trained models with 4 trackers, measures movement, makes videos, charts and a report | Yes (for the scores) |
| `03_Analyze_Any_Video.ipynb` | Finds, follows and measures every object in any new video, using the best models | **No** |

---

## Contents
1. [Quick start](#1-quick-start)
2. [Requirements and one-time setup](#2-requirements-and-one-time-setup)
3. [Folder layout](#3-folder-layout)
4. [Preparing your data (annotation)](#4-preparing-your-data-annotation)
5. [Notebook 1: Model Training](#5-notebook-1-model-training)
6. [Notebook 2: Model Benchmarking](#6-notebook-2-model-benchmarking)
7. [Notebook 3: Analyze Any Video](#7-notebook-3-analyze-any-video)
8. [Results on our data](#8-results-on-our-data)
9. [Glossary of scores](#9-glossary-of-scores)
10. [Troubleshooting](#10-troubleshooting)
11. [Known limitations and next steps](#11-known-limitations-and-next-steps)

---

## 1. Quick start

| Step | What to do |
|---|---|
| 1 | One-time setup: create the Python environment ([Section 2](#2-requirements-and-one-time-setup)) |
| 2 | Put videos in `datasets\raw\custom_videos` and one annotation file per video in `datasets\raw\custom_annotations` ([Section 4](#4-preparing-your-data-annotation)) |
| 3 | **Notebook 1:** set `MODEL_TO_TRAIN = ["YOLOv8", "YOLO11", "RT-DETR", "FasterRCNN"]`, then **Run All** |
| 4 | **Notebook 2:** **Run All**. It finds the trained models by itself and writes `reports\benchmark_report.md` |
| 5 | **Notebook 3:** put any videos in `new_videos`, **Run All**. Results appear in `video_results\<video name>\` |

Each notebook has one **settings cell** at the top. That is normally the only cell you edit.

---

## 2. Requirements and one-time setup

**Hardware:** NVIDIA GPU with CUDA (tested on an RTX 4060 8 GB). A CPU works, but is very slow.

**Software:** Windows 10/11, Python 3.11, VS Code with the Jupyter extension (or Jupyter Notebook).

Create a separate environment inside the project folder, so nothing else on your PC changes:

```bat
cd /d "D:\VIDEO TRAIN MODEL"
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install ipykernel
```

Then in VS Code: open the folder, open a notebook, **Select Kernel → Python Environments → `.venv`**.

* The setup cell of each notebook (right after the settings cell) installs any missing packages (Ultralytics, OpenCV, TrackEval, and so on) into this environment.
* **Every downloaded model** goes into `D:\VIDEO TRAIN MODEL\pretrained_weights`. The first run needs internet.
* Check the hardware cell's output: it must show your GPU (`cuda: True`). If it says CPU, the wrong kernel is selected.

---

## 3. Folder layout

Everything lives in the project folder (`PROJECT_FOLDER`, default `D:\VIDEO TRAIN MODEL`). The folders are created automatically.

```
D:\VIDEO TRAIN MODEL\
├── 01_Model_Training.ipynb
├── 02_Model_Benchmarking.ipynb
├── 03_Analyze_Any_Video.ipynb
├── README.md
├── configurations\
│   ├── project_config.yaml          shared settings for all notebooks (written by Notebook 1)
│   ├── dataset_splits.json          which frames are train / validation / test
│   └── general_lookalikes.json      Notebook 3: everyday names your objects get (learned automatically)
├── datasets\
│   ├── raw\custom_videos\           YOUR VIDEOS (bolt-detection.mp4, ...)
│   ├── raw\custom_annotations\      YOUR ANNOTATIONS (bolt-detection.txt, ...)
│   └── CUSTOM\train|validation|test\ prepared frames + annotations (made by Notebook 1)
├── pretrained_weights\              every downloaded model (yolov8s.pt, yolo11s.pt, rtdetr-l.pt, torch\...)
├── trained_models\<model>\<run>\    your trained models: weights\best.pt, last.pt, train_info.json, val_results.json
├── training_logs\                   training logs, per-epoch tables, curves, training_summary.csv
├── benchmark_results\               Notebook 2 tables (pretrained\, fine_tuned\, comparisons\)
├── processed_videos\                Notebook 2 videos (pretrained\, fine_tuned\, custom\)
├── reports\                         benchmark_report.md + figures\
├── new_videos\                      Notebook 3 INPUT: put any videos here
└── video_results\<video name>\      Notebook 3 OUTPUT: tracked video, movement table, tracks, summary
```

> **Copy, don't move.** If you move `trained_models` out of the project folder (for example to zip it), Notebook 1 trains again from scratch and Notebooks 2 and 3 can't find the models.

---

## 4. Preparing your data (annotation)

Annotation (drawing boxes by hand) is only needed to **teach** the models (Notebook 1) and to **test** them (Notebook 2). Notebook 3 needs no annotation.

### 4.1 Annotate in CVAT
1. Create a task, add the label (e.g. `object`) and upload the video.
2. Choose **Track** mode and draw a **tight** box around each object, touching its edges. Move forward a few frames and adjust the box: CVAT fills in the frames between.
3. **End the track when the object leaves the picture** (the "outside" button, or **N**). Otherwise the box stays on empty space.
4. Keep **one ID per object** from the moment it appears until it leaves. Don't let two objects swap IDs.
5. Press **Ctrl+S** (save), then **Export task dataset → MOT 1.1**.

### 4.2 Put the files in place
1. Unzip the export and take `gt\gt.txt`.
2. Rename it to the **video's name** with `.txt` (`bolt-detection.mp4` → `bolt-detection.txt`). Turn on file-name extensions in Windows so you don't end up with `.txt.txt`.
3. Put the video in `datasets\raw\custom_videos` and the `.txt` in `datasets\raw\custom_annotations`.

Each line of the file is one box: `frame, id, x, y, width, height, 1, 1, 1` (MOT format).

### 4.3 How the data is split
* **Fewer than 6 videos** (our case, a time split): in each video, the **first half** is for learning (its last 15% is used to check progress during training) and the **second half** is the exam for Notebook 2. Example: bolt video (901 frames) = learn 1–382, check 383–450, exam 451–901.
* **6 or more videos:** whole videos go to train, validation or test.
* Frames are never split at random, so the exam is always on frames the model never saw.
* If you change videos or annotations, the split is rebuilt automatically and the models are trained again (in new run folders).

**Tip:** the exam half should contain the same kinds of situations as the learning half. In our bolt video, bolts were lying in the first half but standing in the second, which made the bolt exam much harder (see [Section 8](#8-results-on-our-data)).

---

## 5. Notebook 1: Model Training

### 5.1 Settings
| Setting | Meaning |
|---|---|
| `PROJECT_FOLDER` | the project folder, the same in all three notebooks |
| `DATASET` | `"CUSTOM"` = your videos. `"DEMO"` = built-in practice data. Public sets: `"MOT17"`, `"MOT20"`, `"DANCETRACK"`, `"KITTI"` |
| `VIDEO_FOLDER`, `ANNOTATION_FOLDER` | where your videos and `.txt` annotations are |
| `MODEL_TO_TRAIN` | one model (`"YOLOv8"`) or a list trained one after another: `["YOLOv8", "YOLO11", "RT-DETR", "FasterRCNN"]`. Finished models are skipped |
| `RUN_TRAINING` | `False` = only prepare and check the data |
| `EPOCHS`, `BATCH_SIZE`, `IMAGE_SIZE` | `None` = the defaults below (recommended) |

### 5.2 What happens, in order
1. **Setup:** installs packages and confirms the GPU.
2. **Data check (Section 2.2):** counts videos and annotation files, matches them by name and prints **READY** or **NOT READY** (with the reason).
3. **Prepare:** cuts the videos into pictures, splits them (Section 4.3) and checks the boxes for mistakes.
4. **Download:** fetches the original model (trained on 80 everyday object types, COCO).
5. **Train:** a progress bar for each epoch, plus a line after each epoch with the time left and the finish time.
6. **Validate:** precision, recall and mAP on the "check" part, plus training curves.
7. **Save:** everything Notebooks 2 and 3 need.

An **epoch** is one pass through all the training pictures. The best epoch is saved as `best.pt`. Training stops early when the score has not improved for a while.

### 5.3 The four models and their default settings (tuned for 8 GB)
| Model | How it looks at a picture | Size | Defaults |
|---|---|---|---|
| **YOLOv8s** | one quick look over a grid, very fast | 11 M parameters | 50 epochs, batch 16, 640 px |
| **YOLO11s** | newer YOLO, same idea | 9 M | 50 epochs, batch 16, 640 px |
| **RT-DETR-l** | transformer: sees the whole scene at once | 33 M | up to 100 epochs, batch 4, AdamW lr 1e-4, `warmup_bias_lr 0`, `nbs 16`, patience 30 |
| **Faster R-CNN** (ResNet-50 FPN v2) | two steps: suggest places, then check each | 43 M | 12 epochs, batch 2, SGD lr 0.01, 640–1088 px |

**Why RT-DETR has special settings:** with the YOLO defaults, its "bias" settings got a learning rate 1000x too high during the first epochs, which scrambled the model (validation mAP50 0.11). It also updated only about 5 times per epoch. The fixed settings brought it to 0.89.

All models learn **one class** (`object` by default): they find your objects, but don't say which kind.

### 5.4 Outputs
* `trained_models\<model>\<run>\weights\best.pt`: the trained model (`last.pt` is for resuming)
* `trained_models\...\train_info.json`, `val_results.json`: training details and validation scores
* `training_logs\`: log file, per-epoch table, curves and `training_summary.csv` (all runs)

### 5.5 Good to know
* **Stopped halfway?** Run All again: it continues from `last.pt`.
* **Already trained?** A finished run with the same settings is reused, not retrained (`FORCE_RETRAIN = True` forces it).
* **Different settings = a new run folder.** The run name ends in a settings code, e.g. `CUSTOM_rtdetr-l_640_e58b0b`.
* **Failed training** is flagged: `WARNING: <model> run <name> scored far below the best model`.
* **Out of GPU memory:** the batch is halved automatically. Otherwise set `BATCH_SIZE = 8` (or 4).

---

## 6. Notebook 2: Model Benchmarking

It never trains anything. It tests the models on the **exam** part (the second half of each video).

### 6.1 Settings
| Setting | Meaning |
|---|---|
| `PROJECT_FOLDER` | same as Notebook 1 |
| `VIDEOS_TO_TRACK` | optional list of extra videos (no annotation needed) to track from start to end |
| `CAMERA_IS_FIXED` | `True` (default) = tripod / fixed camera: movement measured directly in the picture. `False` = moving camera: camera motion is removed first |

Advanced (Section 1.3): `PRETRAINED_MODELS`, `TRACKERS`, `FINETUNED_SELECTION` (`"latest"` run per model), `RUN_EXPERIMENT_A/B`, `FORCE_RERUN`.

### 6.2 What it does
1. **Experiment A:** tests the **original** models (YOLOv8, YOLO11, RT-DETR, Faster R-CNN) and **MOG2** (motion detection without AI).
2. **Experiment B:** tests **your trained** models. It finds them automatically and accepts only runs trained on the same split, so the exam frames were never seen.
3. **Every model is combined with 4 trackers**, 16 or more "teams":

   | Tracker | How it follows objects |
   |---|---|
   | **ByteTrack** | position and motion only, the fastest |
   | **BoT-SORT** | like ByteTrack, with better motion prediction. Best on our videos |
   | **OC-SORT** | better at finding an object again after it was hidden |
   | **DeepSORT** | also remembers what each object looks like, the slowest |

4. **Experiment C:** original vs trained, for every team.
5. **Movement:** distance, speed and direction of every tracked object.
6. **Optical flow:** Lucas-Kanade, Farneback and RAFT (motion measured from pixels, as an extra comparison).
7. **Videos, charts and the report.**

Detections are cached, so running it again is much faster. A metric without the ground truth it needs is reported as **unavailable**, never invented.

### 6.3 Outputs
| File | Content |
|---|---|
| `reports\benchmark_report.md` | the final report: best team, recommendations, interpretation |
| `reports\figures\*.png` | accuracy, speed, before vs after training, movement error |
| `benchmark_results\pretrained\benchmark.csv`, `fine_tuned\benchmark.csv` | all scores of every team |
| `benchmark_results\comparisons\pretrained_vs_finetuned.csv` | how much training helped |
| `benchmark_results\*\movement\*.csv` | per-object distance, speed, direction |
| `processed_videos\pretrained\` and `processed_videos\fine_tuned\` | exam videos of the best team: original \| tracked side by side |
| `processed_videos\custom\` | the `VIDEOS_TO_TRACK` videos + their movement tables |

---

## 7. Notebook 3: Analyze Any Video

Give it **any video**, even one with no annotations and objects it has never seen. For every object it reports **what it is**, a **stable ID**, and **how much it moved**. It's built to be turned into an app later.

### 7.1 How it works
```
video ──► 1. FIND ─────────────────────────────────► 2. FOLLOW ──► 3. MEASURE ──► results
            your RT-DETR + Faster R-CNN (merged)       BoT-SORT      distance, speed,
            + general model (YOLO11, 80 everyday types)              direction, time moving
            + motion catcher (anything else that moves)
```

**1. Find (every frame)**
* **Your two trained models are merged** (weighted boxes fusion): boxes both models put on the same object become one box. A box only one model believes in counts half.
* **The general model** (YOLO11, 80 everyday types such as person, car, dog) adds objects your models don't know.
* **The motion catcher** (MOG2) adds other moving things, but only with a fixed camera, and only if they last at least 1 s and really move.
* **Naming:** when your models and the general model find the same thing:
  * it stays **your object** if the general model calls it a name it also gives your objects (the **look-alike list**, learned automatically from Notebook 1's training pictures; for us: bottle, toothbrush (bolts), car, cell phone and boat (cars seen from above)). The general model's guess is shown in the `also_looks_like` column;
  * it becomes the general model's object if that model is sure (>= 0.5) it is something else, e.g. a **person**.

**2. Follow:** BoT-SORT gives every object an ID that stays the same while it is visible. Each object's name is decided by a vote over all its frames.

**3. Measure:** position = box centre, smoothed. A **wobble filter** counts distance only once the object has moved 3 px from where it last stood, so still objects show 0. Optional conversion to metres.

**Clean-up rules** (each was checked on our data):
* Tracks shorter than 0.3 s are dropped (flicker).
* A track must be seen with at least 0.5 confidence once.
* "Your object" tracks need a median confidence of at least `MY_OBJECT_STRICTNESS` (0.75). This removed glass doors that looked a bit like bottles (0.52–0.58), while real objects scored 0.95–0.99.
* Trained runs that failed in Notebook 1 (validation mAP50 < 0.5) are never used.

### 7.2 Settings
| Setting | Default | Meaning |
|---|---|---|
| `PROJECT_FOLDER` | `D:\VIDEO TRAIN MODEL` | where the trained models are |
| `VIDEOS` | `...\new_videos` | video files and/or folders |
| `OUTPUT_FOLDER` | `...\video_results` | one sub-folder per video |
| `CAMERA_IS_FIXED` | `True` | `False` for handheld or moving cameras (also turns the motion catcher off) |
| `FIND_ANY_OBJECT` | `True` | use the general model (80 everyday types) |
| `MOTION_FALLBACK` | `True` | use the motion catcher |
| `USE_FASTER_RCNN` | `True` | `False` = RT-DETR only, about 2x faster, slightly less precise |
| `MY_OBJECT_NAME` | `None` | name for your objects (`None` = Notebook 1's name, `object`) |
| `MY_OBJECT_STRICTNESS` | `0.75` | higher = fewer false alarms, lower = finds unusual versions of your objects |
| `PIXELS_PER_METER` | `None` | e.g. `850` gives metres and m/s |
| `SAVE_VIDEO`, `SIDE_BY_SIDE` | `True`, `False` | annotated video; original \| tracked next to each other |
| `MAX_SECONDS` | `None` | e.g. `10` = only the first 10 s (quick test) |

Fine-tuning values are in the `ADV` dictionary in Section 2 (thresholds, merge IoU, general model file, and so on). The defaults were tested on our data.

### 7.3 Outputs (`video_results\<video name>\`)
| File | Content |
|---|---|
| `<name>_tracked.mp4` | the video with coloured boxes, `ID name` tags, movement trails, direction arrows and a live panel (objects that moved most first) |
| `<name>_movement.csv` | **one row per object** (columns below) |
| `<name>_tracks.csv` | one row per object per frame: `frame, time_s, id, name, x1, y1, x2, y2, cx, cy, score, found_by` |
| `<name>_summary.json` | everything in one file: video info, settings, models used, the look-alike list, objects, warnings, file paths |

**Movement table columns:** `id`, `name`, `also_looks_like`, `found_by` (trained model / general model / motion), `first_seen_s`, `last_seen_s`, `seconds_visible`, `distance_px` (the real path, wobble removed), `net_displacement_px` (start to end in a straight line), `avg_speed_px_per_s`, `avg_speed_while_moving_px_per_s`, `top_speed_px_per_s`, `seconds_moving`, `direction` (right, up-left, ..., or not moving), start/end position, `mean_confidence`, `frames_tracked`. With `PIXELS_PER_METER` set, `px` becomes `m`.

### 7.4 Robustness
* any format OpenCV reads (mp4, avi, mov, mkv, ...), any size, any length (frames are streamed, nothing is unpacked to disk)
* wrong or missing frame rate → 30 fps assumed, with a note
* black-and-white or 4-channel videos, unreadable frames skipped
* damaged files: clear message, the other videos continue
* GPU memory full: memory freed, then Faster R-CNN switched off if needed
* stop button: everything processed so far is still saved
* a background that moves (conveyor belt, water) triggers a note about `CAMERA_IS_FIXED`
* missing models: it runs with what is available (even the general model alone)

### 7.5 Speed
About **10–11 frames per second** on an RTX 4060 with everything switched on, so a 1-minute 30 fps video takes about 3 minutes. `USE_FASTER_RCNN = False` roughly doubles the speed.

### 7.6 For the app
```python
summary, table = analyze_video(r"D:\path\video.mp4", r"D:\path\output_folder")
# summary = the same dict as <name>_summary.json, table = the movement table (pandas DataFrame)
```
Section 3 (the engine) has no notebook-only code. The models are loaded once, and `analyze_video` can be called for each uploaded video.

---

## 8. Results on our data

Data: 3 annotated videos: **bolts** on a conveyor belt (901 frames), **bottles** on a table (1189 frames), **cars** from above (377 frames). Results from 4 December 2026, RTX 4060.

### 8.1 Training (Notebook 1, validation part)
| Model | mAP50 | mAP50-95 | Epochs | Training time |
|---|---|---|---|---|
| YOLOv8s | 0.909 | 0.816 | 50 | 6 min |
| YOLO11s | 0.907 | 0.803 | 50 | 6 min |
| RT-DETR-l | 0.892 | 0.809 | 62 (best 32) | 28 min |
| Faster R-CNN | 0.918 | 0.795 | 12 | 11 min |

### 8.2 Benchmark (Notebook 2, exam half, best tracker = BoT-SORT for every model)
| Trained model + BoT-SORT | HOTA | MOTA | IDF1 | ID switches | Speed |
|---|---|---|---|---|---|
| **RT-DETR** | **0.829** | 0.921 | 0.960 | 0 | 34 FPS |
| Faster R-CNN | 0.822 | 0.930 | 0.965 | 0 | 20 FPS |
| YOLOv8 | 0.809 | 0.877 | 0.938 | 0 | 86 FPS |
| YOLO11 | 0.806 | 0.870 | 0.926 | 1 | 74 FPS |
| *best original (YOLO11, untrained)* | *0.749* | | | | |

* Training improved **all 16** model + tracker teams (HOTA median +45%).
* **Bolts** were the hard case: standing bolts were found 76–77% of the time by RT-DETR and Faster R-CNN, but only 45–59% by the YOLOs. Bottles were about 99% for all models, and cars 87–89% (YOLO11 55%).
* **Merging** RT-DETR + Faster R-CNN (used in Notebook 3): HOTA **0.831** (RT-DETR alone 0.829), and **96%** of boxes correct (RT-DETR alone 92%).

### 8.3 Notebook 3 checked against our hand-made annotations
| Video | Objects | Found | Correct name | Same ID throughout | Boxes found |
|---|---|---|---|---|---|
| People (never trained on, 50 s) | 7 people | 7/7 | 7 person | 7/7 | 88% |
| Bottles (40 s) | 7 bottles | 7/7 | 7 object (looks like: bottle) | 7/7 | 99% |

Still bottles show 0 px moved. The hands reaching in are labelled "person", which is correct even though they were never annotated.

---

## 9. Glossary of scores

All scores run from 0 to 1 (higher is better) unless noted.

| Score | Meaning in simple words |
|---|---|
| **Precision** | of the boxes the model drew, how many were real objects |
| **Recall** | of the real objects, how many the model found |
| **mAP50** | detection accuracy: a box counts if it overlaps the real one by at least 50% |
| **mAP50-95** | stricter detection accuracy: the box must also be well placed |
| **HOTA** | **main tracking score**: finding objects *and* keeping the same ID |
| **MOTA** | tracking score that counts misses, false boxes and ID mix-ups (can be negative) |
| **IDF1** | how well each object keeps its own ID |
| **ID switches** | how often an object's ID changed (lower is better) |
| **FPS** | frames per second the system can process (higher is faster) |
| **Epoch** | one pass of training through all training pictures |

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `Error importing BURST ... No module named 'tabulate'` | harmless (TrackEval). To hide it: `pip install tabulate` |
| Hardware cell shows CPU / training is very slow | wrong kernel: select the project's `.venv` |
| `CUDA out of memory` | Notebook 1: `BATCH_SIZE = 8` or `4`. Notebook 3: `USE_FASTER_RCNN = False` |
| Data check says **NOT READY** | annotation file name must equal the video name (`walk1.mp4` → `walk1.txt`), and watch for `.txt.txt` |
| A model trains again unexpectedly | `trained_models` was moved or deleted: copy folders when zipping, don't move them |
| A model scores far below the others (e.g. mAP50 0.1) | its training failed: check its curves and `training_logs\`. Notebook 3 skips such runs |
| Distances look wrong | set `CAMERA_IS_FIXED` correctly (`True` for tripod / fixed cameras) |
| Things that only look like your objects are counted (e.g. doors) | raise `MY_OBJECT_STRICTNESS` (e.g. 0.85) |
| Unusual versions of your objects are missed | lower `MY_OBJECT_STRICTNESS` (e.g. 0.6), or add training videos showing them |
| A person or other everyday thing is called "object" | Notebook 3 needs Notebook 1's `datasets` folder to learn the look-alike list. Check Section 2's printout |
| A video can't be opened | convert it to `.mp4` (H.264) and try again |

---

## 11. Known limitations and next steps

**Limitations**
* **No AI is perfect on every video.** Accuracy on new videos depends on how similar they are to the training data.
* Your models know only the kinds of objects you annotated; the general model knows 80 everyday types. A **still** object that is neither can't be found (the motion catcher only sees moving things).
* The general model sometimes guesses wrong names (a bolt as "toothbrush", a white bag as "kite") or briefly imagines an object.
* Our bolt training data had almost only **lying** bolts. Standing bolts were found about 76% of the time.
* Bolt annotations in the second half slide off the bolts as they tilt, and stay on after the bolt leaves. This lowers the bolt scores.
* The car video is short (50 training boxes).

**Next steps**
1. Fix the bolt annotations (end tracks when bolts leave, keep boxes on the bolt).
2. Add videos with **standing bolts at different angles** and more car footage, then retrain all models (Notebook 1) and re-run Notebook 2.
3. Turn Notebook 3 into an app (e.g. a small web app where you upload a video and get the tracked video and movement table), using `analyze_video`.
