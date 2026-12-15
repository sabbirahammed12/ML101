# Event Detection and Live Alerts — Individual Contribution

**Author:** Tahsina Mamun Niha
**Branch:** `Tahsina-Mamun-Niha`
**Project:** ML101 — object detection and tracking in video

This file documents only my own individual contribution to the team
project. For the shared project setup, see the main `README.md`.

---

## 1. What this contribution is

The team's shared tracker (YOLOE/YOLO + ByteTrack) follows objects frame by
frame and gives each one an ID and a bounding box. On its own, that answers
*"where is object 7 right now?"* but not *"did anything happen?"*.

I built a layer on top of the tracker's output that turns raw positions into
**events**:

- **Line crossing** — an object crossed a marked line, with direction (e.g.
  "entered through the gate").
- **Zone entry / exit** — an object went into, or came out of, a marked area.
- **Dwell alert** — an object stayed inside a zone longer than a set time.
- **Zone occupancy** — how many objects are inside a zone at every moment
  (the running "crowd level"), separate from the enter/exit timeline.

I then built the tools to measure how trustworthy these events are when
computed from the team's **real tracker output**, compared with computing
them from **hand-corrected ground truth** — and to find out *why* they
differ when they do. I tested this on three of the team's videos, not one,
so the findings are not specific to a single scene.

## 2. Why this contribution

My original plan was a different feature: appearance-based re-identification,
so the tracker could recognise an object again after losing it. Before
building it, I measured how much of the tracker's total error was actually
caused by identity mistakes (wrong/switched IDs) versus plain detection
errors (missed or false boxes), using the team's own ground-truth videos.

| Video | IDF1 | Detection-only F1 | Gap attributable to ID errors |
|---|---|---|---|
| street-pedestrians | 0.43 | 0.53 | 0.10 |
| store-aisle | 0.79 | 0.92 | 0.13 |
| person-bicycle-car | 0.61 | 0.63 | 0.02 |

Identity errors explained only a small part of the total error on every
video tested — at most 0.13, and as low as 0.02 on the person-bicycle-car
video. Building a re-identification feature would have had very little
measurable benefit for a lot of work, so I changed direction with evidence
before investing the time, rather than discovering this afterward.

Event detection was chosen instead because it:
- directly matches the project brief — *"objects moving from one place to
  another"* becomes *"entering/leaving a named place"* and *"crossing a
  line between two places"*;
- works on the output of **any** tracker the team produces (the shared
  code, the Colab notebook, or a teammate's own model), since it only reads
  a standard frame/id/box text format — it needed no changes to anyone
  else's code;
- does not overlap UI, camera quality, trajectory/speed analysis, or
  benchmarking, which my teammates already own.

## 3. How it works

All code lives under `events/` and `reid/` on my branch. `events/INDEX.md`
lists the exact order to run the scripts in.

| File | What it does |
|---|---|
| `reid/run_baseline.py` | Runs the team's standard tracker (YOLO11n + ByteTrack) on a video, saves its output in MOT format |
| `reid/score.py` | Scores a tracker's output against ground truth: MOTA, IDF1, detection-only F1 |
| `events/geometry.py` | Core geometry: turn a box into one tracked point; test if a point is inside a zone (polygon); test if a line segment crossed a given line, and which direction |
| `events/config.py` | Where each video's lines and zones are (pixel coordinates), chosen from the ground-truth paths and checked visually. Covers three videos: `street`, `store`, `pbc` |
| `events/detect_events.py` | Reads a tracker's output and finds every line-crossing, zone-enter, zone-exit and dwell-alert event |
| `events/preview_frame.py` | Draws the lines, zones and boxes on one video frame, to check placement by eye |
| `events/compare_events.py` | The core evaluation: computes events from ground truth (what really happened) and from the tracker's output (what was reported), matches them, and reports precision/recall/F1 per event type |
| `events/make_oracle.py` | A diagnostic: takes the tracker's boxes but gives each one the *correct* ID wherever it matches a real person — isolates "lost track of who's who" from "missed/invented boxes" |
| `events/filter_tracks.py` | Tests a simple fix: ignore tracker IDs that live for less than a minimum time, to see if that removes false events |
| `events/occupancy.py` | How many objects are inside each zone at every moment — peak and average occupancy over time |
| `events/make_demo.py` | Renders a video with the zones/lines, boxes, live event counters, and on-screen alert banners |
| `events/INDEX.md` | The order to run these scripts in, and what each one produces |

Every file with logic of its own (`geometry.py`, `detect_events.py`,
`compare_events.py`, `occupancy.py`) has a **self-test** built in
(`python <file>.py selftest`) that checks the code against made-up data
where the correct answer is known in advance. All self-tests pass.

## 4. Results

**Detection vs. identity split** — the evidence behind the change of plan
(see §2), measured on all three test videos.

**Event-level accuracy** — the tracker's reported events compared with the
real events from ground truth, using `compare_events.py`:

| Video | Real events | Reported | Matched | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| street (100 frames) | 15 | 15 | 11 | 0.73 | 0.73 | 0.73 |
| store (3921 frames) | 16 | 21 | 11 | 0.52 | 0.69 | 0.59 |
| pbc (647 frames) | 7 | 11 | 4 | 0.36 | 0.57 | 0.44 |

Notable per-video weak points:
- **street:** the tracker reported **0 of 3** real line crossings.
- **pbc:** the tracker reported **0 of 2** real dwell alerts correctly — it
  reported 3 dwell events in total, but matched none of the real ones,
  showing the *timing* was wrong even though the *count* looked plausible.

**Oracle test** — same tracker boxes, but with correct IDs restored
wherever possible, using `make_oracle.py`:

| Video | Baseline event F1 | Oracle event F1 | Change |
|---|---|---|---|
| street | 0.73 | 0.71 | none |
| store | 0.59 | 0.65 | small |
| pbc | 0.44 | 0.50 | small |

**Conclusion:** fixing identity does *not* fix most of the event errors, on
any of the three videos tested. Inspecting the oracle's tagged events showed
most false events came from boxes matching no real person at all — i.e. the
problem is detection quality, not ID tracking. This is consistent with the
small identity-only gaps found in §2, and the pattern held even on
person-bicycle-car, where the identity gap was smallest (0.02) and the
oracle correspondingly helped least.

**Short-track filter** — ignore any ID seen for less than N seconds, using
`filter_tracks.py`:

| Video | 0 s (no filter) | 0.5 s | 1 s | 2 s |
|---|---|---|---|---|
| street F1 | 0.73 | **0.79** | 0.67 | 0.57 |
| store F1 | 0.59 | 0.59 | 0.59 | 0.59 |

A 0.5 s minimum helps on the short, high-flicker clip but does nothing on
the longer one. The store video's false events come from longer-lived false
tracks and from real objects flickering at a zone boundary, which a simple
length filter cannot catch.

**Zone occupancy** — peak and average crowd level, using `occupancy.py`:

| Video, zone | GT peak / average | Baseline peak / average |
|---|---|---|
| street, lamp area | 5 / 3.42 | 5 / 2.50 |
| store, back of aisle | 2 / 0.82 | 2 / 0.88 |
| pbc, far lane | 1 / 0.18 | 2 / 0.18 |

Peak occupancy matched exactly on street and store even with a flawed
tracker; on pbc the baseline slightly over-counted the peak (2 vs 1), one
more sign of the false-detection problem identified above. The pbc zone is
sparsely used overall (low average on both), so this result is a real but
minor data point compared with street and store.

## 5. Demonstration

`make_demo.py` renders each video with the lines/zones drawn, boxes and IDs
on every tracked object, a running total in the corner, and a red alert
banner whenever an event fires. Demo videos were produced for all three test
videos, each with a ground-truth version (showing the logic working as
designed) and a baseline-tracker version (showing its real mistakes, such as
an ID flickering out and back into a zone on consecutive frames and
producing two false events in a row, or a line-crossing counter staying at
zero for an entire video). Watching the GT and baseline versions side by
side is the clearest way to see where the system works and where it is
limited by the underlying tracker.

## 6. Honest limitations

- **Small event counts.** 7–21 events per video means one event changes a
  percentage by 5–14 points — these are pilot-scale results, not
  statistically robust ones.
- **Line/zone positions are mine**, chosen from the ground-truth paths and
  checked visually on one frame each, not independently validated.
- **The filter's "best" setting (0.5 s) was found on the same data it is
  evaluated on** — a demonstration that short-track filtering *can* help,
  not a validated, generalisable setting. It was not re-tested on pbc.
- **Offline, not real-time.** The event and filtering scripts need the
  whole track in advance; the project brief asks for real-time tracking,
  which was not addressed standalone by this contribution.
- **Edge-case event logic:** the oracle test showed that even correctly
  identified objects sometimes generate duplicate enter/exit events right
  at a zone boundary — a limitation of the debounce logic, not the tracker.
- **The pbc "far lane" zone is lightly used** in this clip, so its
  occupancy result is a minor data point rather than a strong one — it is
  included for completeness and consistency with the other two videos.

## 7. How to reproduce

From the project root, with the virtual environment active (see also
`events/INDEX.md` for the full ordered list):

```
python reid/run_baseline.py street
python reid/score.py street baseline
python events/detect_events.py street baseline
python events/compare_events.py street baseline
python events/make_oracle.py street baseline
python events/compare_events.py street oracle
python events/filter_tracks.py
python events/occupancy.py street baseline
python events/make_demo.py street baseline
```

Replace `street` with `store` or `pbc` for the other two test videos. Every
script also accepts `selftest` as its first argument to run its built-in
checks with no video required.