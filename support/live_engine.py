"""RT-Track live engine (generated from 04_Live_Phone_Camera.ipynb, cells 1.1 to 4).

Do not run this file directly: run main.py in the repository root. main.py puts the
settings (PROJECT_FOLDER, CAMERA_SOURCE, ...) into the namespace first and then runs
this code in it, exactly as the notebook does cell by cell.
"""

# ## 1. Setup
# Packages, project folder, shared settings and GPU (the same as Notebook 3; nothing is reinstalled if it is already there).

# ---- notebook cell 4
import os, sys, subprocess, importlib
from pathlib import Path
import numpy as np

# Every download goes into the project folder (PROJECT_FOLDER from the settings cell):
#   pretrained_weights/            YOLO / RT-DETR weights
#   pretrained_weights/torch/      Faster R-CNN and RAFT weights (PyTorch cache)
#   pretrained_weights/Ultralytics Ultralytics settings + chart font
# This must happen before torch / ultralytics are imported (restart the kernel if they already were).
_root = Path(os.environ.get("MTB_ROOT") or globals().get("PROJECT_FOLDER") or ".").expanduser()
_root = (_root if _root.exists() else Path(".")).resolve()
os.environ["TORCH_HOME"] = str(_root / "pretrained_weights" / "torch")
os.environ["YOLO_CONFIG_DIR"] = str(_root / "pretrained_weights")

# TrackEval still uses np.float / np.int / np.bool (removed in NumPy >= 1.24); the aliases are the builtins.
for _alias, _typ in (("float", float), ("int", int), ("bool", bool)):
    if _alias not in np.__dict__:
        setattr(np, _alias, _typ)

INSTALL_MISSING = globals().get("INSTALL_MISSING", False)   # main.py: never installs anything
REQUIRED = {
    "ultralytics": "ultralytics>=8.3.0",
    "lap": "lap",                    # used by the trackers
    "psutil": "psutil",
    "tqdm": "tqdm",
    "scipy": "scipy",
    "yaml": "pyyaml",
    "cv2": "opencv-python",
}
for module, spec in REQUIRED.items():
    try:
        importlib.import_module(module)
    except Exception:
        if INSTALL_MISSING:
            print("pip install", spec)
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", spec])
            except Exception as e:
                print(f"  !! could not install {spec}: {e}")
        else:
            print(f"  missing: {module} ({spec})")
try:
    import torch, torchvision
except ImportError:
    raise ImportError("PyTorch is required. Install the CUDA build from https://pytorch.org/get-started/locally/ "
                      "(e.g. CUDA 12.x for an RTX 4060), then re-run this cell.")
import ultralytics
try:   # Ultralytics' fallback folders also point inside the project
    ultralytics.settings.update({"weights_dir": str(_root / "pretrained_weights"), "datasets_dir": str(_root / "datasets"),
                                 "runs_dir": str(_root / "training_logs" / "ultralytics_runs")})
except Exception as e:
    print("Could not update Ultralytics settings:", e)
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| ultralytics", ultralytics.__version__)
print("Downloads go to:", _root / "pretrained_weights")

# ---- notebook cell 5
import os, sys, json, time, math, random, shutil, platform, warnings, configparser, gc, contextlib, io, copy, hashlib, logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, List
from types import SimpleNamespace
import cv2, yaml, psutil
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 200, "display.max_columns", 50)

# ---------------- project root (both notebooks live here) ----------------
# PROJECT_FOLDER comes from the settings cell at the top of the notebook.
PROJECT_ROOT = Path(os.environ.get("MTB_ROOT") or globals().get("PROJECT_FOLDER") or ".").expanduser()
if not PROJECT_ROOT.exists():
    print(f"Project folder '{PROJECT_ROOT}' does not exist on this computer -> using the notebook's own folder instead")
    PROJECT_ROOT = Path(".")
PROJECT_ROOT = PROJECT_ROOT.resolve()
# Colab + Google Drive: from google.colab import drive; drive.mount('/content/drive'),
#                       then set PROJECT_FOLDER = "/content/drive/MyDrive/motion_project" in the settings cell.
DIRS = {k: PROJECT_ROOT / v for k, v in {
    "datasets": "datasets", "pretrained_weights": "pretrained_weights", "trained_models": "trained_models",
    "configurations": "configurations", "training_logs": "training_logs", "benchmark_results": "benchmark_results",
    "processed_videos": "processed_videos", "reports": "reports"}.items()}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)
# torchvision weights (Faster R-CNN, RAFT) are cached inside pretrained_weights/ as well
os.environ["TORCH_HOME"] = str(DIRS["pretrained_weights"] / "torch")
torch.hub.set_dir(str(DIRS["pretrained_weights"] / "torch" / "hub"))
QUICK = os.environ.get("MTB_QUICK", "0") == "1"     # smoke-test mode: tiny settings, only checks that cells run
print("Project root:", PROJECT_ROOT)

# ---------------- progress bars and time estimates ----------------
# Every long loop shows a bar like:  Detecting [YOLOv8]  45%|#####     | 812/1800 [00:40<00:49, 20.1 frame/s]
#                                    (done/total, [time spent < time left], speed)
# Long stages also print "about X left, finishes around HH:MM". Estimates come from the speed measured so far,
# so the first one appears after the first step (first epoch, first model) and improves as the run goes on.
from tqdm import tqdm as _tqdm

def progress(iterable=None, total=None, desc="", unit="frame", leave=False):
    if total is None and iterable is not None and hasattr(iterable, "__len__"):
        total = len(iterable)
    return _tqdm(iterable, total=total, desc=desc, unit=unit, leave=leave, dynamic_ncols=True, mininterval=0.5, file=sys.stdout)

def fmt_time(seconds) -> str:
    s = int(round(max(float(seconds), 0)))
    h, rem = divmod(s, 3600); m, s = divmod(rem, 60)
    return f"{h} h {m:02d} min" if h else (f"{m} min {s:02d} s" if m else f"{s} s")

class StageClock:
    # Overall progress of a multi-step stage (epochs, models): prints done/total, time spent, time left, finish time.
    # start = steps already done before this session (e.g. resumed training); the speed uses this session only.
    def __init__(self, total: int, name: str, unit: str = "step", start: int = 0):
        self.total, self.name, self.unit, self.done, self.start, self.t0 = max(int(total), 1), name, unit, int(start), int(start), time.time()
    def step(self, label: str = "", n: int = 1, done: Optional[int] = None):
        self.done = min(int(done) if done is not None else self.done + n, self.total); spent = time.time() - self.t0
        left = spent / max(self.done - self.start, 1) * max(self.total - self.done, 0)
        msg = f"[{self.name}] {self.done}/{self.total} {self.unit}s done ({100 * self.done / self.total:.0f}%) | spent {fmt_time(spent)}"
        msg += (f" | about {fmt_time(left)} left, finishes around {time.strftime('%H:%M', time.localtime(time.time() + left))}"
                if self.done < self.total else " | finished")
        print(msg + (f" | {label}" if label else ""), flush=True)
        return left

NOTEBOOK_T0 = time.time()     # the last cell prints the total run time

# ---- notebook cell 6
DEFAULT_CONFIG_YAML = r"""# Shared configuration for 01_Model_Training.ipynb and 02_Model_Benchmarking.ipynb.
# Paths are relative to the project root unless absolute.
seed: 42

dataset:
  name: DEMO                 # DEMO | MOT17 | MOT20 | DANCETRACK | KITTI | CUSTOM
  raw_dirs:
    MOT17: datasets/raw/MOT17               # contains train/ (and test/)
    MOT20: datasets/raw/MOT20
    DANCETRACK: datasets/raw/DanceTrack     # contains train/ val/
    KITTI: datasets/raw/KITTI_tracking      # contains training/image_02, training/label_02
    CUSTOM_VIDEOS: datasets/raw/custom_videos
    CUSTOM_ANNOTATIONS: datasets/raw/custom_annotations   # <video>.txt or <video>/gt/gt.txt (MOT / CVAT "MOT 1.1")
  mot17_detector_suffix: FRCNN   # MOT17 ships each sequence 3x with identical images; use one copy
  kitti_class: Pedestrian        # Pedestrian | Car
  custom_frame_stride: 1
  demo: {frames: 150, width: 640, height: 360, pixels_per_meter: 40.0}

splits:
  mode: auto                 # auto | half | sequence
  train: null                # explicit sequence lists (sequence mode), e.g. [MOT17-02-FRCNN, ...]
  validation: null
  test: null
  val_fraction_of_train: 0.15   # half mode: last 15% of the first half -> validation
  train_frame_stride: 3         # subsample near-duplicate frames for detector training
  max_test_frames_per_seq: null

classes:
  name: object                  # fine-tuned detectors are single-class ("the thing we track")
  pretrained_coco_classes: auto # auto -> [person] for pedestrian data, [car] for KITTI Car, null (all classes) for DEMO/CUSTOM

models:
  YOLOv8:     {family: ultralytics, weights: yolov8s.pt,  folder: yolov8,      lighter_alternative: yolov8n.pt}
  YOLO11:     {family: ultralytics, weights: yolo11s.pt,  folder: yolov11,     lighter_alternative: yolo11n.pt}
  RT-DETR:    {family: ultralytics, weights: rtdetr-l.pt, folder: rtdetr,      lighter_alternative: "train at imgsz 512 with batch 2"}
  FasterRCNN: {family: torchvision, arch: fasterrcnn_resnet50_fpn_v2, folder: faster_rcnn, lighter_alternative: fasterrcnn_mobilenet_v3_large_fpn}

training:                       # tuned for an RTX 4060 (8 GB)
  defaults:
    epochs: 50
    imgsz: 640
    batch: 16                   # "auto" = Ultralytics AutoBatch (CUDA only)
    lr0: 0.01
    optimizer: auto             # auto | SGD | Adam | AdamW
    patience: 15
    amp: true
    workers: auto
    cache: false
    augment: {hsv_h: 0.015, hsv_s: 0.7, hsv_v: 0.4, degrees: 0.0, translate: 0.1, scale: 0.5,
              fliplr: 0.5, mosaic: 1.0, mixup: 0.0, close_mosaic: 5}
  per_model:
    # RT-DETR (a transformer) needs gentler settings than YOLO:
    #   warmup_bias_lr 0.0 : biases warm up from 0 like the other weights (the YOLO default of 0.1 is 1000x lr0 for AdamW
    #                        and scrambles the pretrained transformer in the first epochs)
    #   nbs 16             : optimizer step every 4 batches of 4 (instead of every 16) -> 4x more updates per epoch
    #   epochs 100, patience 30 : transformers converge more slowly; stop only after 30 epochs without improvement
    RT-DETR:    {batch: 4, nbs: 16, lr0: 0.0001, optimizer: AdamW, warmup_bias_lr: 0.0, epochs: 100, patience: 30}
    FasterRCNN: {epochs: 12, batch: 2, lr0: 0.01, optimizer: SGD, min_size: 640, max_size: 1088,
                 momentum: 0.9, weight_decay: 0.0001, warmup_iters: 200, hflip_p: 0.5, color_jitter: 0.3}

hardware:
  device: auto                  # auto | cpu | cuda:0
  half_inference: true          # FP16 inference on CUDA
  oom_retry: true               # on CUDA out-of-memory: halve the batch and retry

tracking:
  trackers: [ByteTrack, BoT-SORT, OC-SORT, DeepSORT]
  input_min_score: {ByteTrack: 0.1, BoT-SORT: 0.1, OC-SORT: 0.1, DeepSORT: 0.3}
  max_dets_per_frame: 200       # top-K boxes by score fed to every tracker (protects DeepSORT's ReID cost from noisy detectors)
  overrides:
    ByteTrack: {track_buffer: 30}
    BoT-SORT:  {track_buffer: 30, gmc_method: sparseOptFlow, with_reid: false}
    OC-SORT:   {track_buffer: 30}
    DeepSORT:  {max_age: 30, n_init: 3, max_iou_distance: 0.7, embedder: mobilenet}

benchmark:
  pretrained_imgsz: match_training   # same input size as the fine-tuned model (fair before/after); or a number, e.g. 640
  det_min_score: 0.001          # low threshold: needed for mAP and ByteTrack's second association
  conf_thresh: 0.25             # operating point for precision / recall / F1
  iou_match: 0.5
  det_eval_min_vis: 0.1         # detection metrics ignore GT boxes < 10% visible (tracking keeps all)
  mog2: {history: 300, var_threshold: 24, min_area: 150}
  flow_methods: [Lucas-Kanade, Farneback, RAFT]
  raft_variant: raft_small      # raft_small | raft_large
  flow_max_side: 960
  flow_pairs_per_seq: 40
  flow_gt_dir: null             # optional folder with <name>_img1.png, <name>_img2.png, <name>.flo
  reuse_cached_detections: true
  recommendation_weights: {HOTA: 0.30, IDF1: 0.15, MOTA: 0.10, movement: 0.20, IDSW: 0.05, FPS: 0.20}

movement:
  reference_point: center       # center | bottom_center (bottom_center is used automatically with a ground homography)
  camera_motion_compensation: true
  pixels_per_meter: null        # e.g. 85.0 if a 1 m reference spans 85 px
  ground_homography: null       # {image_points: [[x,y] x4], world_points_m: [[X,Y] x4]}
  smoothing_window: 5
  min_track_length: 5
  trail_length: 40
"""
CONFIG_PATH = DIRS["configurations"] / "project_config.yaml"

def deep_update(base: dict, upd: dict) -> dict:
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base

def load_project_config(overrides: Optional[dict] = None) -> dict:
    # defaults <- configurations/project_config.yaml <- overrides of this notebook
    cfg = yaml.safe_load(DEFAULT_CONFIG_YAML)
    if CONFIG_PATH.exists():
        deep_update(cfg, yaml.safe_load(CONFIG_PATH.read_text()) or {})
    else:
        CONFIG_PATH.write_text(DEFAULT_CONFIG_YAML)
        print("Created", CONFIG_PATH, "(edit it to change settings for both notebooks)")
    deep_update(cfg, overrides or {})
    return cfg

def resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p

def training_params(cfg: dict, model_name: str) -> dict:
    p = copy.deepcopy(cfg["training"]["defaults"])
    deep_update(p, cfg["training"]["per_model"].get(model_name, {}))
    if cfg["dataset"]["name"] == "DEMO":     # small synthetic set: shorter schedule, smaller images
        p.update(epochs=min(p["epochs"], 30), imgsz=416)
        if model_name == "FasterRCNN":
            p.update(epochs=8, min_size=416, max_size=736)
    if QUICK:
        p.update(epochs=1, imgsz=320, patience=1)
        p["batch"] = 2 if model_name == "FasterRCNN" else (2 if model_name == "RT-DETR" else 8)
        if model_name == "FasterRCNN":
            p.update(min_size=320, max_size=576)
    if p.get("workers") == "auto":
        p["workers"] = 0 if os.name == "nt" else min(4, max(1, (os.cpu_count() or 2) // 2))
    return p

# ---- notebook cell 7
CONFIG = load_project_config()            # the settings file written by Notebook 1 (created with defaults if missing)
print("Trained object name in Notebook 1:", CONFIG["classes"]["name"])

# ---- notebook cell 8
def pick_device(pref: str = "auto"):
    if pref == "cpu" or not torch.cuda.is_available():
        if pref.startswith("cuda"):
            print("CUDA requested but not available -> CPU fallback")
        return torch.device("cpu")
    return torch.device(pref if pref.startswith("cuda") else "cuda:0")

DEVICE = pick_device(CONFIG["hardware"]["device"])
CUDA = DEVICE.type == "cuda"
ULTRA_DEVICE = DEVICE.index if CUDA else "cpu"
IN_COLAB = "google.colab" in sys.modules
if CUDA:
    torch.backends.cuda.matmul.allow_tf32 = True    # Ampere/Ada (RTX 30xx/40xx): faster matmuls, negligible accuracy cost
    torch.backends.cudnn.allow_tf32 = True

def hardware_info() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "cuda": CUDA,
            "torch": torch.__version__, "torchvision": torchvision.__version__, "ultralytics": ultralytics.__version__,
            "opencv": cv2.__version__, "colab": IN_COLAB}
    if CUDA:
        p = torch.cuda.get_device_properties(DEVICE)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 2), compute_capability=f"{p.major}.{p.minor}",
                    cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(), bf16=torch.cuda.is_bf16_supported())
    else:
        info.update(gpu=None, gpu_mem_gb=None)
    return info

def gpu_memory(tag: str = "") -> dict:
    # Current / peak memory of this process on the GPU (torch allocator) plus device-wide usage.
    if not CUDA:
        return {}
    free, total = torch.cuda.mem_get_info(DEVICE)
    m = {"allocated_mb": torch.cuda.memory_allocated(DEVICE) / 2**20, "reserved_mb": torch.cuda.memory_reserved(DEVICE) / 2**20,
         "peak_allocated_mb": torch.cuda.max_memory_allocated(DEVICE) / 2**20, "device_used_mb": (total - free) / 2**20,
         "device_total_mb": total / 2**20}
    if tag:
        print(f"[GPU {tag}] " + ", ".join(f"{k}={v:.0f}" for k, v in m.items()))
    return m

def free_memory():
    # Automatic cleanup between heavy stages: Python objects, CUDA cache, glibc heap (Linux).
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if sys.platform.startswith("linux"):
        try:
            import ctypes; ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

SEED = CONFIG["seed"]
set_seed(SEED)
HW = hardware_info()
for k, v in HW.items():
    print(f"{k:18s}: {v}")
if CUDA:
    gpu_memory("now")
    if HW["gpu_mem_gb"] < 7.5:
        print("Note: less than 8 GB VRAM: lower batch sizes / imgsz in project_config.yaml if you hit out-of-memory.")
else:
    print("\nNo CUDA GPU: running on CPU. Training will be slow; benchmarking works but FPS reflects CPU speed.")

# ## 2. Connect to the phone camera
# The camera is read in the background and the notebook always takes the **newest** picture: if the models are slower than the camera, old pictures are skipped, so the live view never falls behind.
# 
# This cell connects to `CAMERA_SOURCE`, measures how many pictures per second the camera sends and shows one picture. For a webcam number it first shows every webcam it finds. If it fails, it prints what to check.

# ---- notebook cell 10
import re, threading
from urllib.parse import urlsplit

def parse_source(src):
    # -> ("webcam", number) | ("file", path) | ("url", address). "192.168.0.101:8080" -> "http://192.168.0.101:8080/video"
    if isinstance(src, int) or (isinstance(src, str) and src.strip().isdigit()):
        return "webcam", int(src)
    s = str(src).strip().strip('"').strip("'")
    if "://" not in s:
        try:
            p = Path(s).expanduser()
            if p.is_file():
                return "file", p
        except (OSError, ValueError):
            pass
        if re.match(r"^[A-Za-z]:[\\/]", s) or s.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv", ".mpg", ".mpeg")):
            raise FileNotFoundError(f"CAMERA_SOURCE looks like a video file, but it was not found: {s}")
        s = "http://" + s
    parts = urlsplit(s)
    if parts.scheme in ("http", "https") and parts.path in ("", "/") and not parts.query:
        s = s.rstrip("/") + "/video"                     # the video address of the IP Webcam app
    return "url", s


def open_capture(kind, src, scan=False):
    if kind == "webcam":
        if os.name == "nt":      # Windows: DirectShow finds DroidCam / Iriun fastest
            backends = [cv2.CAP_DSHOW] if scan else [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]
        for be in backends:
            cap = cv2.VideoCapture(src, be)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720); cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            cap.release()
        return cv2.VideoCapture()                        # not opened
    if kind == "url":
        try:     # give up after 6 s without a picture instead of waiting 30 s
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 6000])
        except (cv2.error, AttributeError, TypeError):
            cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    return cv2.VideoCapture(str(src))


class LatestFrame:
    # Reads the camera in a background thread and always hands out the newest picture (older ones are dropped).
    # A dropped Wi-Fi stream is reconnected by itself. A video file is played at its normal speed, like a camera.
    # start_recording(): from then on every picture is also saved, unchanged, in a video that plays at real speed;
    # pause_recording() / resume_recording() leave the paused time out; stop_recording() closes the file.
    def __init__(self, src):
        self.kind, self.src = parse_source(src); self.cap = open_capture(self.kind, self.src)
        self.frame, self.t, self.n, self.ok, self.stopped, self.reconnects = None, 0.0, 0, self.cap.isOpened(), False, 0
        self.file_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0) if self.kind == "file" else None
        if self.file_fps is not None and not (1 <= self.file_fps <= 240):
            self.file_fps = 30.0
        self.rec_lock, self.recording, self.record_to, self.recorder = threading.Lock(), False, None, None
        self.record_file, self.recorded, self.record_fps, self.record_error, self.paused_at = None, 0, 30.0, None, 0.0
        self.lock = threading.Lock(); self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start()

    def start_recording(self, path, fps=None):
        with self.rec_lock:
            self.record_to, self.record_fps = path, float(fps or self.file_fps or 30.0)
            self.recorder, self.record_file, self.recorded, self.record_error = None, None, 0, None
            self.recording = path is not None

    def pause_recording(self):
        with self.rec_lock:
            if self.recording:
                self.recording, self.paused_at = False, time.time()

    def resume_recording(self):
        with self.rec_lock:
            if self.record_to is not None and not self.recording:
                if self.recorder is not None:
                    self.record_t0 += time.time() - self.paused_at       # the paused time is left out
                self.recording = True

    def stop_recording(self):
        # -> (video file or None, seconds recorded)
        with self.rec_lock:
            self.recording, self.record_to = False, None
            if self.recorder is not None:
                self.recorder.release(); self.recorder = None
            return self.record_file, self.recorded / self.record_fps

    def _record(self, img, t):
        if self.recorder is None:
            self.record_size, self.record_t0 = (img.shape[1], img.shape[0]), t
            self.recorder, self.record_file = open_writer(self.record_to, self.record_fps, self.record_size)
        if (img.shape[1], img.shape[0]) != self.record_size:
            img = cv2.resize(img, self.record_size)
        while self.recorded < int((t - self.record_t0) * self.record_fps) + 1:      # repeat or skip pictures: real-time playback
            self.recorder.write(img); self.recorded += 1

    def _run(self):
        fails, t_next, t_fail = 0, time.time(), None
        try:
            while not self.stopped and self.ok:
                ok, img = self.cap.read()
                if not ok or img is None:
                    if self.kind == "file":
                        break                                   # end of the test video
                    fails += 1; t_fail = t_fail or time.time()
                    if time.time() - t_fail > 30:
                        break                                   # no picture for 30 s: give up
                    if fails % 20 == 0:                         # stream dropped: reconnect
                        self.cap.release(); time.sleep(1.0); self.cap = open_capture(self.kind, self.src); self.reconnects += 1
                    time.sleep(0.05); continue
                fails, t_fail = 0, None
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                elif img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                now = time.time()
                with self.lock:
                    self.frame, self.t, self.n = img, now, self.n + 1
                if self.recording:
                    with self.rec_lock:
                        if self.recording:
                            try:
                                self._record(img, now)
                            except Exception as e:              # e.g. the disk is full: the live window goes on
                                self.record_error, self.recording = e, False
                if self.file_fps:                               # play a file at its real speed
                    t_next += 1.0 / self.file_fps; time.sleep(max(0.0, t_next - time.time()))
        finally:
            self.ok = False; self.cap.release()
            with self.rec_lock:
                if self.recorder is not None:
                    self.recorder.release(); self.recorder = None

    def read(self, last_n=-1, timeout=10.0):
        # newest picture newer than last_n -> (n, time, image); None if the camera stopped or sent nothing for `timeout` s
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                if self.frame is not None and self.n != last_n:
                    return self.n, self.t, self.frame
            if not self.ok:
                return None
            time.sleep(0.002)
        return None

    def release(self):
        self.stopped = True; self.thread.join(timeout=8.0)


def find_webcams(max_index=5):
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)     # no warnings for numbers that do not exist
    except Exception:
        pass
    found = []
    for i in range(max_index + 1):
        cap = open_capture("webcam", i, scan=True)
        if cap.isOpened():
            ok, img = cap.read()
            if ok and img is not None:
                found.append((i, img))
        cap.release()
    return found


def camera_help(kind):
    tips = {"url": ["the camera app (Camera Detector or IP Webcam) is open on the phone and shows the camera",
                    "USB cable: you ran  adb forward tcp:8080 tcp:8080  after plugging in, and use http://127.0.0.1:8080/video",
                    "Wi-Fi: phone and PC are on the same Wi-Fi (not a guest network), and the address is exactly what the app shows",
                    "the address without /video opens in a web browser on the PC: you should see the camera there",
                    "a VPN or firewall on the PC is not blocking local addresses"],
            "webcam": ["the phone app AND its Windows program (DroidCam / Iriun) are both running and connected",
                       "you use one of the webcam numbers listed above (0 is usually the PC's own camera)",
                       "no other program (Zoom, Teams, the Camera app, OBS) is using that webcam"],
            "file": ["the video file opens (try it in Notebook 3)"]}
    print("No picture from the camera. Check that:")
    for t in tips[kind]:
        print("  -", t)


CAM_KIND, CAM_SRC = parse_source(CAMERA_SOURCE)
if CAM_KIND == "webcam":
    cams = find_webcams()
    print("Webcams found:", ", ".join(f"{i} ({im.shape[1]}x{im.shape[0]})" for i, im in cams) or "none")
    if cams:
        fig, axes = plt.subplots(1, len(cams), figsize=(4 * len(cams), 2.6)); axes = np.atleast_1d(axes)
        for ax, (i, im) in zip(axes, cams):
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(f"CAMERA_SOURCE = {i}", fontsize=10); ax.axis("off")
        plt.tight_layout(); plt.show()
print(f"Connecting to {CAM_SRC} ...")
_cam = LatestFrame(CAMERA_SOURCE); _got = _cam.read(timeout=12)
if _got is None:
    _cam.release(); camera_help(CAM_KIND)
    raise IOError(f"no picture from {CAM_SRC}")
_n0, _, _img = _got; time.sleep(2.0); _n1 = (_cam.read(_n0, timeout=3) or (_n0,))[0]; _cam.release()
CAM_FPS = (_n1 - _n0) / 2.0
print(f"Connected: {_img.shape[1]} x {_img.shape[0]} pixels, about {CAM_FPS:.0f} pictures per second from the camera")
if CAM_FPS < 5:
    print("NOTE: the camera sends few pictures per second. Use 720p (or lower) in the phone app, move closer to the Wi-Fi router, or use USB.")
plt.figure(figsize=(7, 4)); plt.imshow(cv2.cvtColor(_img, cv2.COLOR_BGR2RGB)); plt.title("Picture from the camera"); plt.axis("off"); plt.show()

# ---- the Start / Pause / Cut buttons of the Camera Detector app (it answers at /status)
import urllib.request, urllib.parse
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # the phone is on the local network: no proxy

def phone_base(source):
    kind, src = parse_source(source)
    if kind != "url":
        return None
    parts = urlsplit(src)
    return f"{parts.scheme}://{parts.netloc}"

def phone_get(base, path, timeout=1.5):
    # the app's JSON answer, or None
    try:
        with _LOCAL.open(base + path, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None

PHONE_BASE = phone_base(CAMERA_SOURCE)
_status = phone_get(PHONE_BASE, "/status") if (PHONE_BASE and USE_PHONE_BUTTONS) else None
PHONE_BUTTONS = isinstance(_status, dict) and "state" in _status and "session" in _status
if PHONE_BUTTONS:
    print("Phone buttons: on. Start, Pause and Cut on the phone control each session; Q in the live window quits.")
elif USE_PHONE_BUTTONS:
    print("Phone buttons: not available with this camera app. A session starts at once; press Q in the live window to stop it.")

# ## 3. Load the models
# The same models and rules as Notebook 3. Two settings choose which of your trained models are used.
# 
# `TRAINED_MODELS` is for the **live window**, where speed matters. Speeds are estimates for an RTX 4060; the window shows the real speed, and it can never be faster than the camera (usually 25-30 pictures/s).
# 
# | `TRAINED_MODELS` | Live speed (estimate) | Notes |
# |---|---|---|
# | `"RT-DETR"` (recommended) | about 15-25 pictures/s | your most accurate single model (HOTA 0.829 in Notebook 2) |
# | `"RT-DETR+FasterRCNN"` | about 8-10 pictures/s | merged: fewest false boxes, but choppy |
# | `"YOLOv8"` | as fast as the camera | HOTA 0.809; weaker on unusual views (standing bolts) |
# | `"none"` | as fast as the camera | general model (+ motion catcher) only |
# 
# `RESULT_MODELS` is for the **result** made after you stop, where only accuracy matters. The default `"RT-DETR+FasterRCNN"` is Notebook 3's merged model (HOTA 0.831, 96% of boxes correct). It takes about 3 minutes per minute of recording; `"RT-DETR"` takes about half as long.

# ---- notebook cell 12
def load_ultralytics(weights, rtdetr: bool):
    from ultralytics import YOLO, RTDETR
    path = Path(weights)
    if not path.is_absolute():
        path = DIRS["pretrained_weights"] / path      # Ultralytics downloads known assets to this exact path (once)
    return (RTDETR if rtdetr else YOLO)(str(path))

def build_frcnn(arch: str, num_classes: Optional[int] = None, pretrained: bool = True, det_min_score: float = 0.001):
    import torchvision.models.detection as tvd
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    ctor = getattr(tvd, arch); model, status = None, "random init"
    if pretrained:
        try:
            model = ctor(weights="DEFAULT"); status = "COCO"
        except Exception as e:
            print(f"  [{arch}] COCO weights unavailable ({type(e).__name__}); trying ImageNet backbone")
            try:
                model = ctor(weights=None, weights_backbone="DEFAULT"); status = "ImageNet backbone"
            except Exception as e2:
                print(f"  [{arch}] backbone weights unavailable ({type(e2).__name__}); random init")
    if model is None:
        model = ctor(weights=None, weights_backbone=None)
    if num_classes is not None:
        model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, num_classes)
    model.roi_heads.score_thresh = det_min_score
    model.roi_heads.detections_per_img = 300
    return model, status

def frcnn_predict(model, img_bgr, keep_labels=(1,), device=None, half=False):
    device = device or next(model.parameters()).device
    t = torch.from_numpy(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).to(device)
    with torch.autocast(device_type="cuda", enabled=half and device.type == "cuda"):
        o = model([t])[0]
    k = torch.ones_like(o["labels"], dtype=torch.bool) if keep_labels is None else torch.isin(o["labels"], torch.tensor(list(keep_labels), device=o["labels"].device))
    return np.concatenate([o["boxes"][k].float().cpu().numpy(), o["scores"][k].float().cpu().numpy()[:, None]], 1)

def iou_matrix(a, b):
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    ab = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


HALF = CUDA and CONFIG["hardware"]["half_inference"]
try:      # newer Ultralytics renamed half=True to quantize=16 (the old name still works, but prints a warning for every picture)
    from ultralytics.cfg import DEFAULT_CFG_DICT
    ULTRA_PRECISION = {"quantize": 16 if HALF else None} if "quantize" in DEFAULT_CFG_DICT else {"half": HALF}
except Exception:
    ULTRA_PRECISION = {"half": HALF}
ADV = dict(                   # advanced settings (the defaults were tested on your test videos; change only if needed)
    min_score=0.02,           # boxes below this score are ignored by the trained models
    min_val_map50=0.5,        # trained runs that scored below this in Notebook 1's validation are not used (failed training)
    merge_iou=0.55,           # boxes of RT-DETR and Faster R-CNN overlapping more than this are the same object
    general_model="yolo11s.pt", general_min_score=0.35,
    mine_sure=0.25,           # your trained models need at least this score to claim a box ...
    general_sure=0.5,         # ... unless the general model is this sure it is something your objects never look like (e.g. a person)
    name_min_share=0.10,      # SHOW_REAL_NAMES: a name (or your models' part in an object) must cover >= 10% of its track (by score) to count
    lookalike_frames=80,      # training pictures per video used to learn which everyday names your objects get
    lookalike_share=0.10,     # a name is a look-alike when the general model gave it to >= 10% (and >= 3) of your objects in one video
                              # (5% let "person" in: 3 of 56 cars got that name in your car video)
    tracker_input_min=0.1,    # boxes below this score are not given to the tracker (same as Notebook 2)
    motion_score=0.3, motion_warmup_s=1.0, motion_min_area=0.0005, motion_max_area=0.25, motion_min_fill=0.3,
    min_track_s=0.3, min_track_frames=5,               # shorter tracks are flicker and are dropped
    min_peak_score=0.5,       # a track must be seen with at least this score once (on your test videos: real objects >= 0.97, junk 0.34)
    my_min_median=MY_OBJECT_STRICTNESS,   # "your object" tracks: median score over the track must reach this (settings cell)
    motion_min_track_s=1.0, motion_min_move=0.03,      # "moving object" tracks must last 1 s and move 3% of the picture diagonal
    min_move_px=3.0,          # wobble filter: movement counts only once the object is 3 px away from where it last stood
    work_side=960,            # motion catcher and camera-motion estimate run on a copy at most this wide/high (speed)
    trail=40, panel_rows=8,
)


def find_trained(model_name):
    # Newest completed run of a model, as in Notebook 2 ("latest"), but runs whose training clearly failed are skipped:
    # Notebook 1's final validation (val_results.json) must reach mAP50 >= min_val_map50. The checkpoint is looked up
    # next to train_info.json, so this works even if the project folder was moved.
    found, failed = [], []
    for ip in DIRS["trained_models"].glob("*/*/train_info.json"):
        try:
            i = json.loads(ip.read_text())
        except Exception:
            continue
        w = ip.parent / "weights" / "best.pt"
        if not (i.get("model") == model_name and i.get("status") == "complete" and bool(i.get("quick", False)) == QUICK and w.exists()):
            continue
        vp = ip.parent / "val_results.json"; score = None
        if vp.exists():
            try:
                score = float(json.loads(vp.read_text()).get("mAP50"))
            except Exception:
                score = None
        if score is not None and score < ADV["min_val_map50"]:
            failed.append(f"{i.get('run_name')} (validation mAP50 {score:.3f})"); continue
        found.append((i.get("dataset") == CONFIG["dataset"]["name"], str(i.get("finished", "")), i, w))
    for f_ in failed:
        print(f"{model_name}: skipping run {f_}: its training failed (see Notebook 1)")
    if not found:
        return None
    _, _, info, weights = sorted(found, key=lambda t: (t[0], t[1]))[-1]
    return info, weights


class RTDETRDetector:
    def __init__(self, info, weights):
        self.model = load_ultralytics(str(weights), rtdetr=True); self.imgsz = int(info.get("imgsz", 640))
    def __call__(self, img):
        b = self.model.predict(img, imgsz=self.imgsz, conf=ADV["min_score"], iou=0.7, device=ULTRA_DEVICE, **ULTRA_PRECISION,
                               agnostic_nms=True, max_det=300, verbose=False)[0].boxes
        return np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy()] if len(b) else np.zeros((0, 5))


class FRCNNDetector:
    def __init__(self, info, weights):
        tp = info.get("train_params") or training_params(CONFIG, "FasterRCNN")
        arch = info.get("pretrained_from") or CONFIG["models"]["FasterRCNN"]["arch"]
        self.model, _ = build_frcnn(arch, num_classes=2, pretrained=False, det_min_score=ADV["min_score"])
        state = torch.load(str(weights), map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)
        if tp.get("min_size"):
            self.model.transform.min_size = (int(tp["min_size"]),); self.model.transform.max_size = int(tp["max_size"])
        self.model.to(DEVICE).eval()
    @torch.no_grad()
    def __call__(self, img):
        return frcnn_predict(self.model, img, (1,), DEVICE, half=HALF)


class GeneralDetector:            # YOLO11 trained on the 80 COCO object types
    def __init__(self, weights):
        self.model = load_ultralytics(weights, rtdetr=False); self.names = dict(self.model.names)
    def __call__(self, img):
        b = self.model.predict(img, conf=ADV["general_min_score"], iou=0.5, device=ULTRA_DEVICE, **ULTRA_PRECISION,
                               agnostic_nms=True, max_det=100, verbose=False)[0].boxes
        return np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()] if len(b) else np.zeros((0, 6))


class YOLOTrainedDetector(RTDETRDetector):      # your trained YOLOv8 (same interface as RT-DETR)
    def __init__(self, info, weights):
        self.model = load_ultralytics(str(weights), rtdetr=False); self.imgsz = int(info.get("imgsz", 640))


CHOICES = {"RT-DETR": ["RT-DETR"], "RT-DETR+FasterRCNN": ["RT-DETR", "FasterRCNN"], "YOLOv8": ["YOLOv8"], "none": []}
for _setting, _value in (("TRAINED_MODELS", TRAINED_MODELS), ("RESULT_MODELS", RESULT_MODELS)):
    if _value not in CHOICES:
        raise ValueError(f"{_setting} must be one of {list(CHOICES)}")
DETECTOR_OF = {"RT-DETR": RTDETRDetector, "FasterRCNN": FRCNNDetector, "YOLOv8": YOLOTrainedDetector}
LOADED = {}
for name in dict.fromkeys(CHOICES[TRAINED_MODELS] + (CHOICES[RESULT_MODELS] if SAVE_RESULT else [])):
    run = find_trained(name)
    if run is None:
        print(f"{name}: no finished training run found in {DIRS['trained_models']} -> not used (train it in Notebook 1)"); continue
    try:
        LOADED[name] = DETECTOR_OF[name](*run); print(f"{name}: loaded your trained model, run {run[0].get('run_name')}")
    except Exception as e:
        print(f"{name}: could not be loaded ({type(e).__name__}: {e}) -> not used")
LIVE_MODELS = {k: LOADED[k] for k in CHOICES[TRAINED_MODELS] if k in LOADED}      # used by the live window
RESULT_SET = {k: LOADED[k] for k in CHOICES[RESULT_MODELS] if k in LOADED}        # used for the result after you stop
MODELS = dict(LOADED)        # all loaded models (for the look-alike list); the live window and the result switch to their own set
GENERAL = None
if FIND_ANY_OBJECT:
    try:
        GENERAL = GeneralDetector(ADV["general_model"]); print(f"General model: {ADV['general_model']} ({len(GENERAL.names)} object types)")
    except Exception as e:
        print(f"General model could not be loaded ({type(e).__name__}: {e}); it needs internet the first time -> not used")
MY_NAME = MY_OBJECT_NAME or CONFIG["classes"]["name"]
SHOW_REAL_NAMES = bool(globals().get("SHOW_REAL_NAMES", True))
RENAME = {str(k): str(v) for k, v in (globals().get("RENAME") or {}).items()}
USE_MOTION = MOTION_FALLBACK and CAMERA_IS_FIXED
if MOTION_FALLBACK and not CAMERA_IS_FIXED:
    print("Motion catcher: off, because it needs a fixed camera (CAMERA_IS_FIXED = False)")
if not MODELS and GENERAL is None and not USE_MOTION:
    raise RuntimeError("Nothing to detect with: no trained model, no general model and no motion catcher. "
                       "Train a model in Notebook 1, or allow the general model to download (internet), or set MOTION_FALLBACK = True.")
def _model_names(d):
    return (" + ".join(d) + (" (merged)" if len(d) == 2 else "")) if d else "no trained model"
_naming = (f"Names: your objects are named after your training videos (see below), everything else by the general model"
           if SHOW_REAL_NAMES and FIND_ANY_OBJECT else f"Your objects will be called '{MY_NAME}'")
print(f"\n{_naming}. Live window: {_model_names(LIVE_MODELS)}"
      + (f" | result after you stop: {_model_names(RESULT_SET)}" if SAVE_RESULT else " | no result is saved (SAVE_RESULT = False)")
      + f" | general model: {'on' if GENERAL else 'off'} | motion catcher: {'on' if USE_MOTION else 'off'}")

# ---- notebook cell 13
def learn_lookalikes():
    # Which of the general model's 80 names does it give to YOUR annotated objects? Learned once from Notebook 1's training
    # and validation pictures (datasets/<dataset>/train|validation/<video>/img1 + gt/gt.txt) and saved in configurations/.
    if GENERAL is None or not MODELS:
        return None
    root = DIRS["datasets"] / CONFIG["dataset"]["name"]
    seqs = [p for split in ("train", "validation") if (root / split).exists() for p in sorted((root / split).iterdir()) if (p / "gt" / "gt.txt").exists()]
    if not seqs:
        print(f"Look-alike list: no training pictures found in {root} -> when your models are sure, their name always wins")
        return None
    key = {"dataset": CONFIG["dataset"]["name"], "general": ADV["general_model"], "frames": ADV["lookalike_frames"], "share": ADV["lookalike_share"], "rule": "per-video",
           "videos": {str(p.relative_to(root)): (p / "gt" / "gt.txt").stat().st_size for p in seqs}}
    cache = DIRS["configurations"] / "general_lookalikes.json"
    if cache.exists():
        try:
            c = json.loads(cache.read_text())
            if c.get("key") == key:
                return set(c["lookalikes"])
        except Exception:
            pass
    counts, checked, look = {}, 0, set()
    per_video = {}                     # every video usually shows one kind of object: count names per video
    for p in seqs:
        g = pd.read_csv(p / "gt" / "gt.txt", header=None).iloc[:, :7]; g.columns = ["frame", "id", "x", "y", "w", "h", "flag"]; g = g[g.flag != 0]
        ini = configparser.ConfigParser(); ini.read(p / "seqinfo.ini"); ext = ini.get("Sequence", "imExt", fallback=".jpg")
        frames = sorted(g.frame.unique()); frames = frames[::max(1, len(frames) // ADV["lookalike_frames"])][:ADV["lookalike_frames"]]
        for f in frames:
            img = cv2.imread(str(p / "img1" / f"{int(f):06d}{ext}"))
            if img is None:
                continue
            gf = g[g.frame == f]; B = np.c_[gf.x, gf.y, gf.x + gf.w, gf.y + gf.h]; D = GENERAL(img); M = iou_matrix(B, D[:, :4]); checked += len(B)
            pv = per_video.setdefault(p.name, {"boxes": 0, "names": {}}); pv["boxes"] += len(B)
            for i in range(len(B)):
                j = int(M[i].argmax()) if M.size else -1
                if j >= 0 and M[i, j] >= 0.5:
                    n = GENERAL.names[int(D[j, 5])]; counts[n] = counts.get(n, 0) + 1; pv["names"][n] = pv["names"].get(n, 0) + 1
    for pv in per_video.values():
        look |= {n for n, c in pv["names"].items() if c >= max(3, ADV["lookalike_share"] * pv["boxes"])}
    look = sorted(look)
    cache.write_text(json.dumps({"key": key, "lookalikes": look, "counts": counts, "boxes_checked": checked, "per_video": per_video}, indent=2))
    return set(look)

LOOKALIKE = learn_lookalikes()
if LOOKALIKE is not None:
    c = json.loads((DIRS["configurations"] / "general_lookalikes.json").read_text())
    top = ", ".join(f"{n} {v}" for n, v in sorted(c["counts"].items(), key=lambda t: -t[1])[:8])
    print(f"In {c['boxes_checked']} of your annotated boxes the general model said: {top}")
    _keep = "your models keep these boxes" + ("" if SHOW_REAL_NAMES else f" and call them '{MY_NAME}'")
    print(f"Look-alike list ({_keep}): {', '.join(sorted(LOOKALIKE)) or 'none'}")


def object_kind(video_name):
    # "car-detection" -> "car", "bolt_detection_2" -> "bolt": the kind of object a training video shows, from its name
    import re
    skip = {"detection", "detect", "video", "clip", "tracking", "track", "test", "train", "sample", "footage", "annotated", "cvat", "mp4"}
    words = [w for w in re.split(r"[^a-z]+", str(video_name).lower()) if w and w not in skip]
    return " ".join(words) or MY_NAME


def learn_kinds():
    # Which of your objects each look-alike name stands for: the training video where the general model used that name most.
    # On your data: bottle -> bottle (bottle video), toothbrush -> bolt (bolt video), cell phone / boat / car -> car (car video).
    if not LOOKALIKE:
        return {}
    try:
        per_video = json.loads((DIRS["configurations"] / "general_lookalikes.json").read_text()).get("per_video") or {}
    except Exception:
        return {}
    kinds = {}
    for n in LOOKALIKE:
        video, stats = max(per_video.items(), key=lambda kv: kv[1].get("names", {}).get(n, 0), default=(None, {}))
        if video and stats.get("names", {}).get(n, 0) > 0:
            kinds[n] = object_kind(video)
    return kinds


KIND_OF = learn_kinds()
if SHOW_REAL_NAMES and KIND_OF:
    print("Names of your objects (from your training videos):", ", ".join(f"{n} -> {k}" for n, k in sorted(KIND_OF.items())))

# ## 4. The engine
# Find, follow and measure work exactly as in Notebook 3 (its Sections 3.1 to 3.3), and the result after you stop is made by Notebook 3's own `analyze_video`. The live window adds three things:
# * **Live movement:** distance with the same wobble filter, and speed from the real clock (the live speed varies).
# * **An object is shown only once it is real:** it must be followed for at least 0.3 s and pass Notebook 3's confidence rules, so brief flickers never appear.
# * **Recording:** every picture from the phone is saved unchanged, at the camera's speed. The recording plays back in real time, and Notebook 3's analysis sees every picture, including the ones the live window skipped.
# 
# **Names** (live window, result video and tables): every object is labelled with what it is, by a vote over its whole track (one wrong guess does not rename it).
# * **Your objects** (found by your trained models) get the kind of object from **your training videos**. The general model does not know your objects and gives them look-alike names (top-view cars: *cell phone*, *boat*; bolts: *toothbrush*), so the notebook learns from Notebook 1's training pictures which video each look-alike name came from: *cell phone* / *boat* -> **car**, *toothbrush* -> **bolt**, *bottle* -> **bottle**. With no such guess the object is called `MY_OBJECT_NAME`.
# * **Everything else** gets the general model's name (person, cup, dog ...), as in the auto-annotate notebook, and other moving things are a *moving object*.
# * `RENAME` changes any name; `SHOW_REAL_NAMES = False` brings back the old naming (everything of yours is `MY_OBJECT_NAME`).

# ---- notebook cell 15
LABELS = [MY_NAME] + ([GENERAL.names[k] for k in sorted(GENERAL.names)] if GENERAL else []) + ["moving object"]
MOTION_LABEL = len(LABELS) - 1
SRC_NAMES = {0: "trained model", 1: "general model", 2: "motion"}


def display_name(label, label_scores=None, hint_scores=None, total_score=0.0):
    # The name shown for an object (live window, result video and tables), by a vote over its whole track:
    # * found by your trained models: the kind of object from your training videos that the general model's guess stands
    #   for (KIND_OF: cell phone / boat -> car, toothbrush -> bolt, bottle -> bottle); no guess, or a guess your objects
    #   never got in training: MY_NAME ("object")
    # * found by the general model alone: its own name (person, cup ...), as in the auto-annotate notebook
    # * anything else that moves: "moving object"
    label = int(label); name = LABELS[label]; share = ADV["name_min_share"] * max(float(total_score), 1e-9)
    mine = label == 0 or (label != MOTION_LABEL and (label_scores or {}).get(0, 0.0) >= share)    # your models found it
    if SHOW_REAL_NAMES and mine:
        guess = None
        if hint_scores:
            hint, score = max(hint_scores.items(), key=lambda t: t[1])
            if int(hint) > 0 and score >= share:
                guess = LABELS[int(hint)]
        if KIND_OF:
            name = KIND_OF.get(guess, MY_NAME if label == 0 else name)
        elif label == 0 and guess:            # no training videos to learn from: the general model's name
            name = guess
    return RENAME.get(name, name)


def wbf(lists, iou_thr, skip):
    # Weighted Boxes Fusion (one class, equal model weights). Per cluster each model contributes only its best box:
    # fused box = score-weighted average, fused score = average over the models (a model that saw nothing counts 0).
    allb = [(*b[:5], m) for m, d in enumerate(lists) for b in d[d[:, 4] >= skip]]
    if not allb:
        return np.zeros((0, 5))
    allb = np.array(allb, float); allb = allb[np.argsort(-allb[:, 4])]; n_models = len(lists)
    def fuse(C):
        best = {}
        for b in C:
            if int(b[5]) not in best or b[4] > best[int(b[5])][4]:
                best[int(b[5])] = b
        B = np.array(list(best.values())); w = B[:, 4]
        return [*((B[:, :4] * w[:, None]).sum(0) / max(w.sum(), 1e-9)), float(B[:, 4].sum() / n_models)]
    clusters, fused = [], []
    for b in allb:
        if fused:
            ious = iou_matrix(b[None, :4], np.array(fused)[:, :4])[0]; j = int(ious.argmax())
            if ious[j] > iou_thr:
                clusters[j].append(b); fused[j] = fuse(clusters[j]); continue
        clusters.append([b]); fused.append(fuse([b]))
    return np.array(fused)


class MotionCatcher:
    # Background subtraction on a small copy of the frame -> blobs that are compact enough to be an object.
    def __init__(self, fps, work_scale):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=24, detectShadows=True)
        self.k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)); self.k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.warmup = int(round(ADV["motion_warmup_s"] * fps)); self.n = 0; self.s = work_scale
    def __call__(self, small):
        self.n += 1
        fg = np.where(self.bg.apply(small) == 255, 255, 0).astype(np.uint8)
        if self.n <= self.warmup:                 # the background model needs about a second to learn the scene
            return np.zeros((0, 5))
        fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k3), cv2.MORPH_CLOSE, self.k7, iterations=2)
        _, _, st, _ = cv2.connectedComponentsWithStats(fg, 8); area_img = small.shape[0] * small.shape[1]; out = []
        for x, y, w, h, a in st[1:]:
            if ADV["motion_min_area"] * area_img <= a <= ADV["motion_max_area"] * area_img and a / float(w * h) >= ADV["motion_min_fill"]:
                out.append([x / self.s, y / self.s, (x + w) / self.s, (y + h) / self.s, ADV["motion_score"]])
        return np.array(out, float) if out else np.zeros((0, 5))


def find_objects(frame, small, motion):
    # -> array [x1, y1, x2, y2, score, label, source, hint] for one frame
    #    label indexes LABELS; source 0 trained / 1 general / 2 motion; hint = the general model's guess (label index) or -1
    parts = [m(frame) for m in MODELS.values()]
    mine = wbf(parts, ADV["merge_iou"], ADV["min_score"]) if len(parts) == 2 else (parts[0][parts[0][:, 4] >= ADV["min_score"]] if parts else np.zeros((0, 5)))
    dets = [[*b[:5], 0, 0, -1] for b in mine]
    if GENERAL is not None:
        used = set()
        for g in GENERAL(frame):
            gl = 1 + int(g[5]); j = -1
            if len(mine):
                ious = iou_matrix(g[None, :4], mine[:, :4])[0]; ious[list(used)] = 0; j = int(ious.argmax()) if ious.max() >= 0.5 else -1
            if j < 0:
                dets.append([*g[:5], gl, 1, gl]); continue
            used.add(j); d = dets[j]; gname = GENERAL.names[int(g[5])]
            keep_mine = d[4] >= ADV["mine_sure"] and (LOOKALIKE is None or gname in LOOKALIKE or g[4] < ADV["general_sure"])
            if keep_mine:     # your object: keep your models' box, note the general model's guess
                dets[j] = [*d[:4], max(d[4], g[4]), 0, 0, gl]
            else:         # the general model's object (your models unsure, or it is confidently something else, e.g. a person)
                dets[j] = [*g[:5], gl, 1, gl]
    if motion is not None:
        known = np.array([d[:4] for d in dets]) if dets else np.zeros((0, 4))
        for b in motion(small):
            if len(known):
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                inside = ((known[:, 0] <= cx) & (cx <= known[:, 2]) & (known[:, 1] <= cy) & (cy <= known[:, 3])).any()
                if inside or iou_matrix(b[None, :4], known)[0].max() >= 0.1:
                    continue
            dets.append([*b[:5], MOTION_LABEL, 2, -1])
    return np.array(dets, float) if dets else np.zeros((0, 8))

# ---- notebook cell 16
from ultralytics.trackers.track import TRACKER_MAP

class _Boxes:     # the minimal "Results.boxes" interface Ultralytics trackers read
    def __init__(self, d): self.d = d
    conf = property(lambda s: s.d[:, 4]); cls = property(lambda s: s.d[:, 5]); xyxy = property(lambda s: s.d[:, :4])
    @property
    def xywh(self):
        b = self.d[:, :4]; return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
    def __len__(self): return len(self.d)
    def __getitem__(self, i): return _Boxes(self.d[i])


def make_tracker(fps):
    cfg = yaml.safe_load(open(Path(ultralytics.__file__).parent / "cfg" / "trackers" / "botsort.yaml"))
    cfg.update(CONFIG["tracking"]["overrides"].get("BoT-SORT", {}))
    try:      # the frame rate makes the tracker remember a hidden object for the same time (1 s) in any video
        return TRACKER_MAP["botsort"](args=SimpleNamespace(**cfg), frame_rate=max(int(round(fps)), 1))
    except TypeError:
        return TRACKER_MAP["botsort"](args=SimpleNamespace(**cfg))


def track_frame(tracker, dets, frame):
    # -> list of (track_id, x1, y1, x2, y2, score, label, source, hint)
    d = dets[dets[:, 4] >= ADV["tracker_input_min"]] if len(dets) else dets
    d = d[np.argsort(-d[:, 4])[:200]] if len(d) else np.zeros((0, 8))
    out = tracker.update(_Boxes(d[:, :6].astype(np.float32)), frame)
    rows = []
    for o in (np.asarray(out) if len(out) else []):
        k = int(o[7]) if len(o) > 7 and 0 <= int(o[7]) < len(d) else -1      # which of this frame's boxes the track took
        lab, src, hint = (int(d[k, 5]), int(d[k, 6]), int(d[k, 7])) if k >= 0 else (int(o[6]), 0, -1)
        rows.append((int(o[4]), *map(float, o[:4]), float(o[5]), lab, src, hint))
    return rows


def clean_tracks(tr, fps, w, h):
    # name by score-weighted vote; drop flicker, tracks never seen confidently, "your object" tracks your models were not sure
    # about (MY_OBJECT_STRICTNESS) and motion blobs that do not really move;
    # number IDs 1, 2, 3 ... by first appearance
    if tr.empty:
        return tr
    tr = tr.copy(); diag = float(np.hypot(w, h)); keep, new_id = [], {}
    label_scores = {}                                       # per object: the score each label got (before the vote)
    for (i, lab), s in tr.groupby(["id", "label"]).score.sum().items():
        label_scores.setdefault(int(i), {})[int(lab)] = float(s)
    votes = tr.groupby(["id", "label"]).score.sum().reset_index().sort_values("score").groupby("id").tail(1).set_index("id").label
    tr["label"] = tr.id.map(votes)
    for tid, d in tr.groupby("id"):
        dur = (d.frame.max() - d.frame.min() + 1) / fps
        if len(d) < ADV["min_track_frames"] or dur < ADV["min_track_s"]:
            continue
        if d.label.iloc[0] != MOTION_LABEL and d.score.max() < ADV["min_peak_score"]:
            continue
        if d.label.iloc[0] == 0 and d.score.median() < ADV["my_min_median"]:      # your models were never really sure
            continue
        if d.label.iloc[0] == MOTION_LABEL:
            cx, cy = (d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2
            if dur < ADV["motion_min_track_s"] or np.hypot(cx.iloc[-1] - cx.iloc[0], cy.iloc[-1] - cy.iloc[0]) < ADV["motion_min_move"] * diag:
                continue
        keep.append(tid)
    tr = tr[tr.id.isin(keep)]
    for tid in tr.sort_values(["frame", "id"]).id.unique():
        new_id[tid] = len(new_id) + 1
    tr["id"] = tr.id.map(new_id)
    tr["found_by"] = tr.source.map(SRC_NAMES)
    hinted = tr[tr.hint >= 0]; hint_scores = {}           # per object: the general model's names and their total scores
    for (i, hint), s in (hinted.groupby(["id", "hint"]).score.sum().items() if len(hinted) else []):
        hint_scores.setdefault(int(i), {})[int(hint)] = float(s)
    labels, totals = tr.groupby("id").label.first(), tr.groupby("id").score.sum()
    old_of = {v: k for k, v in new_id.items()}
    names = {int(i): display_name(labels[i], label_scores.get(int(old_of[i])), hint_scores.get(int(i)), totals[i]) for i in labels.index}
    tr["name"] = tr.id.map(names)
    guess = {i: RENAME.get(LABELS[max(d, key=d.get)], LABELS[max(d, key=d.get)]) for i, d in hint_scores.items()}
    tr["also_looks_like"] = tr.id.map(lambda i: guess.get(int(i), ""))
    tr.loc[tr.name == tr.also_looks_like, "also_looks_like"] = ""
    return tr.sort_values(["frame", "id"]).reset_index(drop=True)

# ---- notebook cell 17
class CameraMotion:
    # Background motion between frames (sparse optical flow on corners outside the object boxes) accumulated
    # into a transform that maps each frame back to the first frame's coordinates.
    def __init__(self):
        self.prev = None; self.cum = np.eye(3); self.T = {}
    def update(self, f, gray, boxes, scale):
        if self.prev is not None:
            mask = np.full(self.prev.shape, 255, np.uint8)
            for x1, y1, x2, y2 in (np.asarray(boxes, float).reshape(-1, 4) * scale).astype(int):
                mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 0
            A = None; pts = cv2.goodFeaturesToTrack(self.prev, 600, 0.01, 8, mask=mask)
            if pts is not None and len(pts) >= 8:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, pts, None, winSize=(21, 21), maxLevel=3); ok = st.reshape(-1) == 1
                if ok.sum() >= 8:
                    A, _ = cv2.estimateAffinePartial2D(nxt[ok], pts[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if A is not None:
                S = np.diag([1 / scale, 1 / scale, 1.0]); A3 = S @ np.vstack([A, [0, 0, 1]]) @ np.linalg.inv(S)   # back to full-size pixels
                self.cum = self.cum @ A3
        self.T[f] = self.cum.copy(); self.prev = gray


DIRECTIONS = ["right", "down-right", "down", "down-left", "left", "up-left", "up", "up-right"]

def direction_of(dx, dy):
    return DIRECTIONS[int(((np.degrees(np.arctan2(dy, dx)) + 22.5) % 360) // 45)]


def measure(tr, fps, cam_T=None):
    # -> (one row per object, per-frame values for the video overlay)
    unit = "m" if PIXELS_PER_METER else "px"; k = 1.0 / PIXELS_PER_METER if PIXELS_PER_METER else 1.0
    T = ADV["min_move_px"]; rows, live = [], {}
    for tid, d in tr.groupby("id"):
        d = d.sort_values("frame"); f = d.frame.to_numpy()
        p = np.c_[((d.x1 + d.x2) / 2).to_numpy(), ((d.y1 + d.y2) / 2).to_numpy()]
        if cam_T is not None:
            p = np.array([(cam_T[ff] @ np.array([x, y, 1.0]))[:2] if ff in cam_T else (x, y) for ff, (x, y) in zip(f, p)])
        p = pd.DataFrame(p).rolling(5, center=True, min_periods=1).median().to_numpy()
        anchor, dist, cum = p[0].copy(), 0.0, np.zeros(len(p))
        for i in range(1, len(p)):
            step = float(np.hypot(*(p[i] - anchor)))
            if step >= T:
                dist += step; anchor = p[i].copy()
            cum[i] = dist
        lag = min(5, len(p) - 1)
        speed = np.zeros(len(p))
        if lag > 0:
            disp = np.hypot(*(p[lag:] - p[:-lag]).T); dt = (f[lag:] - f[:-lag]) / fps; speed[lag:] = np.where(disp >= T, disp / dt, 0.0)
        moving = speed > 0
        net = p[-1] - p[0]; net_len = float(np.hypot(*net)); duration = (f[-1] - f[0] + 1) / fps
        moving_s = float(moving.sum() / fps)
        rows.append({"id": int(tid), "name": d.name.iloc[0], "also_looks_like": d.also_looks_like.iloc[0], "found_by": d.found_by.mode().iloc[0],
                     "first_seen_s": round(f[0] / fps, 2), "last_seen_s": round(f[-1] / fps, 2), "seconds_visible": round(duration, 2),
                     f"distance_{unit}": dist * k, f"net_displacement_{unit}": (net_len if net_len >= T else 0.0) * k,
                     f"avg_speed_{unit}_per_s": dist * k / duration, f"avg_speed_while_moving_{unit}_per_s": (dist * k / moving_s) if moving_s else 0.0,
                     f"top_speed_{unit}_per_s": float(speed.max()) * k, "seconds_moving": round(moving_s, 2),
                     "direction": direction_of(*net) if net_len >= T else "not moving",
                     "start_x_px": float(p[0][0]), "start_y_px": float(p[0][1]), "end_x_px": float(p[-1][0]), "end_y_px": float(p[-1][1]),
                     "mean_confidence": float(d.score.mean()), "frames_tracked": int(len(d))})
        for i, ff in enumerate(f):
            live[(int(tid), int(ff))] = (cum[i] * k, speed[i] * k)
    cols = ["id", "name", "also_looks_like", "found_by", "first_seen_s", "last_seen_s", "seconds_visible", f"distance_{unit}", f"net_displacement_{unit}",
            f"avg_speed_{unit}_per_s", f"avg_speed_while_moving_{unit}_per_s", f"top_speed_{unit}_per_s", "seconds_moving", "direction"]
    table = pd.DataFrame(rows)
    return (table[cols + [c for c in table.columns if c not in cols]] if len(table) else pd.DataFrame(columns=cols)), live, unit

# ---- notebook cell 18
PALETTE_BGR = [(214, 120, 42), (52, 104, 235), (122, 175, 27), (0, 161, 237), (164, 123, 232), (0, 131, 0), (214, 80, 98), (72, 73, 227),
               (180, 180, 40), (40, 180, 180), (200, 60, 200), (90, 160, 250)]
color_of = lambda tid: PALETTE_BGR[(int(tid) - 1) % len(PALETTE_BGR)]


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path} (not a video, damaged, or a format OpenCV cannot read)")
    fps = cap.get(cv2.CAP_PROP_FPS); warn = []
    if not fps or not np.isfinite(fps) or fps < 1 or fps > 240:
        warn.append(f"frame rate unreadable ({fps}); assuming 30 fps (speeds depend on it)"); fps = 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    return cap, float(fps), (n if n > 0 else None), warn


def frames_of(cap, limit=None):
    # yields (frame_number starting at 1, BGR image); skips unreadable frames, stops at the end or after `limit` frames
    f, misses = 0, 0
    while limit is None or f < limit:
        ok, img = cap.read()
        if not ok or img is None:
            misses += 1
            if misses > 25:
                return
            continue
        misses = 0; f += 1
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        yield f, img


def draw(img, rows, live, unit, hist, f, fps):
    vis = img.copy(); lines = []
    for r in rows.itertuples():
        col = color_of(r.id); cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
        hist.setdefault(r.id, []).append((f, cx, cy)); pts = [(int(x), int(y)) for ff, x, y in hist[r.id] if f - ff <= ADV["trail"]]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(vis, a, b, col, 2, cv2.LINE_AA)
        cv2.rectangle(vis, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), col, 2)
        tag = f"{r.id} {r.name}"; (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y0 = max(int(r.y1) - th - 6, 0); cv2.rectangle(vis, (int(r.x1), y0), (int(r.x1) + tw + 6, y0 + th + 6), col, -1)
        cv2.putText(vis, tag, (int(r.x1) + 3, y0 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        dist, spd = live.get((r.id, f), (0.0, 0.0))
        recent = [(x, y) for ff, x, y in hist[r.id] if f - ff <= 5]
        if spd > 0 and len(recent) > 1:
            vx, vy = recent[-1][0] - recent[0][0], recent[-1][1] - recent[0][1]; s = 30.0 / max(np.hypot(vx, vy), 1e-6)
            cv2.arrowedLine(vis, (int(cx), int(cy)), (int(cx + vx * s), int(cy + vy * s)), (255, 255, 255), 2, tipLength=0.35)
        lines.append((dist, f"{r.id} {r.name}: {dist:.1f} {unit} moved, {spd:.1f} {unit}/s now", col))
    lines = [(t, c) for _, t, c in sorted(lines, key=lambda x: -x[0])[:ADV["panel_rows"]]]     # objects that moved most first
    if lines:
        w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] for t, _ in lines) + 16; hgt = 18 * len(lines) + 10
        vis[6:6 + hgt, 6:6 + w] = (vis[6:6 + hgt, 6:6 + w] * 0.35).astype(np.uint8)
        for i, (t, col) in enumerate(lines):
            cv2.putText(vis, t, (14, 24 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    stamp = f"{f / fps:6.2f} s"; H, W = vis.shape[:2]
    cv2.putText(vis, stamp, (W - 90, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack([img, vis]) if SIDE_BY_SIDE else vis


def open_writer(path, fps, size):
    for fourcc, ext in (("mp4v", ".mp4"), ("MJPG", ".avi")):
        p = Path(path).with_suffix(ext); vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if vw.isOpened():
            return vw, p
    raise IOError("no video writer available (OpenCV could not open mp4v or MJPG)")


def analyze_video(video_path, out_root):
    video_path = Path(video_path); t_start = time.time()
    out_dir = Path(out_root) / video_path.stem; out_dir.mkdir(parents=True, exist_ok=True); stem = video_path.stem
    cap, fps, n_frames, warnings_ = open_video(video_path)
    limit = int(round(MAX_SECONDS * fps)) if MAX_SECONDS else None
    total = min(n_frames, limit) if (n_frames and limit) else (n_frames or limit)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, ADV["work_side"] / max(W, H, 1))
    motion = MotionCatcher(fps, scale) if USE_MOTION else None
    cam = CameraMotion()          # moving camera: removes camera motion. Fixed camera: only used for the 2-second check below
    tracker = make_tracker(fps); rows = []; stopped = False; frames_done = 0
    bar = progress(total=total, desc=f"Analyzing {video_path.name}")
    try:
        for f, img in frames_of(cap, limit):
            if img.shape[1] != W or img.shape[0] != H:
                H, W = img.shape[:2]; scale = min(1.0, ADV["work_side"] / max(W, H, 1))
            small = cv2.resize(img, (max(int(W * scale), 1), max(int(H * scale), 1)), interpolation=cv2.INTER_AREA) if scale < 1 else img
            try:
                dets = find_objects(img, small, motion)
            except torch.cuda.OutOfMemoryError:
                free_memory(); warnings_.append(f"GPU memory full at frame {f}")
                try:
                    dets = find_objects(img, small, motion)
                except torch.cuda.OutOfMemoryError:
                    if "FasterRCNN" in MODELS:
                        MODELS.pop("FasterRCNN"); free_memory(); warnings_.append("Faster R-CNN switched off (GPU memory full); RT-DETR continues alone")
                    dets = find_objects(img, small, motion)
            for tid, x1, y1, x2, y2, sc, lab, src, hint in track_frame(tracker, dets, img):
                rows.append((f, tid, x1, y1, x2, y2, sc, lab, src, hint))
            if cam is not None and (not CAMERA_IS_FIXED or f <= 2 * fps):
                cam.update(f, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), dets[:, :4] if len(dets) else [], scale)
            frames_done = f; bar.update(1)
    except KeyboardInterrupt:
        stopped = True; warnings_.append(f"stopped by the user after {frames_done} frames; results cover those frames only")
    finally:
        bar.close(); cap.release()
    if frames_done == 0:
        raise IOError(f"{video_path.name}: no frame could be read")
    if CAMERA_IS_FIXED and cam is not None and cam.T:
        shift = float(np.hypot(*cam.cum[:2, 2]))
        if shift > 0.05 * W:
            warnings_.append(f"the background moved {shift:.0f} px in the first 2 s: if the camera itself moves, set CAMERA_IS_FIXED = False "
                             "(a moving conveyor belt or water also causes this; then keep True)")
    tr = pd.DataFrame(rows, columns=["frame", "id", "x1", "y1", "x2", "y2", "score", "label", "source", "hint"])
    tr = clean_tracks(tr, fps, W, H)
    table, live, unit = measure(tr, fps, cam.T if (cam is not None and not CAMERA_IS_FIXED) else None) if len(tr) else (pd.DataFrame(), {}, "px")
    # ---- files
    tracks_out = tr.assign(time_s=(tr.frame / fps).round(3), cx=(tr.x1 + tr.x2) / 2, cy=(tr.y1 + tr.y2) / 2)[
        ["frame", "time_s", "id", "name", "x1", "y1", "x2", "y2", "cx", "cy", "score", "found_by"]] if len(tr) else pd.DataFrame(
        columns=["frame", "time_s", "id", "name", "x1", "y1", "x2", "y2", "cx", "cy", "score", "found_by"])
    tracks_out.round(2).to_csv(out_dir / f"{stem}_tracks.csv", index=False)
    table.round(3).to_csv(out_dir / f"{stem}_movement.csv", index=False)
    video_out = None
    if SAVE_VIDEO:
        cap, _, _, _ = open_video(video_path); by_f = dict(tuple(tr.groupby("frame"))) if len(tr) else {}; hist = {}
        empty = tr.iloc[:0] if len(tr) else pd.DataFrame(columns=["id", "x1", "y1", "x2", "y2", "name"])
        vw = None; vw_size = None
        try:
            for f, img in progress(frames_of(cap, frames_done), total=frames_done, desc=f"Writing video {stem}"):
                out = draw(img, by_f.get(f, empty), live, unit, hist, f, fps)
                if vw is None:
                    vw_size = (out.shape[1], out.shape[0]); vw, video_out = open_writer(out_dir / f"{stem}_tracked.mp4", fps, vw_size)
                if (out.shape[1], out.shape[0]) != vw_size:          # a video writer needs every frame at the same size
                    out = cv2.resize(out, vw_size)
                vw.write(out)
        finally:
            cap.release()
            if vw is not None:
                vw.release()
    elapsed = time.time() - t_start
    counts = table.name.value_counts().to_dict() if len(table) else {}
    summary = {"video": str(video_path), "width": W, "height": H, "fps": fps, "frames_processed": frames_done,
               "seconds_processed": round(frames_done / fps, 2), "processing_seconds": round(elapsed, 1),
               "processing_fps": round(frames_done / max(elapsed, 1e-6), 2), "stopped_early": stopped,
               "settings": {"camera_is_fixed": CAMERA_IS_FIXED, "find_any_object": GENERAL is not None, "motion_fallback": motion is not None,
                            "units": unit, "pixels_per_meter": PIXELS_PER_METER, "my_object_name": MY_NAME, "max_seconds": MAX_SECONDS,
                            "my_objects_look_like": sorted(LOOKALIKE) if LOOKALIKE is not None else None},
               "models": {"trained": list(MODELS), "merged": len(MODELS) == 2,
                          "general": ADV["general_model"] if GENERAL is not None else None, "tracker": "BoT-SORT"},
               "objects_found": int(len(table)), "objects_by_name": counts, "objects": json.loads(table.round(3).to_json(orient="records")) if len(table) else [],
               "warnings": warnings_,
               "files": {"video": str(video_out) if video_out else None, "movement_csv": str(out_dir / f"{stem}_movement.csv"),
                         "tracks_csv": str(out_dir / f"{stem}_tracks.csv")}}
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2))
    summary["files"]["summary_json"] = str(out_dir / f"{stem}_summary.json")
    return summary, table


SAVE_VIDEO, MAX_SECONDS = True, None     # analyze_video makes the result: always a tracked video, of the whole recording

# ---- notebook cell 19
class LiveTrack:
    # Running state of one object while it is followed live (Notebook 3 measures after the video; here it happens as it goes).
    def __init__(self, t):
        self.first_t = self.last_t = t; self.frames = 0; self.raw = []; self.pos = []; self.anchor = None; self.start = None; self.p = None
        self.dist = 0.0; self.speed = 0.0; self.top = 0.0; self.moving_s = 0.0; self.scores = []; self.votes = {}; self.hints = {}
        self.sources = {}; self.display_id = None; self.total = 0.0

    def update(self, t, cx, cy, score, label, source, hint):
        T = ADV["min_move_px"]
        self.raw = (self.raw + [(cx, cy)])[-5:]; p = np.median(np.array(self.raw), 0)          # smoothed position
        if self.anchor is None:
            self.anchor, self.start = p.copy(), p.copy()
        step = float(np.hypot(*(p - self.anchor)))
        if step >= T:                                                                        # wobble filter
            self.dist += step; self.anchor = p.copy()
        self.pos = (self.pos + [(t, p)])[-6:]
        t0, p0 = self.pos[0]; disp = float(np.hypot(*(p - p0)))
        self.speed = disp / (t - t0) if (disp >= T and t > t0) else 0.0
        self.top = max(self.top, self.speed)
        if self.speed > 0:
            self.moving_s += t - self.last_t
        self.votes[label] = self.votes.get(label, 0.0) + score
        if hint >= 0:
            self.hints[hint] = self.hints.get(hint, 0.0) + score
        self.sources[source] = self.sources.get(source, 0) + 1
        self.scores.append(score); self.total += score; self.frames += 1; self.last_t = t; self.p = p

    @property
    def label(self):
        return max(self.votes, key=self.votes.get)

    @property
    def name(self):
        # what the object is called on screen (the same rule as the result: display_name)
        return display_name(self.label, self.votes, self.hints, self.total)

    def is_real(self, diag):
        # the rules Notebook 3 applies after a video (clean_tracks), applied while the object is being followed
        lab, dur = self.label, self.last_t - self.first_t
        if self.frames < ADV["min_track_frames"] or dur < ADV["min_track_s"]:
            return False
        if lab != MOTION_LABEL and max(self.scores) < ADV["min_peak_score"]:
            return False
        if lab == 0 and float(np.median(self.scores)) < ADV["my_min_median"]:
            return False
        if lab == MOTION_LABEL and (dur < ADV["motion_min_track_s"] or np.hypot(*(self.p - self.start)) < ADV["motion_min_move"] * diag):
            return False
        return True


class Viewer:
    # The live window on the PC screen (Q / Esc or closing it stops). Where no window can be opened (e.g. OpenCV without
    # window support, or a remote server), a small preview is shown in the notebook instead.
    def __init__(self, title):
        self.title, self.last, self.n, self.seen, self.handle = title, 0.0, 0, False, None
        headless = sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        try:
            if headless:
                raise cv2.error("no screen")
            cv2.namedWindow(title, cv2.WINDOW_NORMAL); self.mode = "window"
        except cv2.error:
            self.mode = "inline"
            try:
                from IPython.display import display, HTML
                self.handle = display(HTML("<i>starting the live preview ...</i>"), display_id=True)
            except ImportError:
                pass
            print("No live window can be opened here: a small preview is shown below instead. Stop with the notebook's stop button.")

    def _visible(self):
        try:
            return cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def show(self, img):
        # -> False when the user wants to stop
        self.n += 1
        if self.mode == "window":
            if self.seen and not self._visible():      # closed with its X (checked before imshow, which would reopen it)
                return False
            cv2.imshow(self.title, img)
            if self.n == 1:                            # a size that fits the screen, and in front of VS Code once
                h, w = img.shape[:2]; s = min(1.0, 1280 / w, 720 / h)
                for prop, args in ((cv2.resizeWindow, (self.title, int(w * s), int(h * s))),
                                   (cv2.setWindowProperty, (self.title, getattr(cv2, "WND_PROP_TOPMOST", 5), 1))):
                    try:
                        prop(*args)
                    except cv2.error:
                        pass
            key = cv2.waitKey(1) & 0xFF
            if self.n == 3:
                try:
                    cv2.setWindowProperty(self.title, getattr(cv2, "WND_PROP_TOPMOST", 5), 0)
                except cv2.error:
                    pass
            if self._visible():
                self.seen = True
            return key not in (ord("q"), ord("Q"), 27)
        if self.handle is not None and time.time() - self.last > 0.5:
            from IPython.display import Image
            ok, buf = cv2.imencode(".jpg", cv2.resize(img, (640, max(int(640 * img.shape[0] / img.shape[1]), 1))))
            if ok:
                self.handle.update(Image(data=buf.tobytes(), format="jpeg"))
            self.last = time.time()
        return True

    def close(self):
        if self.mode == "window":
            try:
                cv2.destroyWindow(self.title); cv2.waitKey(1)
            except cv2.error:
                pass


def draw_live(img, active, tracks, hist, unit, fps, t_rel, recording, q_hint=True):
    vis = img.copy(); lines = []; k = 1.0 / PIXELS_PER_METER if PIXELS_PER_METER else 1.0
    for tid, x1, y1, x2, y2 in active:
        tr = tracks[tid]; did = tr.display_id; col = color_of(did); name = tr.name
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2; hist.setdefault(did, []).append((t_rel, cx, cy))
        hist[did] = [h for h in hist[did] if t_rel - h[0] <= 1.5]                         # trail: the last 1.5 s
        pts = [(int(x), int(y)) for _, x, y in hist[did]]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(vis, a, b, col, 2, cv2.LINE_AA)
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        tag = f"{did} {name}"; (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        y0 = max(int(y1) - th - 6, 0); cv2.rectangle(vis, (int(x1), y0), (int(x1) + tw + 6, y0 + th + 6), col, -1)
        cv2.putText(vis, tag, (int(x1) + 3, y0 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        if tr.speed > 0 and len(pts) > 2:
            vx, vy = pts[-1][0] - pts[-3][0], pts[-1][1] - pts[-3][1]; s = 30.0 / max(np.hypot(vx, vy), 1e-6)
            cv2.arrowedLine(vis, (int(cx), int(cy)), (int(cx + vx * s), int(cy + vy * s)), (255, 255, 255), 2, tipLength=0.35)
        lines.append((tr.dist, f"{did} {name}: {tr.dist * k:.1f} {unit} moved, {tr.speed * k:.1f} {unit}/s now", col))
    lines = [(t, c) for _, t, c in sorted(lines, key=lambda x: -x[0])[:ADV["panel_rows"]]]     # objects that moved most first
    if lines:
        w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for t, _ in lines) + 16; hgt = 20 * len(lines) + 10
        vis[6:6 + hgt, 6:6 + w] = (vis[6:6 + hgt, 6:6 + w] * 0.35).astype(np.uint8)
        for i, (t, col) in enumerate(lines):
            cv2.putText(vis, t, (14, 26 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    H, W = vis.shape[:2]; mm, ss = divmod(int(t_rel), 60)
    status = f"LIVE {fps:4.1f} fps  {mm:02d}:{ss:02d}" + ("  REC" if recording else "") + ("   Q = stop" if q_hint else "")
    (tw, th), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(vis, (W - tw - 16, 6), (W - 6, 6 + th + 10), (0, 0, 0), -1)
    cv2.putText(vis, status, (W - tw - 11, 6 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255) if recording else (255, 255, 255), 1, cv2.LINE_AA)
    return vis

# ---- notebook cell 20
import logging

class _QuietTracker(logging.Filter):
    # the tracker's camera-motion step says "not enough matching points" for every picture of a plain scene (a blank
    # wall, darkness); harmless, so it is not printed
    def filter(self, record):
        return "not enough matching points" not in record.getMessage()

logging.getLogger("ultralytics").addFilter(_QuietTracker())


class PhoneButtons:
    # Follows the Start / Pause / Cut buttons of the Camera Detector app and shows short messages on the phone ("PC: ...").
    def __init__(self, base):
        self.base, self.state, self.session, self.stopped = base, "ready", 0, False
        threading.Thread(target=self._poll, daemon=True).start()

    def _poll(self):
        while not self.stopped:
            st = phone_get(self.base, "/status")
            if isinstance(st, dict) and "state" in st:
                self.state, self.session = str(st["state"]), int(st.get("session", 0))
            time.sleep(0.25)

    def _send(self, path):
        threading.Thread(target=phone_get, args=(self.base, path, 3.0), daemon=True).start()

    def tell(self, message):
        self._send("/pc?msg=" + urllib.parse.quote(message))

    def cut(self):                             # end the session on the phone too (after Q, the time limit ...)
        self._send("/control?do=cut")

    def stop(self):
        self.stopped = True


def banner(img, text, color=(255, 255, 255)):
    # a big message in the middle of the picture (waiting for Start, paused)
    vis = img.copy(); H, W = vis.shape[:2]; size = 0.9
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 2)
    if tw > W - 60:
        size *= (W - 60) / tw; (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 2)
    x, y = (W - tw) // 2, (H + th) // 2
    cv2.rectangle(vis, (x - 14, y - th - 14), (x + tw + 14, y + 14), (0, 0, 0), -1)
    cv2.putText(vis, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)
    return vis


def make_result(video, out_root):
    # Notebook 3's analysis of a recording, with the result models
    global MODELS
    MODELS = RESULT_SET
    try:
        return analyze_video(video, out_root)
    finally:
        MODELS = LIVE_MODELS


def live_session(cam, buttons, sid, out_root, last_n, est_fps):
    # One session: tracking in the live window + recording, until Cut on the phone, Q, the time limit or the end of the
    # camera. Returns (facts, recording or None, last_n, quit_all).
    global MODELS
    MODELS = LIVE_MODELS
    session = time.strftime("live_%Y%m%d_%H%M%S"); out_dir = Path(out_root) / session; record_to = None
    if SAVE_RESULT:
        out_dir.mkdir(parents=True, exist_ok=True); record_to = out_dir / f"{session}.mp4"
    record_fps = None if cam.kind == "file" else float(np.clip(round(globals().get("CAM_FPS") or 30), 5, 30))   # the camera's speed
    print(f"\nSession {session} started. " + ("Cut on the phone ends it." if buttons else "Click the live window and press Q to stop it."))
    viewer = Viewer("Live tracking - press Q to stop")
    warnings_, unit, tracks, hist, reconnects0 = [], ("m" if PIXELS_PER_METER else "px"), {}, {}, cam.reconnects
    next_id, f, tid_base, W, H, scale, diag = 1, 0, 0, 0, 0, 1.0, 1.0
    tracker, motion, cammot = None, None, CameraMotion()
    fps, t_prev, t_last, run_s, paused, quit_all, stop_reason = est_fps, None, None, 0.0, False, False, None
    cam.start_recording(record_to, record_fps)
    if buttons is not None:
        buttons.tell("recording")
    try:
        while True:
            got = cam.read(last_n)
            if got is None:
                stop_reason = "the video file ended" if cam.kind == "file" else "the camera stopped sending pictures"
                quit_all = True; break
            last_n, _, img = got; now = time.time()
            if buttons is not None and (buttons.session != sid or buttons.state == "ready"):
                stop_reason = "Cut pressed on the phone"; break
            if buttons is not None and buttons.state == "paused":
                if not paused:
                    paused = True; cam.pause_recording(); buttons.tell("paused")
                t_last = t_prev = None
                if not viewer.show(banner(img, "PAUSED - press Resume on the phone", (0, 200, 255))):
                    stop_reason = "Q pressed or window closed"; quit_all = True; break
                continue
            if paused:
                paused = False; cam.resume_recording(); buttons.tell("recording")
            if t_last is not None:
                run_s += now - t_last                  # recording time, without the pauses
            t_last = now; t_rel = run_s; f += 1
            if t_prev is not None:
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
            t_prev = now
            if tracker is None or img.shape[0] != H or img.shape[1] != W:      # the first picture, or a new picture size
                if tracker is not None:
                    tid_base = max(tracks, default=0) + 1
                    warnings_.append(f"the picture size changed to {img.shape[1]} x {img.shape[0]} at {t_rel:.0f} s: objects were followed anew from there")
                H, W = img.shape[:2]; diag = float(np.hypot(W, H)); scale = min(1.0, ADV["work_side"] / max(W, H))
                tracker = make_tracker(est_fps); motion = MotionCatcher(est_fps, scale) if USE_MOTION else None; cammot.prev = None
            small = cv2.resize(img, (max(int(W * scale), 1), max(int(H * scale), 1)), interpolation=cv2.INTER_AREA) if scale < 1 else img
            try:
                dets = find_objects(img, small, motion)
            except torch.cuda.OutOfMemoryError:
                free_memory()
                if "FasterRCNN" in MODELS:
                    MODELS.pop("FasterRCNN"); free_memory(); warnings_.append("Faster R-CNN switched off in the live window (GPU memory full)")
                dets = find_objects(img, small, motion)
            M = None
            if not CAMERA_IS_FIXED:
                cammot.update(f, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), dets[:, :4] if len(dets) else [], scale); cammot.T.clear()
                M = cammot.cum
            active = []
            for tid, x1, y1, x2, y2, sc, lab, srcm, hint in track_frame(tracker, dets, img):
                tid += tid_base; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if M is not None:
                    cx, cy = (M @ np.array([cx, cy, 1.0]))[:2]
                tr = tracks.setdefault(tid, LiveTrack(t_rel)); tr.update(t_rel, cx, cy, sc, lab, srcm, hint)
                if tr.display_id is None and tr.is_real(diag):                    # real: show it from now on, with the next ID
                    tr.display_id = next_id; next_id += 1
                if tr.display_id is not None:
                    active.append((tid, x1, y1, x2, y2))
            vis = draw_live(img, active, tracks, hist, unit, fps, t_rel, record_to is not None, viewer.mode == "window")
            if not viewer.show(vis):
                stop_reason = "Q pressed or window closed"; quit_all = True; break
            if MAX_MINUTES and t_rel >= 60 * MAX_MINUTES:
                stop_reason = f"time limit ({MAX_MINUTES} min)"; break
    except KeyboardInterrupt:
        stop_reason = "the notebook's stop button"; quit_all = True
    except Exception as e:                     # keep what was recorded so far
        import traceback; traceback.print_exc()
        stop_reason = f"an error ({type(e).__name__}: {e})"; quit_all = True
        warnings_.append(f"{stop_reason} stopped the live window")
    finally:
        viewer.close()
        video, recorded_s = cam.stop_recording()
    if buttons is not None and stop_reason != "Cut pressed on the phone":
        buttons.cut()                          # the phone shows "Ready" again
    if cam.reconnects > reconnects0:
        warnings_.append(f"the camera stream dropped and was reconnected {cam.reconnects - reconnects0} time(s)")
    if cam.record_error is not None:
        warnings_.append(f"the recording stopped early ({type(cam.record_error).__name__}: {cam.record_error})")
    if video is None or recorded_s <= 0 or not Path(video).exists():
        video = None
        if SAVE_RESULT:
            try:
                out_dir.rmdir()                # nothing was recorded: no empty folder
            except OSError:
                pass
    facts = {"session": session, "camera_source": str(cam.src), "seconds": round(run_s, 1), "pictures_processed": f,
             "processing_fps": round(f / max(run_s, 1e-6), 2), "stopped_because": stop_reason,
             "objects_shown": sum(tr.display_id is not None for tr in tracks.values()),
             "recorded_seconds": round(recorded_s, 1), "warnings": warnings_}
    return facts, video, last_n, quit_all


def run_live(source, out_root):
    # With the phone buttons: wait for Start, run the session until Cut, make its result, wait for the next Start ...
    # until Q in the window (or the notebook's stop button). Without them: one session that starts at once and ends with Q.
    global MODELS
    kind, src = parse_source(source)
    buttons = PhoneButtons(PHONE_BASE) if PHONE_BUTTONS else None
    cam = LatestFrame(source); results, done_session, quit_all = [], None, False
    try:
        got = cam.read(timeout=12)
        if got is None:
            camera_help(kind); raise IOError(f"no picture from {src}")
        last_n, _, img = got
        MODELS = LIVE_MODELS
        scale = min(1.0, ADV["work_side"] / max(img.shape[:2]))
        print("Warming up the models ...")
        times = []
        for _ in range(6):                     # the first pictures are slow (GPU start-up); the speed is measured after them
            got = cam.read(last_n)
            if got is None:
                break
            last_n, _, img = got
            small = cv2.resize(img, (max(int(img.shape[1] * scale), 1), max(int(img.shape[0] * scale), 1))) if scale < 1 else img
            t0 = time.time(); find_objects(img, small, None); times.append(time.time() - t0)
        est_fps = float(np.clip(1.0 / max(float(np.median(times[1:] or times or [0.1])), 1e-3), 5, 60))
        print(f"Live window: about {est_fps:.0f} pictures per second expected.")
        while not quit_all:
            sid = None
            if buttons is not None:            # wait for Start on the phone
                buttons.tell("ready: press Start")
                print("\nWaiting for Start on the phone (Q in the live window quits) ...")
                viewer = Viewer("Live tracking - press Q to stop")
                try:
                    while True:
                        got = cam.read(last_n)
                        if got is None:
                            print("The camera stopped sending pictures."); quit_all = True; break
                        last_n, _, img = got
                        if buttons.state == "running" and buttons.session != done_session:
                            sid = buttons.session; break
                        if not viewer.show(banner(img, "Press Start on the phone")):
                            quit_all = True; break
                finally:
                    viewer.close()
                if quit_all:
                    break
            facts, video, last_n, quit_all = live_session(cam, buttons, sid, out_root, last_n, est_fps)
            done_session = sid
            print(f"Session {facts['session']} ended ({facts['stopped_because']}) after {fmt_time(facts['seconds'])} of recording: "
                  f"{facts['pictures_processed']} pictures at {facts['processing_fps']} per second, {facts['objects_shown']} object(s) shown live")
            for w in facts["warnings"]:
                print("NOTE:", w)
            summary = table = None
            if video:
                if buttons is not None:
                    buttons.tell("making the result ...")
                print(f"Making the result from the {fmt_time(facts['recorded_seconds'])} recording, like Notebook 3 "
                      f"(your models: {_model_names(RESULT_SET)}) ...")
                try:
                    summary, table = make_result(video, out_root)
                except Exception:
                    import traceback; traceback.print_exc(); quit_all = True
                if summary is not None:
                    print(f"{summary['frames_processed']} frames ({summary['seconds_processed']} s of video) in "
                          f"{fmt_time(summary['processing_seconds'])}: {summary['objects_found']} object(s) {summary['objects_by_name'] or ''}")
                    for w in summary["warnings"]:
                        print("NOTE:", w)
                    print("Saved in", Path(summary["files"]["summary_json"]).parent)
                    if buttons is not None:
                        buttons.tell(f"result saved: {summary['objects_found']} object(s). Start = new session")
                    quit_all = quit_all or bool(summary.get("stopped_early"))
            elif SAVE_RESULT:
                print("Nothing was recorded in this session.")
            results.append({"live": facts, "summary": summary, "table": table})
            if buttons is None:
                quit_all = True                # without phone buttons: one session per run of Section 5
    except KeyboardInterrupt:
        print("Stopped with the notebook's stop button.")
    finally:
        cam.release()
        if buttons is not None:
            buttons.tell("stopped"); buttons.stop()
    return results
