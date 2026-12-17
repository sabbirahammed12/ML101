#!/usr/bin/env python3
"""RT-Track: live tracking with the phone camera.

Starts the live server: connects to the phone camera (Camera Detector app), opens the
live tracking window on the PC and, after each session, saves a full result like
Notebook 3 (tracked video, movement table, tracks and summary).

    python main.py                                   # phone over USB (adb forward is done for you)
    python main.py --source http://192.168.0.105:8080/video     # phone over Wi-Fi
    python main.py --source 0                        # a webcam
    python main.py --source data/test.mp4            # a video file (good for a test)

It runs with the Python environment the notebooks use, D:\\Projects\\last\\.venv
(torch, ultralytics and the rest are already installed there). Started with any other
Python, main.py restarts itself with that one. Nothing is ever installed or changed.

Press Start / Pause / Cut in the phone app to control sessions, and Q in the live
window to quit. Run `python main.py --help` for every option.
"""

from __future__ import annotations

import argparse
import glob
import http.client
import importlib.util
import os
import re
import socket
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path
import urllib.error
import urllib.request
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ENGINE = HERE / "support" / "live_engine.py"

# The environment that has every package (the notebooks' kernel). Override with --venv or RTTRACK_VENV.
DEFAULT_VENV = os.environ.get("RTTRACK_VENV", r"D:\Projects\last\.venv")

# module -> package name, checked before anything is loaded
REQUIRED = {"torch": "torch", "torchvision": "torchvision", "ultralytics": "ultralytics",
            "lap": "lap", "psutil": "psutil", "tqdm": "tqdm", "scipy": "scipy", "yaml": "pyyaml",
            "cv2": "opencv-python", "pandas": "pandas", "matplotlib": "matplotlib"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="RT-Track live tracking server (phone camera -> PC).")
    ap.add_argument("--project", default=os.environ.get("MTB_ROOT", r"D:\VIDEO TRAIN MODEL"),
                    help="project folder of Notebooks 1-3 (trained models are read from here)")
    ap.add_argument("--source", default="http://127.0.0.1:8080/video",
                    help="phone URL, webcam number or video file (default: Camera Detector app over USB)")
    ap.add_argument("--moving-camera", action="store_true",
                    help="phone held in the hand (its own movement is removed); default: phone on a stand")
    ap.add_argument("--no-buttons", action="store_true",
                    help="ignore the app's Start/Pause/Cut buttons: start at once, Q stops")
    ap.add_argument("--live-models", default="RT-DETR",
                    choices=["RT-DETR", "RT-DETR+FasterRCNN", "YOLOv8", "none"],
                    help="trained models in the live window (default RT-DETR)")
    ap.add_argument("--result-models", default="RT-DETR+FasterRCNN",
                    choices=["RT-DETR", "RT-DETR+FasterRCNN", "YOLOv8", "none"],
                    help="trained models for the result made after each session")
    ap.add_argument("--no-general", action="store_true", help="do not find the 80 everyday object types")
    ap.add_argument("--no-motion", action="store_true", help="do not catch other moving things (MOG2)")
    ap.add_argument("--name", default=None, help="name for your trained object (default: from Notebook 1)")
    ap.add_argument("--no-real-names", action="store_true",
                    help="call everything your trained models find by --name (default: car, bolt, bottle ... from your training videos)")
    ap.add_argument("--rename", action="append", default=[], metavar="OLD=NEW",
                    help="your own name for a name, e.g. --rename toothbrush=bolt (can be given more than once)")
    ap.add_argument("--strictness", type=float, default=0.75, help="how sure the trained models must be (0-1)")
    ap.add_argument("--pixels-per-meter", type=float, default=None, help="e.g. 850 -> metres and m/s")
    ap.add_argument("--no-save", action="store_true", help="live window only, no recording or result")
    ap.add_argument("--side-by-side", action="store_true", help="result video shows original and tracked picture")
    ap.add_argument("--minutes", type=float, default=None, help="stop by itself after this many minutes")
    ap.add_argument("--output", default=None, help="results folder (default: <project>/live_results)")
    ap.add_argument("--venv", default=DEFAULT_VENV,
                    help=r"Python environment with the packages (default: D:\Projects\last\.venv)")
    ap.add_argument("--no-adb", action="store_true",
                    help="do not run 'adb forward' for the USB address (127.0.0.1)")
    ap.add_argument("--adb", default=None, help=r"path of adb.exe, if it is not found by itself")
    ap.add_argument("--wait", type=float, default=120,
                    help="seconds to wait for the phone before giving up (default 120)")
    ap.add_argument("--no-venv", action="store_true",
                    help="run with the Python that started main.py instead of the --venv one")
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------- Python environment
def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def same_path(a: Path, b: Path) -> bool:
    try:
        return os.path.normcase(str(a.resolve())) == os.path.normcase(str(b.resolve()))
    except OSError:
        return False


def missing_packages() -> list[tuple[str, str]]:
    return [(m, p) for m, p in REQUIRED.items() if importlib.util.find_spec(m) is None]


def switch_to_venv(args, argv) -> None:
    """Restart main.py with the venv's Python unless this already is that Python."""
    if args.no_venv or os.environ.get("RTTRACK_CHILD") == "1":
        return
    venv = Path(args.venv).expanduser()
    if same_path(Path(sys.prefix), venv):
        return                                   # already running in the venv
    py = venv_python(venv)
    if not py.exists():
        if not missing_packages():
            print(f"Note: {py} not found; using this Python, which has every package:\n  {sys.executable}\n")
            return
        sys.exit(f"Python environment not found: {py}\n"
                 f'Give the folder of your environment with  --venv "D:\\path\\to\\.venv"')
    print(f"Starting with the notebooks' Python: {py}\n", flush=True)
    env = dict(os.environ, RTTRACK_CHILD="1")
    proc = subprocess.Popen([str(py), str(Path(__file__).resolve()), *argv], env=env)
    while True:
        try:
            sys.exit(proc.wait())
        except KeyboardInterrupt:
            continue                             # Ctrl+C is handled by main.py inside the venv


# ----------------------------------------------------------------------------- the phone
def find_adb(given: str | None = None) -> str | None:
    """Android Studio's adb first (a second, different adb would restart its adb server and drop the forward)."""
    if given:
        return given if Path(given).exists() else None
    exe = "adb.exe" if os.name == "nt" else "adb"
    roots = [os.environ.get("ANDROID_HOME"), os.environ.get("ANDROID_SDK_ROOT")]
    for cfg in glob.glob(os.path.join(os.environ.get("APPDATA", ""), "Google", "AndroidStudio*", "options", "other.xml")):
        try:                                                        # the SDK folder Android Studio itself uses
            m = re.search(r'android\.sdk\.path"\s+value="([^"]+)"', Path(cfg).read_text(encoding="utf-8", errors="ignore"))
            roots.append(m.group(1) if m else None)
        except OSError:
            pass
    if os.environ.get("LOCALAPPDATA"):
        roots.append(str(Path(os.environ["LOCALAPPDATA"]) / "Android" / "Sdk"))       # Windows default
    roots += [r"C:\Android\Sdk", r"D:\Android\Sdk", r"D:\AndroidSdk", r"C:\Android\android-sdk",
              os.path.join(os.environ.get("ProgramFiles(x86)", ""), "Android", "android-sdk"),
              str(Path.home() / "Library" / "Android" / "sdk"), str(Path.home() / "Android" / "Sdk")]
    for root in roots:
        if root and (Path(root) / "platform-tools" / exe).exists():
            return str(Path(root) / "platform-tools" / exe)
    return shutil.which("adb")


def run_adb(adb: str, *a: str) -> tuple[int, str]:
    try:
        r = subprocess.run([adb, *a], capture_output=True, text=True, timeout=30)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (OSError, subprocess.SubprocessError) as e:
        return 1, str(e)


def adb_phones(adb: str) -> list[tuple[str, str]]:
    """[(serial, state)] from 'adb devices'; state is device / unauthorized / offline / ..."""
    _, out = run_adb(adb, "devices")
    rows = [l.split() for l in out.splitlines() if l.strip() and not l.startswith(("List of", "*"))]
    return [(r[0], r[1]) for r in rows if len(r) >= 2]


def adb_forward(adb: str, port: int) -> tuple[bool, str]:
    phones = [p for p, st in adb_phones(adb) if st == "device"]
    real = [p for p in phones if not p.startswith("emulator-")] or phones
    if not real:
        return False, "no phone"
    args = (["-s", real[0]] if len(phones) > 1 else []) + ["forward", f"tcp:{port}", f"tcp:{port}"]
    code, out = run_adb(adb, *args)
    return code == 0, out


def probe(url: str, timeout: float = 3.0) -> tuple[str, str]:
    """Asks the camera app for /status. -> ok | refused (nothing listens) | no_app (adb listens, app does not) |
    timeout (address not reachable) | error"""
    u = urlsplit(url if "://" in url else "http://" + url)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # local address: never a proxy
    try:
        with opener.open(f"{u.scheme}://{u.netloc}/status", timeout=timeout) as r:
            return "ok", r.read(300).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:                     # it answered (another camera app has no /status)
        return "ok", f"HTTP {e.code}"
    except urllib.error.URLError as e:
        reason = e.reason
        if isinstance(reason, ConnectionRefusedError) or "refused" in str(reason).lower() or "10061" in str(reason):
            return "refused", str(reason)
        if isinstance(reason, (socket.timeout, TimeoutError)) or "timed out" in str(reason).lower():
            return "timeout", str(reason)
        if isinstance(reason, ConnectionResetError):
            return "no_app", str(reason)
        return "error", str(reason)
    except (ConnectionResetError, http.client.RemoteDisconnected, http.client.BadStatusLine) as e:
        return "no_app", str(e) or type(e).__name__
    except (socket.timeout, TimeoutError) as e:
        return "timeout", str(e) or "timed out"
    except OSError as e:
        return "error", str(e)


def wait_for_phone(source, args) -> bool:
    """For a phone address: sets up USB (adb forward) and waits until the camera app answers, saying what is wrong."""
    if not isinstance(source, str) or not re.match(r"^(https?://|\d{1,3}(\.\d{1,3}){3}|localhost)", source.strip(), re.I):
        return True                                          # a webcam number or a video file
    u = urlsplit(source if "://" in source else "http://" + source)
    usb = u.hostname in ("127.0.0.1", "localhost"); port = u.port or 80
    adb = None if (not usb or args.no_adb) else find_adb(args.adb)
    if usb and not args.no_adb:
        if adb:
            print(f"USB: using adb at {adb}")
        else:
            print("USB: adb.exe was not found. It is in Android Studio's SDK folder, platform-tools. Give its path:\n"
                  '       python main.py --adb "C:\\Users\\<you>\\AppData\\Local\\Android\\Sdk\\platform-tools\\adb.exe"\n'
                  "     (Android Studio > Settings > Languages & Frameworks > Android SDK shows the SDK folder), or use Wi-Fi:\n"
                  "       python main.py --source http://<the Wi-Fi address the app shows>:8080/video")
            return False
    deadline, said, first = time.time() + max(args.wait, 0), set(), True

    def say(key, text):
        if key not in said:
            said.add(key); print(text, flush=True)

    while True:
        if adb:
            states = dict((st, p) for p, st in adb_phones(adb))
            if "device" in states:
                ok, out = adb_forward(adb, port)
                if ok:
                    say("fwd", f"USB: adb forward tcp:{port} tcp:{port}  done (PC 127.0.0.1:{port} -> phone)")
                else:
                    say("fwdfail" + out, f"USB: adb forward did not work: {out}")
            elif "unauthorized" in states:
                say("unauth", "USB: the phone has not allowed this PC yet. Unlock the phone and tap 'Allow' on 'Allow USB debugging?'.")
            elif "offline" in states:
                say("offline", "USB: the phone shows as 'offline'. Unplug the cable and plug it in again.")
            else:
                say("nophone", "USB: adb sees no phone. Plug in the USB cable (a data cable, not charge-only), turn on\n"
                               "     'USB debugging' in Developer options, and tap 'Allow' on the phone.")
        state, detail = probe(source)
        if state == "ok":
            print(f"Phone: the camera app answers at {u.hostname}:{port}  ({detail[:80]})", flush=True)
            return True
        if state == "no_app" or (usb and adb and state == "timeout"):
            say("noapp", "Phone: connected, but the Camera Detector app does not answer. Open the app on the phone,\n"
                         "       so it shows the camera, and keep it on screen (screen on, not locked).")
        elif state == "refused" and not usb:
            say("wrefused", f"Wi-Fi: nothing answers at {u.hostname}:{port}. Open the app and use exactly the address it shows.")
        elif state == "timeout" and not usb:
            say("wtimeout", f"Wi-Fi: the PC cannot reach {u.hostname}. Phone and PC must be on the same Wi-Fi (not a guest\n"
                            "        network), with no VPN on the PC. A USB cable avoids this.")
        elif state == "refused" and (args.no_adb or not adb):
            say("refused", f"USB: nothing listens on 127.0.0.1:{port}. Run  adb forward tcp:{port} tcp:{port}  first.")
        elif state == "refused" and "fwd" in said:
            say("refused2", f"USB: 127.0.0.1:{port} is not forwarded right now (adb restarted?). Trying again ...")
        elif state == "error":
            say("err" + detail, f"Phone: {detail}")
        if first:
            print(f"Waiting for the phone (up to {args.wait:.0f} s; Ctrl+C to stop) ...", flush=True); first = False
        if time.time() >= deadline:
            print("The phone did not answer in time. Fix the point above and run main.py again.")
            return False
        time.sleep(2)


def check_packages() -> None:
    missing = missing_packages()
    if not missing:
        return
    print("This Python is missing some packages that RT-Track needs:")
    print(f"  {sys.executable}\n")
    for m, p in missing:
        print(f"  {m:<12} ({p})")
    print("\nNothing was installed or changed. Run main.py with the environment that has them:")
    print('  python main.py --venv "D:\\path\\to\\.venv"')
    sys.exit(1)


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parse_args(argv)
    switch_to_venv(args, argv)                   # returns only when this Python is the one to use

    if not ENGINE.exists():
        sys.exit(f"Missing {ENGINE}. Keep main.py next to the support/ folder.")
    project = Path(args.project).expanduser()
    if not project.exists():
        sys.exit(f"Project folder not found: {project}\nGive the folder of Notebooks 1-3 with --project.")
    check_packages()

    # Plots in the setup cells (camera test picture) are saved silently instead of opening windows.
    import matplotlib
    matplotlib.use("Agg")

    source = int(args.source) if args.source.isdigit() else args.source
    bad = [r for r in args.rename if "=" not in r]
    if bad:
        sys.exit(f"--rename needs OLD=NEW, e.g. --rename toothbrush=bolt (got: {', '.join(bad)})")
    rename = dict(r.split("=", 1) for r in args.rename)
    output = args.output or str(project / "live_results")

    # The notebook's settings cell, filled from the command line.
    settings = {
        "PROJECT_FOLDER": str(project),
        "CAMERA_SOURCE": source,
        "CAMERA_IS_FIXED": not args.moving_camera,
        "USE_PHONE_BUTTONS": not args.no_buttons,
        "TRAINED_MODELS": args.live_models,
        "RESULT_MODELS": args.result_models,
        "FIND_ANY_OBJECT": not args.no_general,
        "MOTION_FALLBACK": not args.no_motion,
        "MY_OBJECT_NAME": args.name,
        "SHOW_REAL_NAMES": not args.no_real_names,
        "RENAME": rename,
        "MY_OBJECT_STRICTNESS": args.strictness,
        "PIXELS_PER_METER": args.pixels_per_meter,
        "SAVE_RESULT": not args.no_save,
        "SIDE_BY_SIDE": args.side_by_side,
        "MAX_MINUTES": args.minutes,
        "OUTPUT_FOLDER": output,
        "INSTALL_MISSING": False,                # never install anything
    }
    os.environ.setdefault("MTB_ROOT", str(project))
    sys.path.insert(0, str(HERE / "support"))

    print("=" * 64)
    print("RT-Track live server")
    print(f"  python  : {sys.executable}\n  project : {project}\n  camera  : {source}\n  results : {output}")
    print("=" * 64)
    try:
        phone_ok = wait_for_phone(source, args)
    except KeyboardInterrupt:
        phone_ok = False; print("\nStopped with Ctrl+C.")
    if not phone_ok:
        return 1

    # Setup, camera connection, models and engine (notebook sections 1-4). The engine runs as a real
    # module named "rt_live", so dataclasses and globals() behave exactly as in the notebook.
    module = types.ModuleType("rt_live")
    module.__dict__.update(settings, __file__=str(ENGINE))
    sys.modules["rt_live"] = module
    try:
        exec(compile(ENGINE.read_text(encoding="utf-8"), str(ENGINE), "exec"), module.__dict__)
    except OSError as e:
        if str(e).startswith("no picture from"):  # the checklist above says what to look at
            print(f"\nStopped: {e}")
            return 1
        raise
    ns = module.__dict__

    # Section 5: go live.
    o = Path(output)
    out_root = o if (o.is_absolute() and Path(o.anchor).exists()) else ns["PROJECT_ROOT"] / "live_results"
    out_root.mkdir(parents=True, exist_ok=True)
    try:
        results = ns["run_live"](source, out_root)
    except KeyboardInterrupt:
        print("\nStopped with Ctrl+C.")
        results = []
    finally:
        ns["free_memory"]()

    # Section 6: a short report of every saved session.
    saved = [r for r in results if r.get("summary") is not None]
    print(f"\nDone: {len(results)} session(s), {len(saved)} result(s) saved in {out_root}")
    for r in saved:
        s, table = r["summary"], r["table"]
        print(f"\n=== {Path(s['video']).stem}: {s['objects_found']} object(s) {s['objects_by_name'] or ''}")
        if len(table):
            cols = [c for c in table.columns if not c.startswith(("start_", "end_"))]
            print(table[cols].round(2).to_string(index=False))
        for kind, f in s.get("files", {}).items():
            if f:
                print(f"  {kind:<13} {f}")
    print(f"\nTotal time: {ns['fmt_time'](time.time() - ns['NOTEBOOK_T0'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
