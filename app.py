"""Face Swap Filter: live camera -> Target Face swap -> Virtual Camera (for Discord).

Personal use only (insightface pretrained models are non-commercial).
"""
import io
import json
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
import traceback
import urllib.request
import zipfile
from types import SimpleNamespace
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import keyboard
import numpy as np
import onnxruntime
import pyvirtualcam
from insightface.app import FaceAnalysis
from insightface.app.common import Face
from insightface.model_zoo import get_model
from insightface.utils import face_align
from PIL import Image, ImageDraw, ImageTk

import extras

ROOT = Path(__file__).parent
FACES_DIR = ROOT / "faces"
SWAPPER_PATH = ROOT / "models" / "inswapper_128.onnx"
ENHANCER_PATH = ROOT / "models" / "GFPGANv1.4.onnx"  # optional
SETTINGS_PATH = ROOT / "settings.json"
VERSION_PATH = ROOT / "VERSION"  # bump this on every push so testers see "update available"
VERSION_URL = "https://raw.githubusercontent.com/Fasm11/Camera-Swap/main/VERSION"
ZIP_URL = "https://github.com/Fasm11/Camera-Swap/archive/refs/heads/main.zip"
# 5 landmark positions of an FFHQ-aligned 512px face (what GFPGAN expects), as fractions of the crop
FFHQ_512 = np.array([[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
                     [0.39308822, 0.72541100], [0.61150205, 0.72490465]], np.float32) * 512
MAX_PHOTOS = 10
MIN_FPS = 15
FULL_CHECK_EVERY = 30  # frames of tracking between full-frame detections
SIZES = ["1920x1080", "1280x720", "960x540", "640x360"]  # best to worst; auto-downscale walks down this list
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULTS = {
    "camera": 0,
    "face": "",
    "size": "1920x1080",
    "fps": 24,  # output frame rate, delivered at exactly even spacing (24, 30 or 60); 24 leaves the most ms per frame for quality
    "detect_samples": 3,  # 1-3: landmark readings averaged per frame (more = steadier face, costs detector time in the background)
    "smooth_mode": True,  # swap model runs in the background; every frame still gets the face placed fresh (needed for 60 fps)
    "auto_downscale": True,
    "grace_seconds": 0.5,  # hold last swapped frame this long when the face is lost
    "lost_face": "raw",  # what to send after the grace hold: "raw" or "black"
    "det_size": 480,  # bigger finds small/turned faces better, but is slower
    "sharpen": 0.5,  # unsharp strength on the swapped face (the swap model is 128px, so it is soft); 0 = off
    "track_face": True,  # detect only near the last face (sharper landmarks, faster); full-frame check now and then
    "presets": {},  # {face name: {look settings}}, applied when that face is picked
    "close_to_tray": True,  # the window's X hides it to the tray icon instead of quitting
    "start_minimized": False,  # launch hidden in the tray
    "output_window": True,  # clean video-only window: share it in Discord with Share Your Screen (no driver needed)
    "use_obs": True,  # also feed OBS Virtual Camera when OBS is installed; silently skipped if not
    "auto_start": True,  # connect to the camera on launch with the last face (only if consent was already given)
    "mirror": False,  # flip the output left-right
    "check_updates": True,  # ask GitHub for the latest VERSION on start (the only network call the app makes itself)
    "hotkey_next_face": "f11",
    "grain_match": 0.7,  # 0..1: add the live camera's noise to the pasted face so it does not look smoother than you; 0 = off
    "occlusion": False,  # experimental: keep mugs, phones, mics, glasses and hair in front of the swapped face
    "theme": "dark",  # "dark" or "light"
    "large_text": False,
    "setup_done": False,  # the first-run check has been shown
    "camera_caps": {},  # {camera index: {"1920x1080": fps the camera really delivers}} from the camera probe
    "color_match": 0.7,  # 0..1: pull the swapped face's colours toward your live skin tone; 0 = off
    "track_motion": True,  # smooth mode: follow the face every frame with optical flow, detections only correct drift
    "stabilize": True,  # smooth landmark jitter so the face does not shimmer
    "stability": 0.8,  # 0..1: how hard a steady face is smoothed (higher = steadier, slightly more lag on slow moves)
    "enhance": False,  # GFPGAN face enhancer: much sharper, but costs a lot of fps. Needs ENHANCER_PATH
    "enhance_strength": 0.8,  # 0..1 blend of enhanced face over the swapped face
    "hotkey_swap": "f9",
    "hotkey_raw": "f10",
    "preview": True,
}

def _row(page, key, label, kind, **opts):
    return {"page": page, "key": key, "label": label, "kind": kind, "opts": opts}


def _num(lo, hi, step):
    return {"lo": lo, "hi": hi, "step": step}


# One table drives the Settings screen: which page, label, and how each value is shown and checked.
SETTING_ROWS = [
    _row("Picture", "size", "Resolution (next Start)", "choice", values=SIZES),
    _row("Picture", "sharpen", "Face sharpening (0 = off)", "float", **_num(0, 2, 0.1)),
    _row("Picture", "color_match", "Colour match to live face (0 = off)", "float", **_num(0, 1, 0.1)),
    _row("Picture", "grain_match", "Camera grain on the face (0 = off)", "float", **_num(0, 1, 0.1)),
    _row("Picture", "enhance", "Face enhancer (slow, needs model)", "bool"),
    _row("Picture", "enhance_strength", "Enhancer strength (0-1)", "float", **_num(0, 1, 0.1)),
    _row("Picture", "occlusion", "Mugs, phones, hair stay in front (experimental)", "bool"),
    _row("Picture", "mirror", "Mirror output (flip left-right)", "bool"),
    _row("Stability", "fps", "Frame rate (next Start)", "choice", values=[24, 30, 60], cast=int),
    _row("Stability", "smooth_mode", "Smooth mode (swap runs behind)", "bool"),
    _row("Stability", "track_face", "Track the face (sharper, faster)", "bool"),
    _row("Stability", "track_motion", "Follow face every frame (flow)", "bool"),
    _row("Stability", "stabilize", "Stabilize face (less shimmer)", "bool"),
    _row("Stability", "stability", "Stability 0-1 (higher = steadier)", "float", **_num(0, 1, 0.1)),
    _row("Stability", "detect_samples", "Landmark samples (steadier, 1-3)", "choice", values=[1, 2, 3], cast=int),
    _row("Stability", "det_size", "Detection size (next Start)", "choice", values=[320, 480, 640], cast=int),
    _row("Stability", "auto_downscale", "Auto-lower resolution if slow", "bool"),
    _row("Stability", "grace_seconds", "Hold last frame when face lost (s)", "float", **_num(0, 5, 0.1)),
    _row("Stability", "lost_face", "When face stays lost", "choice", values=["raw", "black"]),
    _row("App", "auto_start", "Start on launch (last face)", "bool"),
    _row("App", "start_minimized", "Start hidden in the tray", "bool"),
    _row("App", "close_to_tray", "Close button hides to tray", "bool"),
    _row("App", "output_window", "Output window (share it in Discord)", "bool"),
    _row("App", "use_obs", "Also feed OBS Virtual Camera if installed", "bool"),
    _row("App", "preview", "Show preview (costs some fps)", "bool"),
    _row("App", "check_updates", "Check GitHub for updates on start", "bool"),
    _row("App", "theme", "Theme", "choice", values=["dark", "light"]),
    _row("App", "large_text", "Larger text", "bool"),
    _row("App", "hotkey_swap", "Hotkey: swap on/off", "hotkey"),
    _row("App", "hotkey_raw", "Hotkey: Raw Feed", "hotkey"),
    _row("App", "hotkey_next_face", "Hotkey: next face", "hotkey"),
]


def parse_setting(spec, raw):
    """The checked, correctly typed value for one setting from what the screen holds. Raises ValueError if it is not valid."""
    kind, o = spec["kind"], spec["opts"]
    if kind == "bool":
        return bool(raw)
    if kind == "float":
        return min(o["hi"], max(o["lo"], float(raw)))
    if kind == "choice":
        value = o.get("cast", str)(raw)
        if str(value) not in [str(v) for v in o["values"]]:
            raise ValueError(f"{spec['label']}: {raw!r} is not one of {o['values']}")
        return value
    value = str(raw).strip().lower()  # hotkey
    keyboard.parse_hotkey(value)  # raises ValueError on a bad key name
    return value


STABLE_24 = {  # settings for the steadiest picture: even 24 fps, background swap, averaged landmarks, strong smoothing
    "fps": 24, "smooth_mode": True, "track_motion": True, "detect_samples": 3, "det_size": 480, "stabilize": True, "stability": 0.8,
    "track_face": True, "size": "1920x1080",
}

try:
    onnxruntime.preload_dlls()  # find CUDA/cuDNN from pip packages
except Exception:  # CPU-only runtime has nothing to preload
    pass
PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]


# ---------- Settings ----------
def load_settings(path=SETTINGS_PATH):
    """Defaults overlaid with the saved file; unknown or broken files fall back to defaults."""
    cfg = dict(DEFAULTS)
    try:
        saved = json.loads(Path(path).read_text())
        cfg.update({k: v for k, v in saved.items() if k in DEFAULTS and type(v) is type(DEFAULTS[k])})
    except (OSError, ValueError):
        pass
    return cfg


def save_settings(cfg, path=SETTINGS_PATH):
    Path(path).write_text(json.dumps(cfg, indent=2))


PRESET_KEYS = ("sharpen", "color_match", "grain_match", "stabilize", "enhance", "enhance_strength")  # the "look" settings, per face


def preset_from(cfg):
    return {k: cfg[k] for k in PRESET_KEYS}


def apply_preset(cfg, preset):
    """Copy known, correctly typed preset values into cfg; ignore anything else. Returns True if any applied."""
    ok = {k: v for k, v in preset.items() if k in PRESET_KEYS and type(v) is type(DEFAULTS[k])}
    cfg.update(ok)
    return bool(ok)


def make_tray_icon():
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((4, 4, 60, 60), fill=(60, 120, 220, 255))
    d.ellipse((20, 22, 28, 30), fill="white")
    d.ellipse((36, 22, 44, 30), fill="white")
    d.arc((20, 28, 44, 48), 20, 160, fill="white", width=3)
    return img


def has_obs():
    return any((Path(os.environ.get(var, "")) / "obs-studio").exists() for var in ("ProgramFiles", "ProgramFiles(x86)"))


def measure_pipeline(cfg, status=lambda text: None):
    """Time the real models and the per-frame work on this PC, for auto-tune (about 20 s).
    Swap and detection are timed together because they share the GPU: that is how they run for real."""
    status("Auto-tune: loading models...")
    detector = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=PROVIDERS)
    detector.prepare(ctx_id=0, det_size=(cfg["det_size"], cfg["det_size"]))
    swapper = get_model(str(SWAPPER_PATH), providers=PROVIDERS)
    source = Face(embedding=np.random.default_rng(0).normal(size=512).astype(np.float32))
    rng = np.random.default_rng(1)
    base = cv2.cvtColor(cv2.GaussianBlur(rng.integers(0, 255, (1080, 1920), dtype=np.uint8), (0, 0), 2.5), cv2.COLOR_GRAY2BGR)

    def median_ms(fn, n):
        for _ in range(2):
            fn()
        times = []
        for _ in range(n):
            t = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t) * 1000)
        return float(np.median(times))

    def face_geometry(w, h):  # a face about 45% of the picture height, like a webcam picture
        ew = h * 0.45 / 5.4
        cx, cy = w / 2, h / 2
        kps = np.array([[-ew, -0.7 * ew], [ew, -0.7 * ew], [0, 0.2 * ew], [-0.8 * ew, 1.3 * ew], [0.8 * ew, 1.3 * ew]], np.float32) + [cx, cy]
        return kps, np.array([cx - 2.1 * ew, cy - 2.7 * ew, cx + 2.1 * ew, cy + 2.7 * ew], np.float32)

    frame_ms = {}
    fake = np.clip(rng.normal(128, 40, (128, 128, 3)), 0, 255).astype(np.uint8)
    for size in SIZES:
        status(f"Auto-tune: timing {size}...")
        w, h = parse_size(size)
        frame = cv2.resize(base, (w, h), interpolation=cv2.INTER_AREA)
        kps, box = face_geometry(w, h)
        x1, y1, x2, y2 = padded_box(box, w, h)
        crop, lk, lb = frame[y1:y2, x1:x2], kps - [x1, y1], box - [x1, y1, x1, y1]
        tracker, state = FaceTracker(), {}
        tracker.start(frame, kps, box)

        def work():  # what the video loop does every frame in smooth mode (without the optional enhancer and occlusion)
            swapped = paste_aligned(crop, fake, lk, 2.0)
            color_match(swapped, crop, lb, 0.7, state)
            sharpen_region(swapped, lb, 0.5)
            estimate_noise(cv2.cvtColor(crop[int(lb[1]):int(lb[3]), int(lb[0]):int(lb[2])], cv2.COLOR_BGR2GRAY))  # face box only, as in the real loop
            tracker.update(frame)
            out = frame.copy()
            out[y1:y2, x1:x2] = swapped

        frame_ms[size] = median_ms(work, 15)
    status("Auto-tune: timing the models...")
    w, h = parse_size("1280x720")
    frame = cv2.resize(base, (w, h), interpolation=cv2.INTER_AREA)
    kps, box = face_geometry(w, h)
    x1, y1, x2, y2 = padded_box(box, w, h)
    crop, lk = frame[y1:y2, x1:x2], kps - [x1, y1]
    face = SimpleNamespace(kps=lk)
    swap_ms = median_ms(lambda: swapper.get(crop, face, source, paste_back=False), 10)
    near = frame[y1:y2, x1:x2]
    stop = threading.Event()

    def swap_flat_out():
        while not stop.is_set():
            swapper.get(crop, face, source, paste_back=False)

    thread = threading.Thread(target=swap_flat_out, daemon=True)
    thread.start()
    try:
        detect_ms = median_ms(lambda: detector.get(near), 10)
    finally:
        stop.set()
        thread.join(timeout=5)
    return {"swap_ms": swap_ms, "detect_ms": detect_ms, "frame_ms": frame_ms}


def camera_list():
    """[(DirectShow index, name)]. Hides our own output (OBS Virtual Camera) so it cannot be picked as the input."""
    try:
        from pygrabber.dshow_graph import FilterGraph
        names = FilterGraph().get_input_devices()
    except Exception:  # pygrabber missing or COM problem: fall back to plain numbers
        names = [f"Camera {i}" for i in range(5)]
    return [(i, n) for i, n in enumerate(names) if "virtual camera" not in n.lower()]


def download_update(dest=ROOT, url=ZIP_URL):
    """Fetch the latest repo zip and replace the top-level files that differ. Returns the changed file names.
    Folders (models, faces) and settings.json are not in the zip, so they are never touched."""
    data = urllib.request.urlopen(url, timeout=30).read()
    files = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            parts = info.filename.split("/")  # "Camera-Swap-main/app.py"; deeper paths and odd names are skipped
            if len(parts) == 2 and parts[1] and parts[1] not in (".", "..") and "\\" not in parts[1]:
                files[parts[1]] = z.read(info)
    if "app.py" not in files:
        raise ValueError("The download did not contain app.py. Nothing was changed.")
    changed = []
    for name, content in files.items():
        p = Path(dest) / name
        if not p.exists() or p.read_bytes() != content:
            p.write_bytes(content)
            changed.append(name)
    return changed


def is_newer(remote, local):
    """True if dotted version `remote` is higher than `local`. Anything unparseable counts as not newer."""
    try:
        return tuple(map(int, remote.strip().split("."))) > tuple(map(int, local.strip().split(".")))
    except ValueError:
        return False


def read_version():
    try:
        return VERSION_PATH.read_text().strip()
    except OSError:
        return "0"


VERSION = read_version()


def parse_size(s):
    w, h = s.split("x")
    return int(w), int(h)


def sharpen_region(img, bbox, amount):
    """Unsharp-mask the face box in place."""
    if amount <= 0:
        return
    h, w = img.shape[:2]
    x1, y1 = max(int(bbox[0]), 0), max(int(bbox[1]), 0)
    x2, y2 = min(int(bbox[2]), w), min(int(bbox[3]), h)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return
    roi = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1 + amount, cv2.GaussianBlur(roi, (0, 0), 2), -amount, 0)


def _face_mask(size=128):
    """Blend weight in the swap model's 128 px face space (eyes near y=52, mouth near y=92, centred on x=64).
    An oval instead of a square, so the smeared corners (hair, background) are never shown, and the forehead fades out
    because the hairline is different on everyone."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    edge = np.sqrt(((xx - 64) / 50) ** 2 + ((yy - 70) / 56) ** 2)  # 1.0 on the oval's rim
    oval = np.clip((1.0 - edge) / 0.3, 0, 1)  # solid inside, soft over the outer 30%
    forehead = np.clip((yy - 8) / 30, 0, 1)
    return cv2.GaussianBlur(oval * forehead, (0, 0), 3)


MASK128 = _face_mask()


def estimate_noise(gray):
    """Camera noise level (grey values) of an image region, by Immerkaer's method: the response of a filter that
    cancels smooth picture content, so texture barely counts."""
    if gray.shape[0] < 8 or gray.shape[1] < 8:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    resp = cv2.filter2D(gray.astype(np.float32), -1, kernel)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(resp).mean() / 6)


def paste_aligned(crop, fake, kps, grain=0.0):
    """Warp the model's 128 px face onto a copy of `crop` using the landmarks of THIS frame, with a soft edge.
    This lets an older swap result follow the face as it moves, so the swap can run slower than the video.
    Only the face's own footprint is warped and blended, not the whole crop.
    `grain` (grey values) is camera-like noise added to the pasted face: the model's face is smooth, the camera's is not."""
    h, w = crop.shape[:2]
    inv = cv2.invertAffineTransform(face_align.estimate_norm(kps, 128))
    corners = cv2.transform(np.array([[[0, 0], [128, 0], [128, 128], [0, 128]]], np.float32), inv)[0]
    x1, y1 = np.maximum(np.floor(corners.min(0)).astype(int), 0)
    x2, y2 = min(int(np.ceil(corners[:, 0].max())), w), min(int(np.ceil(corners[:, 1].max())), h)
    out = crop.copy()
    if x2 - x1 < 2 or y2 - y1 < 2:
        return out
    inv[:, 2] -= (x1, y1)  # aim the warp at the footprint's own corner
    size = (int(x2 - x1), int(y2 - y1))
    warped = cv2.warpAffine(fake, inv, size, flags=cv2.INTER_LINEAR)
    if grain > 0.3:
        noise = np.zeros(warped.shape[:2], np.int16)
        cv2.randn(noise, 0, grain)
        warped = np.clip(warped.astype(np.int16) + noise[:, :, None], 0, 255).astype(np.uint8)
    m = cv2.warpAffine(MASK128, inv, size, flags=cv2.INTER_LINEAR)
    out[y1:y2, x1:x2] = cv2.blendLinear(np.ascontiguousarray(out[y1:y2, x1:x2]), warped, 1 - m, m)
    return out


class LatestWorker:
    """Runs fn(*job) in a background thread on the newest submitted job only (older waiting jobs are dropped).
    `result` is the latest return value, or LatestWorker.UNSET before the first one."""

    UNSET = object()

    def __init__(self, fn):
        self.fn, self.result, self.error = fn, LatestWorker.UNSET, None
        self.job, self.cv, self.stopped = None, threading.Condition(), False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, *job):
        with self.cv:
            self.job = job
            self.cv.notify()

    def _loop(self):
        while True:
            with self.cv:
                while self.job is None and not self.stopped:
                    self.cv.wait()
                if self.stopped:
                    return
                job, self.job = self.job, None
            try:
                self.result = self.fn(*job)
            except Exception:  # surfaced to the engine loop, which raises it into the window
                self.error = traceback.format_exc()
                return

    def stop(self):
        with self.cv:
            self.stopped = True
            self.cv.notify()
        self.thread.join(timeout=2)


def padded_box(bbox, w, h, pad=0.6):
    """Face box grown by `pad` of its size on every side (room for the swap's blend and the enhancer's wider crop), clipped to the frame."""
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    return (max(int(bbox[0] - pad * bw), 0), max(int(bbox[1] - pad * bh), 0),
            min(int(bbox[2] + pad * bw), w), min(int(bbox[3] + pad * bh), h))


class KpsFilter:
    """One Euro filter on the 5 face landmarks: a steady face is smoothed hard (no jitter),
    a fast head move is smoothed almost not at all (no lag). Time-based, so uneven detection rates are fine."""

    def __init__(self, beta=6.0, d_cutoff=1.0):
        self.beta, self.d_cutoff, self.x = beta, d_cutoff, None

    def reset(self):
        self.x = None

    @staticmethod
    def _alpha(dt, cutoff):
        return 1.0 / (1.0 + 1.0 / (2 * np.pi * cutoff) / dt)

    def __call__(self, kps, face_w, t, min_cutoff=1.0):
        kps = np.asarray(kps, np.float32)
        if self.x is None:
            self.x, self.dx, self.t = kps.copy(), np.zeros_like(kps), t
            return kps
        dt = max(t - self.t, 1e-3)
        self.t = t
        a = self._alpha(dt, self.d_cutoff)  # speed is itself smoothed, so detector noise does not read as motion
        self.dx = a * (kps - self.x) / dt + (1 - a) * self.dx
        speed = float(np.linalg.norm(self.dx, axis=1).mean()) / max(face_w, 1.0)  # face widths per second
        a = self._alpha(dt, min_cutoff + self.beta * speed)
        self.x = a * kps + (1 - a) * self.x
        return self.x.copy()


class FaceTracker:
    """Follows the face from frame to frame with optical flow (many small image patches on the face, fitted with one
    rotation+scale+shift). The detector is noisy and, sharing the GPU with the swap model, answers only ~10-20 times a
    second; flow runs on the CPU every frame and is smooth. Detections only nudge it back, so drift cannot build up.
    Works on a ~640 px wide grey copy of the frame, so cost does not grow with resolution."""

    WIDTH = 640

    def __init__(self):
        self.reset()

    def reset(self):
        self.gray = self.pts = self.kps = self.box = None
        self.scale = 1.0

    @property
    def active(self):
        return self.gray is not None

    def _grey(self, frame):
        self.scale = frame.shape[1] / self.WIDTH
        small = cv2.resize(frame, (self.WIDTH, max(1, int(frame.shape[0] / self.scale))), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def _features(self, gray, box):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        mask = np.zeros(gray.shape, np.uint8)
        mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 255
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=60, qualityLevel=0.01, minDistance=4, mask=mask)
        return pts if pts is not None else np.empty((0, 1, 2), np.float32)

    def start(self, frame, kps, bbox):
        gray = self._grey(frame)
        box = np.asarray(bbox, np.float32) / self.scale
        w, h = box[2] - box[0], box[3] - box[1]
        inner = box + np.float32([0.1 * w, 0.1 * h, -0.1 * w, -0.1 * h])  # skip the edge: hair and background move differently
        self.gray, self.kps, self.box = gray, np.asarray(kps, np.float32) / self.scale, box
        self.pts = self._features(gray, inner)

    def update(self, frame):
        """Move the face to its place in `frame`. False (and reset) if the track is lost."""
        gray = self._grey(frame)
        if len(self.pts) < 8:
            self.reset()
            return False
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.pts, None, winSize=(15, 15), maxLevel=3,
                                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        ok = st.ravel() == 1
        if ok.sum() < 8:
            self.reset()
            return False
        m, inliers = cv2.estimateAffinePartial2D(self.pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if m is None or int(inliers.sum()) < 8:
            self.reset()
            return False
        self.kps = cv2.transform(self.kps.reshape(-1, 1, 2), m).reshape(-1, 2)
        corners = np.float32([[self.box[0], self.box[1]], [self.box[2], self.box[1]], [self.box[2], self.box[3]], [self.box[0], self.box[3]]])
        moved = cv2.transform(corners.reshape(-1, 1, 2), m).reshape(-1, 2)
        self.box = np.float32([*moved.min(0), *moved.max(0)])
        keep = ok.copy()
        keep[ok] = inliers.ravel() == 1
        self.pts, self.gray = nxt[keep], gray
        if len(self.pts) < 25:  # patches get lost over time: look for fresh ones on the face
            fresh = self._features(gray, self.box + np.float32([0.1, 0.1, -0.1, -0.1]) * np.float32([*(self.box[2:] - self.box[:2])] * 2))
            if len(fresh):
                self.pts = np.concatenate([self.pts, fresh])[:80]
        return True

    def correct(self, kps, bbox, weight):
        """Nudge toward a detection by `weight` (0..1)."""
        self.kps += weight * (np.asarray(kps, np.float32) / self.scale - self.kps)
        self.box += weight * (np.asarray(bbox, np.float32) / self.scale - self.box)

    def error(self, kps):
        """Mean distance between the tracked landmarks and `kps`, in full-frame pixels."""
        return float(np.linalg.norm(self.kps * self.scale - np.asarray(kps, np.float32), axis=1).mean())

    def output(self):
        return self.kps * self.scale, self.box * self.scale


def stability_to_cutoff(stability):
    """0 = light smoothing (4 Hz), 1 = heavy (0.6 Hz)."""
    return 4.0 * 0.15 ** min(max(stability, 0.0), 1.0)


def color_match(swapped, orig, bbox, strength, state=None):
    """Shift the swapped face's LAB mean/std toward the original face's, in place, only where the swap changed pixels."""
    h, w = swapped.shape[:2]
    x1, y1 = max(int(bbox[0]), 0), max(int(bbox[1]), 0)
    x2, y2 = min(int(bbox[2]), w), min(int(bbox[3]), h)
    if strength <= 0 or x2 - x1 < 16 or y2 - y1 < 16:
        return
    s, o = swapped[y1:y2, x1:x2], orig[y1:y2, x1:x2]  # s is a view: editing it edits `swapped`
    # A colour shift is smooth, so work it out on a ~64 px copy and upscale only the shift.
    k = max(1, min(s.shape[:2]) // 64)
    ss, oo = (cv2.resize(s, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA),
              cv2.resize(o, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)) if k > 1 else (s, o)
    mask = (np.abs(ss.astype(np.int16) - oo).max(axis=2) > 8).astype(np.float32)
    inside = mask > 0.5
    if inside.sum() < max(20, 100 // (k * k)):
        return
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, 5 / k))[:, :, None] * min(strength, 1.0)
    s_lab = cv2.cvtColor(ss, cv2.COLOR_BGR2LAB).astype(np.float32)
    o_lab = cv2.cvtColor(oo, cv2.COLOR_BGR2LAB).astype(np.float32)
    inside_u8 = inside.astype(np.uint8)
    (mu_s, sd_s), (mu_o, sd_o) = ((a.ravel(), b.ravel() + 1e-3) for a, b in
                                  (cv2.meanStdDev(s_lab, mask=inside_u8), cv2.meanStdDev(o_lab, mask=inside_u8)))
    if state is not None:  # average the stats over time: recomputed from scratch each frame they make brightness pump
        cur = np.stack([mu_s, sd_s, mu_o, sd_o])
        if "stats" in state:
            # ...but a real lighting change (lamp on, a cloud passes) must be followed fast: when the live brightness
            # jumps, follow quickly for the next few frames, then go back to slow averaging
            # (two frames in a row, so one odd frame does not count as a lighting change)
            jump = abs(cur[2][0] - state["stats"][2][0]) > 10
            state["jumps"] = state.get("jumps", 0) + 1 if jump else 0
            if state["jumps"] >= 2:
                state["boost"] = 6
            boost = state.get("boost", 0)
            state["boost"] = max(boost - 1, 0)
            alpha = 0.55 if boost > 0 or state["boost"] > 0 else 0.15
            cur = alpha * cur + (1 - alpha) * state["stats"]
        state["stats"] = cur
        mu_s, sd_s, mu_o, sd_o = cur
    fixed = (s_lab - mu_s) * np.clip(sd_o / sd_s, 0.7, 1.4) + mu_o
    fixed = cv2.cvtColor(np.clip(fixed, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    delta = (fixed.astype(np.float32) - ss) * mask
    if k > 1:
        delta = cv2.resize(delta, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_LINEAR)
    s[:] = np.clip(s + delta, 0, 255).astype(np.uint8)


def _enh_mask():
    m = np.zeros((512, 512), np.float32)
    m[48:-48, 48:-48] = 1
    return cv2.GaussianBlur(m, (0, 0), 20)


ENH_MASK = _enh_mask()


def enhance_aligned(session, img, kps):
    """GFPGAN on the face aligned to the FFHQ template: the 512x512 BGR result, or None if the landmarks cannot be aligned.
    This is the slow part, so in smooth mode it runs in a background thread."""
    m = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), FFHQ_512, method=cv2.LMEDS)[0]
    if m is None:
        return None
    crop = cv2.warpAffine(img, m, (512, 512), flags=cv2.INTER_LINEAR)
    blob = ((crop[:, :, ::-1].astype(np.float32) / 255 - 0.5) / 0.5).transpose(2, 0, 1)[None]
    out = session.run(None, {session.get_inputs()[0].name: blob})[0][0]
    return ((np.clip(out.transpose(1, 2, 0), -1, 1) * 0.5 + 0.5)[:, :, ::-1] * 255).astype(np.uint8)


def paste_enhanced(img, enhanced, kps, strength):
    """Place an enhanced aligned face onto img (in place, soft edges) using the CURRENT landmarks, so a result from a
    few frames ago still follows the face. Only the face's footprint is touched."""
    m = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), FFHQ_512, method=cv2.LMEDS)[0]
    if m is None or strength <= 0:
        return
    h, w = img.shape[:2]
    inv = cv2.invertAffineTransform(m)
    corners = cv2.transform(np.array([[[0, 0], [512, 0], [512, 512], [0, 512]]], np.float32), inv)[0]
    x1, y1 = np.maximum(np.floor(corners.min(0)).astype(int), 0)
    x2, y2 = min(int(np.ceil(corners[:, 0].max())), w), min(int(np.ceil(corners[:, 1].max())), h)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    inv[:, 2] -= (x1, y1)
    size = (int(x2 - x1), int(y2 - y1))
    warped = cv2.warpAffine(enhanced, inv, size, flags=cv2.INTER_LINEAR)
    alpha = cv2.warpAffine(ENH_MASK, inv, size, flags=cv2.INTER_LINEAR) * min(strength, 1.0)
    img[y1:y2, x1:x2] = cv2.blendLinear(np.ascontiguousarray(img[y1:y2, x1:x2]), warped, 1 - alpha, alpha)


def enhance_face(session, img, kps, strength):
    """Run GFPGAN on the aligned face and blend it back into img right away (in place). Used when smooth mode is off."""
    enhanced = enhance_aligned(session, img, kps)
    if enhanced is not None:
        paste_enhanced(img, enhanced, kps, strength)


def occlusion_alpha(crop, kps, state=None):
    """Where something is in front of the face: 1 = show the swapped face, 0 = keep the live picture there.
    Learns this face's skin colour from cheeks, forehead and nose bridge, and treats pixels that are far from it
    (a mug, a phone, glasses frames, hair) as in front. Eyes, brows, lips and nostrils differ from skin on their own, so
    they are never flagged (which also means something covering exactly them is not handled). Limits: a hand is
    skin-coloured and is NOT detected; shadows and stubble can be flagged, which shows a patch of the real face, so this
    is off by default. Works on a ~96 px copy."""
    h, w = crop.shape[:2]
    keep = np.ones((h, w), np.float32)
    k = max(1, min(h, w) // 96)
    small = cv2.resize(crop, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) if k > 1 else crop
    sh, sw = small.shape[:2]
    e0, e1, nose, m0, m1 = np.asarray(kps, np.float32) / k
    d = float(np.linalg.norm(e1 - e0))
    if d < 8:
        return keep
    ycc = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    yy, xx = np.mgrid[0:sh, 0:sw]
    sample = np.zeros((sh, sw), bool)
    for c in ((e0 + m0) / 2 + [-0.12 * d, 0], (e1 + m1) / 2 + [0.12 * d, 0], (e0 + e1) / 2 + [0, -0.55 * d], nose + [0, -0.25 * d]):
        sample |= (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= (0.17 * d) ** 2
    px = ycc[sample]
    if len(px) < 20:
        return keep
    mean, cov = px.mean(0), np.cov(px.T) + np.eye(3) * 4.0  # the extra term: a flat patch must not make everything an outlier
    diff = ycc - mean
    dist2 = np.einsum("...i,ij,...j->...", diff, np.linalg.inv(cov), diff)
    protect = np.zeros((sh, sw), np.float32)
    for c in (e0, e1):
        cv2.ellipse(protect, (int(c[0]), int(c[1])), (int(0.42 * d) + 1, int(0.30 * d) + 1), 0, 0, 360, 1.0, -1)
    mouth = (m0 + m1) / 2
    cv2.ellipse(protect, (int(mouth[0]), int(mouth[1])), (int(0.62 * d) + 1, int(0.32 * d) + 1), 0, 0, 360, 1.0, -1)
    cv2.circle(protect, (int(nose[0]), int(nose[1] + 0.1 * d)), int(0.2 * d) + 1, 1.0, -1)
    occ = ((dist2 > 20.0) & (protect < 0.5)).astype(np.float32)  # eyes, lips and nostrils are never flagged
    occ = cv2.GaussianBlur(cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), (0, 0), 1.5)  # speckle is not an object
    if state is not None:  # steady, no flicker: average with the previous result (resized if the crop size changed)
        prev = state.get("occ")
        if prev is not None:
            occ = 0.5 * occ + 0.5 * cv2.resize(prev, (sw, sh))
        state["occ"] = occ
    alpha = 1 - np.clip(occ * 1.5, 0, 1)
    return cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR) if k > 1 else alpha


def debug_info(cfg, status, error):
    """Plain-text report a tester can paste. Leaves out the face folder name and the home folder path."""
    import platform
    import subprocess
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip() or "none reported"
    except (OSError, subprocess.SubprocessError):
        gpu = "nvidia-smi not found"
    shown = {k: v for k, v in cfg.items() if k != "face"}
    return "\n".join([
        f"Windows: {platform.platform()}",
        f"Python: {platform.python_version()}",
        f"GPU: {gpu}",
        f"onnxruntime {onnxruntime.__version__}: {onnxruntime.get_available_providers()}",
        f"OpenCV {cv2.__version__}, pyvirtualcam {pyvirtualcam.__version__}",
        f"Swap model present: {SWAPPER_PATH.exists()}, enhancer model present: {ENHANCER_PATH.exists()}",
        f"Settings: {json.dumps(shown)}",
        f"Last status: {status or '-'}",
        f"Last error: {(error or '-').replace(str(Path.home()), '~')}",  # tracebacks hold the Windows user name
    ])


# ---------- Face Set ----------
def photo_signature(folder):
    """Name+size+mtime of every photo; a changed folder needs a fresh Consent Tick."""
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in PHOTO_EXT)
    return {p.name: [p.stat().st_size, int(p.stat().st_mtime)] for p in files[:MAX_PHOTOS]}


def has_consent(folder):
    f = folder / ".consent.json"
    return f.exists() and json.loads(f.read_text()) == photo_signature(folder)


def save_consent(folder):
    (folder / ".consent.json").write_text(json.dumps(photo_signature(folder)))


def mean_identity(embeddings):
    """Average identity vectors of the Face Set photos into one unit vector."""
    m = np.mean([e / np.linalg.norm(e) for e in embeddings], axis=0)
    return m / np.linalg.norm(m)


def load_face_set(folder, analyser):
    """Return (source Face, list of rejection messages). Source is None if no photo usable."""
    embeddings, problems, seen = [], [], 0
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in PHOTO_EXT:
            continue
        seen += 1
        if seen > MAX_PHOTOS:
            problems.append(f"{p.name}: over the {MAX_PHOTOS} photo limit, ignored")
            continue
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        faces = analyser.get(img) if img is not None else []
        if img is None:
            problems.append(f"{p.name}: cannot read file")
        elif len(faces) != 1:
            problems.append(f"{p.name}: needs exactly one face, found {len(faces)}")
        else:
            if cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 20:
                problems.append(f"{p.name}: blurry, used anyway (a sharper photo gives a better likeness)")
            embeddings.append(faces[0].embedding)
    if not embeddings:
        return None, problems
    return Face(embedding=mean_identity(embeddings)), problems


# ---------- Engine ----------
class Pacer:
    """Hands out evenly spaced frame slots. Uneven delivery (10 ms, then 30 ms, then 12 ms...) looks like jitter
    even when the average fps is fine, so each frame waits for its slot. If we fall behind we re-anchor
    instead of sending a burst of frames to catch up."""

    def __init__(self, fps, now=time.perf_counter, sleep=time.sleep):
        self.period, self.now, self.sleep = 1.0 / fps, now, sleep
        self.next, self.late = now(), 0

    def wait(self):
        """Block until the next slot. Returns True if we were already late for it."""
        remaining = self.next - self.now()
        if remaining > 0:
            if remaining > 0.003:
                self.sleep(remaining - 0.003)  # sleeping is imprecise: sleep most of it, then spin the last few ms
            while self.now() < self.next:
                pass
        late = remaining < -0.1 * self.period  # missing the slot by a hair does not count
        self.late += late
        self.next += self.period
        if self.next < self.now():  # more than a whole slot behind: restart the rhythm from here instead of bursting
            self.next = self.now() + self.period
        return late


class LatestFrame:
    """Reads the camera in its own thread so processing always gets the newest frame, never a stale queued one."""

    def __init__(self, cap):
        self.cap, self.frame = cap, None
        self.lock, self.new, self.stopped = threading.Lock(), threading.Event(), False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self.stopped:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self.lock:
                self.frame = f
            self.new.set()

    def get(self, timeout=1.0):
        """Newest frame, waiting for one if it was already handed out; None on timeout."""
        if not self.new.wait(timeout):
            return None
        with self.lock:
            self.new.clear()
            return self.frame

    def stop(self):
        self.stopped = True
        self.thread.join(timeout=1)


class Engine:
    def __init__(self, cam_index, source, status, cfg):
        self.cam_index, self.source, self.status = cam_index, source, status
        self.cfg = cfg  # shared with the UI: grace, lost_face, preview apply live
        self.swap_on, self.raw_on = True, False
        self.preview_frame, self.output_frame, self.kps_filter = None, None, KpsFilter()
        self.cm_state = {}  # colour-match stats averaged over time
        self.mode_note = ""  # set when the camera cannot do the wanted size/fps
        self.tracker, self.last_info = FaceTracker(), None  # per-frame optical-flow tracking between detections
        self.last_bbox, self.since_full = None, 0
        self.stop = threading.Event()
        # detection only: the swapper needs just the landmarks
        self.detector = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=PROVIDERS)
        self.detector.prepare(ctx_id=0, det_size=(cfg["det_size"], cfg["det_size"]))
        self.swapper = get_model(str(SWAPPER_PATH), providers=PROVIDERS)
        self.enhancer = (onnxruntime.InferenceSession(str(ENHANCER_PATH), providers=PROVIDERS)
                         if ENHANCER_PATH.exists() else None)

    def try_open_cam(self, size_i, fps=None):
        """OBS Virtual Camera if wanted and installed, else None (no error: the output window still works)."""
        if not self.cfg["use_obs"]:
            return None
        try:
            return pyvirtualcam.Camera(*parse_size(SIZES[size_i]), fps or self.cfg["fps"], fmt=pyvirtualcam.PixelFormat.BGR, backend="obs")
        except RuntimeError:
            return None

    def run(self):
        cap = cv2.VideoCapture(self.cam_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.status(f"Cannot open camera {self.cam_index}")
            return
        want = self.cfg["size"] if self.cfg["size"] in SIZES else SIZES[0]
        caps = (self.cfg["camera_caps"] or {}).get(str(self.cam_index))  # from "Probe camera"; absent = never probed
        use_size, fps = extras.best_mode(caps, want, self.cfg["fps"]) if caps else (want, self.cfg["fps"])
        self.mode_note = "" if (use_size, fps) == (want, self.cfg["fps"]) else f"  (camera cannot do {want} at {self.cfg['fps']} fps)"
        size_i = SIZES.index(use_size)
        w, h = parse_size(SIZES[size_i])
        # MJPG: DirectShow's default (YUY2) caps most webcams at low fps above 720p
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # newest frame only, less lag
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, 60 if fps > 30 else 30)  # cameras rarely offer 24; we pace the output ourselves
        cam = self.try_open_cam(size_i, fps)  # optional: the output window works without it
        last_good, last_good_t, ticks, ms, last_status = None, 0.0, [], 0.0, 0.0
        reader = LatestFrame(cap)
        # Background workers for smooth mode (idle otherwise, so the setting can change live): the swap model
        # and the face detector each run at their own speed on the newest frame, off the video loop.
        self.swap_worker = LatestWorker(lambda img, kps, source: self.swapper.get(
            img, SimpleNamespace(kps=kps), source, paste_back=False)[0])
        self.det_worker = LatestWorker(self.find_face)
        self.enh_worker = (LatestWorker(lambda img, kps: enhance_aligned(self.enhancer, img, kps))
                           if self.enhancer else None)  # only when the GFPGAN file is present
        pacer = Pacer(fps)
        try:
            while not self.stop.is_set():
                pacer.wait()  # even frame spacing: the newest camera frame is taken at each slot
                frame = reader.get()
                if frame is None:
                    continue
                for worker, what in ((self.swap_worker, "Swap model"), (self.det_worker, "Face detector"), (self.enh_worker, "Face enhancer")):
                    if worker and worker.error:
                        raise RuntimeError(f"{what} failed:\n" + worker.error)
                t0 = time.perf_counter()
                if self.cfg["mirror"]:
                    frame = cv2.flip(frame, 1)
                w, h = parse_size(SIZES[size_i])
                if frame.shape[1] != w:  # camera ignored the requested size
                    frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                out, swapped = self.process(frame, last_good, last_good_t)
                if swapped is not None:
                    last_good, last_good_t = swapped, time.time()
                if cam:
                    cam.send(out)
                self.output_frame = out
                self.preview_frame = out if self.cfg["preview"] else None
                ms = 0.9 * ms + 0.1 * (time.perf_counter() - t0) * 1000 if ms else (time.perf_counter() - t0) * 1000
                ticks = (ticks + [time.time()])[-30:]
                measured = (len(ticks) - 1) / (ticks[-1] - ticks[0]) if len(ticks) > 1 else float(fps)
                if time.time() - last_status > 0.25:  # updating a label 60 times a second only wastes time
                    last_status = time.time()
                    mode = "RAW" if self.raw_on else "swap" if self.swap_on else "BLACK"
                    note = "  (enhancer on but models/GFPGANv1.4.onnx is missing)" if self.cfg["enhance"] and not self.enhancer else ""
                    note += "" if cam else "  [output window only]"
                    budget = 1000 / fps
                    self.status(f"{mode}  {measured:.0f} fps  {ms:.0f} of {budget:.0f} ms/frame  {pacer.late} late  {w}x{h}{note}{self.mode_note}")
                if self.cfg["auto_downscale"] and len(ticks) == 30 and measured < MIN_FPS and size_i + 1 < len(SIZES):
                    size_i += 1
                    if cam:
                        cam.close()
                    cam = self.try_open_cam(size_i, fps)
                    ticks = []
        finally:
            self.preview_frame = self.output_frame = None
            self.swap_worker.stop()
            self.det_worker.stop()
            if self.enh_worker:
                self.enh_worker.stop()
            reader.stop()
            cap.release()
            if cam:
                cam.close()

    def _detect_near(self, frame, bbox):
        """Detect inside a crop around bbox; results are in frame coordinates."""
        x1, y1, x2, y2 = padded_box(bbox, frame.shape[1], frame.shape[0], pad=1.0)
        faces = self.detector.get(frame[y1:y2, x1:x2])
        for f in faces:
            f.bbox = f.bbox + [x1, y1, x1, y1]
            f.kps = f.kps + [x1, y1]
        return faces

    def detect(self, frame):
        """Faces in frame coordinates. Near the last face: the detector sees the face bigger, so landmarks are more exact.
        Landmarks always come from such a crop, even right after a full-frame look, because crop and full-frame
        landmarks differ by a few pixels and mixing them makes the face jump."""
        if not self.cfg["track_face"]:
            return self.detector.get(frame)
        if self.last_bbox is not None and self.since_full < FULL_CHECK_EVERY:
            faces = self._detect_near(frame, self.last_bbox)
            if faces:
                self.since_full += 1
                return faces
        self.since_full = 0  # lost it, or time for a full look (another or bigger face may have appeared)
        full = self.detector.get(frame)
        if not full:
            return full
        biggest = max(full, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return self._detect_near(frame, biggest.bbox) or full

    def average_samples(self, frame, kps, bbox):
        """Detector noise is random per run. Detecting again on slightly shifted crops (a different sampling grid each
        time) and averaging cuts that noise at the source. Spends spare time per frame on steadiness."""
        bw = float(bbox[2] - bbox[0])
        ks, bs = [kps], [bbox]
        center = (bbox[:2] + bbox[2:]) / 2
        for sx, sy in ((0.07, 0.04), (-0.07, -0.04))[: self.cfg["detect_samples"] - 1]:
            faces = self._detect_near(frame, bbox + np.float32([sx * bw, sy * bw] * 2))
            if not faces:
                continue
            f = min(faces, key=lambda f: np.linalg.norm((np.asarray(f.bbox[:2]) + np.asarray(f.bbox[2:])) / 2 - center))
            if np.linalg.norm((np.asarray(f.bbox[:2]) + np.asarray(f.bbox[2:])) / 2 - center) < 0.3 * bw:  # the same face
                ks.append(np.asarray(f.kps, np.float32))
                bs.append(np.asarray(f.bbox, np.float32))
        return np.mean(ks, axis=0), np.mean(bs, axis=0)

    def find_face(self, frame):
        """(smoothed landmarks, face box) of the biggest face, or None. Keeps the tracking state; may run in a worker thread."""
        faces = self.detect(frame)
        if not faces:
            self.kps_filter.reset()  # face lost: do not smooth toward, or search around, an old position
            self.cm_state.clear()
            self.last_bbox = None
            return None
        biggest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        bbox = np.asarray(biggest.bbox, np.float32)
        kps = np.asarray(biggest.kps, np.float32)
        if self.cfg["track_face"] and self.cfg["detect_samples"] > 1:
            kps, bbox = self.average_samples(frame, kps, bbox)
        self.last_bbox = bbox
        if self.cfg["stabilize"]:
            kps = self.kps_filter(kps, bbox[2] - bbox[0], time.perf_counter(), stability_to_cutoff(self.cfg["stability"]))
        return kps, bbox

    def track_info(self, frame, info):
        """Smooth-mode landmarks for THIS frame: optical-flow tracking, gently corrected by each new detection."""
        if info is None:
            self.tracker.reset()
            self.last_info = None
            return None
        kps_d, box_d = info
        if not self.tracker.active or not self.tracker.update(frame):
            self.tracker.start(frame, kps_d, box_d)  # first frame of a face, or the track was lost
        elif info is not self.last_info:  # a new detection arrived
            if self.tracker.error(kps_d) > 0.2 * (box_d[2] - box_d[0]):  # far off: trust the detector
                self.tracker.start(frame, kps_d, box_d)
            else:
                self.tracker.correct(kps_d, box_d, 0.12)
        self.last_info = info
        return self.tracker.output()

    def grain_for(self, crop, bbox):
        """Noise level to add to the pasted face: the live face's own camera noise, averaged over time, times the setting."""
        amount = self.cfg["grain_match"]
        if amount <= 0:
            return 0.0
        h, w = crop.shape[:2]
        x1, y1, x2, y2 = max(int(bbox[0]), 0), max(int(bbox[1]), 0), min(int(bbox[2]), w), min(int(bbox[3]), h)
        sigma = estimate_noise(cv2.cvtColor(crop[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)) if x2 > x1 and y2 > y1 else 0.0
        prev = self.cm_state.get("sigma")
        sigma = sigma if prev is None else 0.1 * sigma + 0.9 * prev  # steady: noise level should not flicker
        self.cm_state["sigma"] = sigma
        return min(sigma, 6.0) * amount

    def process(self, frame, last_good, last_good_t):
        """Return (frame to send, swapped frame to remember or None)."""
        if self.raw_on:
            return frame, None
        if not self.swap_on:
            return np.zeros_like(frame), None
        smooth = self.cfg["smooth_mode"]
        if smooth:
            self.det_worker.submit(frame)  # detection runs in the background; use the newest answer it has
            info = self.det_worker.result
            if info is LatestWorker.UNSET:  # nothing detected yet: never show the live face meanwhile
                return np.zeros_like(frame), None
            if self.cfg["track_motion"]:
                info = self.track_info(frame, info)
        else:
            info = self.find_face(frame)
        if info is not None:
            kps, face_box = info
            # Work on a crop around the face: the swapper's paste-back warps and blends whole images,
            # so its cost scales with image size. On the crop it scales with face size.
            x1, y1, x2, y2 = padded_box(face_box, frame.shape[1], frame.shape[0])
            crop = frame[y1:y2, x1:x2]
            local = Face(kps=kps - [x1, y1])
            bbox = face_box - [x1, y1, x1, y1]
            if smooth:
                # the model runs in the background at its own speed; every video frame still gets the face
                # placed with fresh landmarks, so motion stays at full frame rate
                self.swap_worker.submit(crop, local.kps, self.source)
                if self.swap_worker.result is LatestWorker.UNSET:  # model has not answered yet: stay black
                    return np.zeros_like(frame), None
                swapped = paste_aligned(crop, self.swap_worker.result, local.kps, self.grain_for(crop, bbox))
            else:
                swapped = self.swapper.get(crop, local, self.source, paste_back=True)
            if self.cfg["color_match"] > 0:
                color_match(swapped, crop, bbox, self.cfg["color_match"], self.cm_state)  # crop is a view of the untouched camera frame
            if self.cfg["enhance"] and self.enhancer:
                if smooth:
                    # GFPGAN is slow: it runs behind on the newest face, and its aligned result is re-placed with this
                    # frame's landmarks. Until the first result arrives, plain sharpening fills in.
                    self.enh_worker.submit(swapped.copy(), local.kps)
                    enhanced = self.enh_worker.result
                    if enhanced is LatestWorker.UNSET or enhanced is None:
                        sharpen_region(swapped, bbox, self.cfg["sharpen"])
                    else:
                        paste_enhanced(swapped, enhanced, local.kps, self.cfg["enhance_strength"])
                else:
                    enhance_face(self.enhancer, swapped, local.kps, self.cfg["enhance_strength"])
            else:
                sharpen_region(swapped, bbox, self.cfg["sharpen"])
            if self.cfg["occlusion"]:  # last: put things that are in front of the face back in front
                alpha = occlusion_alpha(crop, local.kps, self.cm_state)
                swapped = cv2.blendLinear(swapped, np.ascontiguousarray(crop), alpha, 1 - alpha)
            out = frame.copy()  # the camera frame may be handed out twice, so never edit it in place
            out[y1:y2, x1:x2] = swapped
            return out, out
        if last_good is not None and time.time() - last_good_t < self.cfg["grace_seconds"]:
            return last_good, None
        return (np.zeros_like(frame) if self.cfg["lost_face"] == "black" else frame), None

    def toggle_swap(self):
        self.swap_on, self.raw_on = not self.swap_on, False

    def toggle_raw(self):
        self.raw_on = not self.raw_on


# ---------- UI ----------
class App:
    PREVIEW_W = 400

    def __init__(self):
        FACES_DIR.mkdir(exist_ok=True)
        self.cfg = load_settings()
        self.engine = None
        self.last_status = self.last_error = ""
        self.recog, self.switching = None, False
        self.out_win = self.out_label = self.out_photo = self.out_size = None
        self.last_out = self.last_prev = None
        self.hotkeys = []
        self.root = tk.Tk()
        self.root.title("Face Swap Filter")
        self.root.resizable(False, False)
        self.palette = extras.apply_theme(self.root, self.cfg["theme"], self.cfg["large_text"])
        self.faces_win = self.faces_tree = None
        self.thumbs = []
        tabs = ttk.Notebook(self.root)
        tabs.pack(fill="both", expand=True, padx=8, pady=8)
        main, sets = ttk.Frame(tabs, padding=8), ttk.Frame(tabs, padding=8)
        tabs.add(main, text="Main")
        tabs.add(sets, text="Settings")
        self.build_main(main)
        self.build_settings(sets)
        self.bind_hotkeys()
        self.tray = None
        self.setup_tray()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        if self.tray and self.cfg["start_minimized"]:
            self.root.withdraw()
        self.tick_preview()
        if self.cfg["check_updates"]:
            threading.Thread(target=self.check_update, daemon=True).start()
        if self.cfg["auto_start"]:
            self.root.after(800, self.auto_start)
        if not self.cfg["setup_done"]:
            self.root.after(600, self.first_run)

    def restyle(self):
        """Apply the theme and text size from the settings, live."""
        self.palette = extras.apply_theme(self.root, self.cfg["theme"], self.cfg["large_text"])
        if self.faces_win and self.faces_win.winfo_exists():
            self.faces_win.configure(bg=self.palette["bg"])

    def show_text(self, title, text):
        """A small read-only window for longer messages."""
        win = tk.Toplevel(self.root)
        win.title(title)
        win.configure(bg=self.palette["bg"])
        box = tk.Text(win, width=78, height=min(22, text.count("\n") + 2), wrap="word", bg=self.palette["field"],
                      fg=self.palette["fg"], relief="flat", padx=10, pady=8, font=("Consolas", 10))
        box.insert("1.0", text)
        box.config(state="disabled")
        box.pack(padx=8, pady=8)
        ttk.Button(win, text="Close", command=win.destroy).pack(pady=(0, 8))
        return win

    # --- System check and first run
    def show_system_check(self):
        items = extras.system_check(
            {"swapper": SWAPPER_PATH, "enhancer": ENHANCER_PATH, "detector": Path.home() / ".insightface" / "models" / "buffalo_l"},
            onnxruntime.get_available_providers(), [n for _, n in self.cams], has_obs(), FACES_DIR)
        self.show_text("System check", extras.format_check(items))

    def first_run(self):
        self.show_system_check()  # only once: what is ready, what is missing, how to fix it
        self.cfg["setup_done"] = True
        self.persist()

    # --- Camera probe and auto-tune (both take a few seconds, so they run in a thread)
    def probe_camera(self):
        if self.engine:
            self.msg.set("Stop the swap first: the camera is in use.")
            return
        idx = self.cams[self.cam.current()][0]
        self.msg.set("Probing the camera (about 10 seconds)...")
        threading.Thread(target=self._probe_camera, args=(idx,), daemon=True).start()

    def _probe_camera(self, idx):
        try:
            caps = extras.probe_camera(lambda: cv2.VideoCapture(idx, cv2.CAP_DSHOW))
        except Exception as e:
            self.last_error = traceback.format_exc()
            self.set_status(f"Camera probe failed: {e}")
            return

        def done():
            self.cfg["camera_caps"][str(idx)] = caps
            self.persist()
            if not caps:
                self.show_text("Camera probe", "The camera did not deliver any picture. Is another app using it?")
                return
            lines = [f"{size:>10}  ->  {fps:g} fps" for size, fps in caps.items()]
            size, fps = extras.best_mode(caps, self.cfg["size"], self.cfg["fps"])
            lines.append("")
            lines.append(f"Your settings ask for {self.cfg['size']} at {self.cfg['fps']} fps." if (size, fps) == (self.cfg["size"], self.cfg["fps"])
                         else f"Your settings ask for {self.cfg['size']} at {self.cfg['fps']} fps; this camera cannot, so the app will use {size} at {fps} fps.")
            self.msg.set("Camera probe done.")
            self.show_text("Camera probe", "What this camera really delivers:\n\n" + "\n".join(lines))

        self.root.after(0, done)

    def auto_tune(self):
        if self.engine:
            self.msg.set("Stop the swap first, then run auto-tune.")
            return
        self.msg.set("Auto-tune running (about 10 seconds)...")
        threading.Thread(target=self._auto_tune, daemon=True).start()

    def _auto_tune(self):
        try:
            m = measure_pipeline(self.cfg, self.set_status)
            m["camera_caps"] = self.cfg["camera_caps"].get(str(self.cfg["camera"]), {})
            picked = extras.pick_settings(m)
        except Exception as e:
            self.last_error = traceback.format_exc()
            self.set_status(f"Auto-tune failed: {e}")
            return

        def ask():
            self.msg.set("Auto-tune finished.")
            if messagebox.askyesno("Auto-tune", extras.explain_tuning(m, picked) + "\n\nApply these settings?"):
                self.cfg.update(picked)
                self.sync_vars()
                self.persist()
                self.msg.set("Auto-tune settings applied. They take effect on the next Start.")

        self.root.after(0, ask)

    # --- Faces screen
    def open_faces(self):
        if self.faces_win and self.faces_win.winfo_exists():
            self.faces_win.lift()
            return
        win = self.faces_win = tk.Toplevel(self.root)
        win.title("Faces")
        win.configure(bg=self.palette["bg"])
        win.geometry("640x480")
        self.faces_tree = tree = ttk.Treeview(win, columns=("photos", "consent"), style="Faces.Treeview", selectmode="browse")
        tree.heading("#0", text="Face")
        tree.heading("photos", text="Photos")
        tree.heading("consent", text="Consent")
        tree.column("#0", width=280)
        tree.column("photos", width=80, anchor="center")
        tree.column("consent", width=190, anchor="center")
        tree.pack(fill="both", expand=True, padx=8, pady=8)
        bar = ttk.Frame(win)
        bar.pack(fill="x", padx=8)
        for text, command in (("New face", self.face_new), ("Add photos", self.face_add), ("Take photo", self.face_camera),
                              ("Rename", self.face_rename), ("Delete", self.face_delete)):
            ttk.Button(bar, text=text, command=command).pack(side="left", expand=True, fill="x", padx=2)
        bar2 = ttk.Frame(win)
        bar2.pack(fill="x", padx=8, pady=(4, 0))
        ttk.Button(bar2, text="Use this face", command=self.face_use).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(bar2, text="Open folder", command=lambda: os.startfile(FACES_DIR)).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Label(win, style="Muted.TLabel", wraplength=600, text=(
            f"1 to {MAX_PHOTOS} clear photos per face, front-on plus a few angles. Only use faces of people who agreed: "
            "you are asked to confirm once, the first time a face is started, and again if its photos change.")).pack(padx=8, pady=8)
        self.refresh_faces_screen()

    def _thumbnail(self, path, size=72):
        try:
            img = Image.open(path).convert("RGB")
            img.thumbnail((size, size))
        except Exception:  # unreadable or no photo yet: a grey square
            img = Image.new("RGB", (size, size), (70, 70, 78))
        return ImageTk.PhotoImage(img)

    def refresh_faces_screen(self):
        self.refresh_faces()  # the Main tab's drop-down
        if not (self.faces_win and self.faces_win.winfo_exists()):
            return
        self.faces_tree.delete(*self.faces_tree.get_children())
        self.thumbs = []
        for face in extras.list_faces(FACES_DIR, has_consent):
            self.thumbs.append(self._thumbnail(face["first"]))
            self.faces_tree.insert("", "end", iid=face["name"], text="   " + face["name"], image=self.thumbs[-1],
                                   values=(face["photos"], "given" if face["consent"] else "asked on first Start"))

    def _selected_face(self):
        sel = self.faces_tree.selection() if self.faces_tree else ()
        if not sel:
            messagebox.showinfo("Faces", "Pick a face in the list first.", parent=self.faces_win)
            return None
        return sel[0]

    def face_new(self):
        name = simpledialog.askstring("New face", "Name for the new face:", parent=self.faces_win)
        if name:
            try:
                extras.create_face(FACES_DIR, name)
            except ValueError as e:
                messagebox.showerror("Faces", str(e), parent=self.faces_win)
            self.refresh_faces_screen()

    def face_add(self):
        name = self._selected_face()
        if not name:
            return
        paths = filedialog.askopenfilenames(parent=self.faces_win, title=f"Photos for {name}",
                                            filetypes=[("Photos", "*.jpg *.jpeg *.png *.webp")])
        if paths:
            added, notes = extras.add_photos(FACES_DIR / name, paths, MAX_PHOTOS)
            messagebox.showinfo("Faces", f"Added {len(added)} photo(s)." + ("\n\n" + "\n".join(notes) if notes else ""), parent=self.faces_win)
            self.refresh_faces_screen()

    def face_rename(self):
        old = self._selected_face()
        new = old and simpledialog.askstring("Rename", f"New name for '{old}':", initialvalue=old, parent=self.faces_win)
        if not new or new == old:
            return
        try:
            extras.rename_face(FACES_DIR, old, new)
        except ValueError as e:
            messagebox.showerror("Faces", str(e), parent=self.faces_win)
            return
        if old in self.cfg["presets"]:
            self.cfg["presets"][new.strip()] = self.cfg["presets"].pop(old)
        if self.cfg["face"] == old:
            self.cfg["face"] = new.strip()
        self.refresh_faces_screen()
        self.face.set(self.cfg["face"])
        self.persist()

    def face_delete(self):
        name = self._selected_face()
        if not name:
            return
        count = sum(1 for _ in (FACES_DIR / name).iterdir())
        if not messagebox.askyesno("Delete face", f"Delete '{name}' and its {count} file(s) permanently?\nThis cannot be undone.",
                                   icon="warning", parent=self.faces_win):
            return
        extras.delete_face(FACES_DIR, name)
        self.cfg["presets"].pop(name, None)
        if self.face.get() == name:
            self.face.set("")
        self.refresh_faces_screen()
        self.persist()

    def face_use(self):
        name = self._selected_face()
        if name:
            self.face.set(name)
            self.apply_face_preset(name)
            self.msg.set(f"Face '{name}' picked. Click Start.")

    def face_camera(self):
        name = self._selected_face()
        if not name:
            return
        if self.engine:
            messagebox.showinfo("Faces", "Stop the swap first: the camera is in use.", parent=self.faces_win)
            return
        cap = cv2.VideoCapture(self.cams[self.cam.current()][0], cv2.CAP_DSHOW)
        if not cap.isOpened():
            messagebox.showerror("Faces", "Cannot open the camera.", parent=self.faces_win)
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        win = tk.Toplevel(self.faces_win)
        win.title(f"Take photos for {name}")
        win.configure(bg=self.palette["bg"])
        label = tk.Label(win, bg="black")
        label.pack(padx=8, pady=8)
        info = ttk.Label(win, text="Face the camera in even light, then click Take photo. Turn a little between photos.")
        info.pack()
        state = {"frame": None, "alive": True}

        def tick():
            if not state["alive"]:
                return
            ok, frame = cap.read()
            if ok:
                state["frame"] = frame
                h, w = frame.shape[:2]
                shown = cv2.resize(cv2.flip(frame, 1), (480, max(1, 480 * h // w)))  # a mirror view feels natural; the saved photo is not flipped
                label.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)))
                label.config(image=label.photo)
            win.after(33, tick)

        def take():
            if state["frame"] is None:
                return
            folder = FACES_DIR / name
            have = sum(1 for p in folder.iterdir() if p.suffix.lower() in extras.PHOTO_EXT)
            if have >= MAX_PHOTOS:
                info.config(text=f"That is the limit: {MAX_PHOTOS} photos per face.")
                return
            n = have + 1
            while (folder / f"camera_{n}.jpg").exists():
                n += 1
            _, buf = cv2.imencode(".jpg", state["frame"], [cv2.IMWRITE_JPEG_QUALITY, 95])
            (folder / f"camera_{n}.jpg").write_bytes(buf.tobytes())  # write_bytes: cv2.imwrite fails on non-English folder names
            info.config(text=f"Saved camera_{n}.jpg ({have + 1}/{MAX_PHOTOS}).")
            self.refresh_faces_screen()

        def close():
            state["alive"] = False
            cap.release()
            win.destroy()

        row = ttk.Frame(win)
        row.pack(fill="x", padx=8, pady=8)
        ttk.Button(row, text="Take photo", command=take).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(row, text="Done", command=close).pack(side="left", expand=True, fill="x", padx=2)
        win.protocol("WM_DELETE_WINDOW", close)
        tick()

    # --- Tray
    def setup_tray(self):
        try:
            import pystray
        except ImportError:  # no tray: the window just behaves normally
            return

        def later(fn):  # tray callbacks run on the tray's thread; hand the work to Tk's
            return lambda icon, item: self.root.after(0, fn)

        menu = pystray.Menu(
            pystray.MenuItem("Show window", later(self.show_window), default=True),
            pystray.MenuItem("Swap on/off", later(lambda: self.engine and self.engine.toggle_swap())),
            pystray.MenuItem("Raw Feed on/off", later(lambda: self.engine and self.engine.toggle_raw())),
            pystray.MenuItem("Next face", later(self.cycle_face)),
            pystray.MenuItem("Quit", later(self.quit)),
        )
        self.tray = pystray.Icon("face-swap-filter", make_tray_icon(), "Face Swap Filter", menu)
        self.tray.run_detached()

    def show_window(self):
        self.root.deiconify()
        self.root.lift()

    def on_close(self):
        if self.tray and self.cfg["close_to_tray"]:
            self.root.withdraw()  # keeps running; use the tray icon to bring it back or quit
        else:
            self.quit()

    def auto_start(self):
        """Connect right away with the last face, but never pop a consent question on launch."""
        name = self.cfg["face"]
        if name in self.face_names() and has_consent(FACES_DIR / name) and not self.engine:
            self.face.set(name)
            self.apply_face_preset(name)
            self.toggle()

    # --- Main tab
    def build_main(self, f):
        self.cams = camera_list()
        self.cam = ttk.Combobox(f, values=[n for _, n in self.cams], state="readonly")
        known = [i for i, _ in self.cams]
        self.cam.current(known.index(self.cfg["camera"]) if self.cfg["camera"] in known else 0)
        self.face = ttk.Combobox(f, values=self.face_names(), state="readonly")
        if self.cfg["face"] in self.face["values"]:
            self.face.set(self.cfg["face"])
        self.face.bind("<<ComboboxSelected>>", lambda e: self.apply_face_preset(self.face.get()))
        row = ttk.Frame(f)
        ttk.Button(row, text="Faces...", command=self.open_faces).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Refresh", command=self.refresh_faces).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Open folder", command=lambda: os.startfile(FACES_DIR)).pack(side="left", expand=True, fill="x")
        self.btn = ttk.Button(f, text="Start", command=self.toggle)
        dbg = ttk.Button(f, text="Copy debug info", command=self.copy_debug)
        ctl = ttk.Frame(f)
        ttk.Button(ctl, text="Swap on/off", command=lambda: self.engine and self.engine.toggle_swap()).pack(side="left", expand=True, fill="x")
        ttk.Button(ctl, text="Raw Feed on/off", command=lambda: self.engine and self.engine.toggle_raw()).pack(side="left", expand=True, fill="x")
        ttk.Button(ctl, text="Next face", command=self.cycle_face).pack(side="left", expand=True, fill="x")
        self.preview = ttk.Label(f, text="Preview appears here", anchor="center", relief="sunken")
        self.preview.config(width=self.PREVIEW_W // 8)
        self.msg = tk.StringVar(value="Put photos in faces/<name>/ then pick one.")
        for wdg in (ttk.Label(f, text="Camera"), self.cam, ttk.Label(f, text="Face"), self.face, row, self.btn, ctl, self.preview, dbg):
            wdg.pack(pady=3, fill="x")
        ttk.Label(f, textvariable=self.msg, wraplength=self.PREVIEW_W).pack(pady=3, fill="x")
        self.ver = tk.StringVar(value=f"Version {VERSION}")
        ttk.Label(f, textvariable=self.ver, style="Muted.TLabel").pack(pady=(3, 0), fill="x")
        ttk.Button(f, text="Update now", command=self.update_now).pack(pady=3, fill="x")

    # --- Settings tabs (one table, SETTING_ROWS, drives the pages)
    def build_settings(self, f):
        self.vars, self.specs = {}, {s["key"]: s for s in SETTING_ROWS}
        pages = ttk.Notebook(f)
        pages.pack(fill="both", expand=True)
        frames = {}
        for title in ("Picture", "Stability", "App", "Tools"):
            frames[title] = ttk.Frame(pages, padding=8)
            pages.add(frames[title], text=title)
        next_row = dict.fromkeys(frames, 0)
        for spec in SETTING_ROWS:
            page, key, o, value = frames[spec["page"]], spec["key"], spec["opts"], self.cfg[spec["key"]]
            if spec["kind"] == "bool":
                var = tk.BooleanVar(value=value)
                widget = ttk.Checkbutton(page, variable=var)
            elif spec["kind"] == "float":
                var = tk.DoubleVar(value=value)
                widget = ttk.Spinbox(page, textvariable=var, from_=o["lo"], to=o["hi"], increment=o["step"], width=6)
            elif spec["kind"] == "choice":
                var = tk.StringVar(value=str(value))
                widget = ttk.Combobox(page, textvariable=var, values=[str(v) for v in o["values"]], state="readonly", width=10)
            else:
                var = tk.StringVar(value=str(value))
                widget = ttk.Entry(page, textvariable=var, width=10)
            self.vars[key] = var
            r = next_row[spec["page"]]
            next_row[spec["page"]] += 1
            ttk.Label(page, text=spec["label"]).grid(row=r, column=0, sticky="w", pady=3)
            widget.grid(row=r, column=1, sticky="e", padx=(12, 0))
        self.build_tools(frames["Tools"])
        ttk.Button(f, text="Save settings", command=self.apply_settings).pack(fill="x", pady=(6, 0))

    def build_tools(self, f):
        tools = [
            ("Stable 24 fps preset", self.apply_stable_preset, "Sets frame rate, smoothing and tracking for the steadiest picture."),
            ("Auto-tune for this PC", self.auto_tune, "A short test (about 20 s) that suggests resolution and frame rate for this computer."),
            ("Probe camera", self.probe_camera, "Tests what the picked camera really delivers (about 10 s). Stop the swap first."),
            ("System check", self.show_system_check, "What is ready and what is missing, in plain words."),
            ("Faces...", self.open_faces, "Add, rename and delete faces; take photos with the camera."),
            ("Save look as preset for this face", self.save_preset, "Keeps sharpening, colour, grain and enhancer settings for the picked face."),
            ("Remove preset", self.clear_preset, ""),
        ]
        f.columnconfigure(0, weight=1)
        for i, (text, command, hint) in enumerate(tools):
            ttk.Button(f, text=text, command=command).grid(row=2 * i, column=0, sticky="ew", pady=(6, 0))
            if hint:
                ttk.Label(f, text=hint, style="Muted.TLabel", wraplength=360).grid(row=2 * i + 1, column=0, sticky="w")

    def apply_stable_preset(self):
        self.cfg.update(STABLE_24)
        self.sync_vars()
        self.bind_hotkeys()
        self.persist()
        self.msg.set("Stable 24 fps preset applied. Frame rate, resolution and detection size apply on the next Start.")

    # --- Presets (the "look" settings, remembered per face)
    def sync_vars(self):
        for key, var in self.vars.items():
            var.set(self.cfg[key] if self.specs[key]["kind"] in ("bool", "float") else str(self.cfg[key]))

    def save_preset(self):
        name = self.face.get()
        if not name:
            self.msg.set("Pick a face first.")
            return
        if not self.apply_settings():  # make sure the values on screen are the ones saved
            return
        self.cfg["presets"][name] = preset_from(self.cfg)
        self.persist()
        self.msg.set(f"Preset saved for '{name}'.")

    def clear_preset(self):
        name = self.face.get()
        if self.cfg["presets"].pop(name, None) is not None:
            self.persist()
            self.msg.set(f"Preset removed for '{name}'.")
        else:
            self.msg.set(f"'{name}' has no preset.")

    def apply_face_preset(self, name):
        if name in self.cfg["presets"] and apply_preset(self.cfg, self.cfg["presets"][name]):
            self.sync_vars()
            self.msg.set(f"Preset loaded for '{name}'.")

    def apply_settings(self):
        try:
            new = {key: parse_setting(spec, self.vars[key].get()) for key, spec in self.specs.items()}
        except (ValueError, tk.TclError) as e:
            messagebox.showerror("Settings", f"Invalid value: {e}")
            return False
        self.cfg.update(new)  # same dict the running Engine reads
        self.restyle()
        self.bind_hotkeys()
        self.persist()
        self.msg.set("Settings saved. Resolution, frame rate and detection size apply on next Start.")
        return True

    def persist(self):
        self.cfg["camera"] = self.cams[self.cam.current()][0]
        self.cfg["face"] = self.face.get()
        save_settings(self.cfg)

    def bind_hotkeys(self):
        for h in self.hotkeys:
            keyboard.remove_hotkey(h)
        self.hotkeys = [
            keyboard.add_hotkey(self.cfg["hotkey_swap"], lambda: self.engine and self.engine.toggle_swap()),
            keyboard.add_hotkey(self.cfg["hotkey_raw"], lambda: self.engine and self.engine.toggle_raw()),
            keyboard.add_hotkey(self.cfg["hotkey_next_face"], self.cycle_face),
        ]

    # --- Faces
    def face_names(self):
        return sorted(p.name for p in FACES_DIR.iterdir() if p.is_dir())

    def refresh_faces(self):
        self.face["values"] = self.face_names()

    def cycle_face(self):
        """Switch the running swap to the next face folder that already has its Consent Tick."""
        if not self.engine or self.switching:
            return
        self.switching = True  # loading photos takes a moment; ignore presses meanwhile
        threading.Thread(target=self._cycle_face, daemon=True).start()

    def _cycle_face(self):
        try:
            names = [n for n in self.face_names() if has_consent(FACES_DIR / n)]
            if len(names) < 2:
                self.set_status("Next face needs 2+ faces that you already started once (consent given).")
                return
            cur = self.face.get()
            nxt = names[(names.index(cur) + 1) % len(names)] if cur in names else names[0]
            source, _ = load_face_set(FACES_DIR / nxt, self.recog)
            if source is None:
                self.set_status(f"No usable photo in '{nxt}'.")
                return
            if self.engine:
                self.engine.source = source
                self.root.after(0, self.face.set, nxt)
                self.root.after(0, self.apply_face_preset, nxt)
                self.set_status(f"Face: {nxt}")
        except Exception as e:  # never let a hotkey thread die silently
            self.last_error = traceback.format_exc()
            self.set_status(f"Error: {e}")
        finally:
            self.switching = False

    def update_now(self):
        """Update from inside the app: no .bat or .ps1 involved, so Windows SmartScreen has nothing to warn about."""
        if self.engine:
            self.msg.set("Stop the swap first, then update.")
            return
        if not messagebox.askyesno("Update", "Download the latest version from GitHub and restart the app?\nYour models, faces and settings are kept."):
            return
        self.msg.set("Updating...")
        threading.Thread(target=self._update_now, daemon=True).start()

    def _update_now(self):
        try:
            changed = download_update()
            if not changed:
                self.set_status("Already up to date.")
                return
            if "requirements.txt" in changed:
                self.set_status("Installing new packages (can take a minute)...")
                r = subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
                                   capture_output=True, text=True)
                if r.returncode != 0:
                    raise RuntimeError("Package install failed: " + r.stderr[-300:])
            self.set_status(f"Updated {', '.join(changed)}. Restarting...")
            # a helper process waits for this one to exit (camera free), then starts the new version
            subprocess.Popen([sys.executable, "-c", "import sys,time,subprocess;time.sleep(3);subprocess.Popen([sys.executable,sys.argv[1]])",
                              str(ROOT / "app.py")], cwd=ROOT, creationflags=0x00000008 | 0x00000200)  # DETACHED_PROCESS | NEW_PROCESS_GROUP
            self.root.after(500, self.quit)
        except Exception as e:  # keep the old version running and show why
            self.last_error = traceback.format_exc()
            self.set_status(f"Update failed: {e}")

    def check_update(self):
        try:
            remote = urllib.request.urlopen(VERSION_URL, timeout=4).read().decode()
        except (OSError, ValueError):
            return  # offline or repo private: say nothing
        if is_newer(remote, VERSION):
            self.root.after(0, self.ver.set, f"Version {VERSION}. New version {remote.strip()} available: click Update now")

    # --- Output window (share this window in Discord: no camera driver needed)
    def open_output(self):
        if self.out_win or not self.cfg["output_window"]:
            return
        self.out_win = tk.Toplevel(self.root)
        self.out_win.title("Face Swap Output")
        self.out_win.geometry("960x540")
        self.out_label = tk.Label(self.out_win, bg="black")
        self.out_label.pack(fill="both", expand=True)
        self.out_win.protocol("WM_DELETE_WINDOW", self.close_output)

    def close_output(self):
        if self.out_win:
            self.out_win.destroy()
        self.out_win = self.out_label = self.out_photo = self.out_size = None

    def tick_output(self, frame):
        w, h = self.out_label.winfo_width(), self.out_label.winfo_height()
        fh, fw = frame.shape[:2]
        if w < 20 or h < 20:
            return
        scale = min(w / fw, h / fh)
        size = (max(1, int(fw * scale)), max(1, int(fh * scale)))
        img = Image.fromarray(cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        if self.out_photo is not None and self.out_size == size:
            self.out_photo.paste(img)  # same size: update in place, no new image object every frame
        else:
            self.out_photo, self.out_size = ImageTk.PhotoImage(img), size
            self.out_label.config(image=self.out_photo)

    # --- Preview
    def tick_preview(self):
        out = self.engine.output_frame if self.engine else None
        if self.out_win and out is not None and out is not self.last_out:
            self.last_out = out  # skip the conversion when the engine has not produced a new frame
            self.tick_output(out)
        frame = self.engine.preview_frame if self.engine else None
        if frame is not None and frame is not self.last_prev:
            self.last_prev = frame
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (self.PREVIEW_W, self.PREVIEW_W * h // w))
            self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            self.preview.config(image=self.photo, text="", width=0)
        elif frame is None and self.preview.cget("image"):
            self.preview.config(image="", text="Preview appears here", width=self.PREVIEW_W // 8)
        self.root.after(16 if self.out_win and self.cfg["fps"] >= 60 else 33 if self.out_win else 66, self.tick_preview)  # the shared window should look smooth

    # --- Start / stop
    def set_status(self, text):
        self.last_status = text
        self.root.after(0, self.msg.set, text)

    def copy_debug(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(debug_info(self.cfg, self.last_status, self.last_error))
        self.msg.set("Debug info copied. Paste it in a message.")

    def toggle(self):
        if self.engine:
            self.engine.stop.set()
            return
        name = self.face.get()
        if not name:
            self.msg.set("Pick a face first.")
            return
        folder = FACES_DIR / name
        if not has_consent(folder):
            if not messagebox.askyesno("Consent", f"Do you have the OK of the person in '{name}' to use their face?"):
                return
            save_consent(folder)
        self.persist()
        self.msg.set("Loading models (first run downloads them)...")
        self.btn.config(state="disabled")
        threading.Thread(target=self.start_engine, args=(folder,), daemon=True).start()

    def start_engine(self, folder):
        try:
            if not SWAPPER_PATH.exists():
                raise FileNotFoundError(f"Missing {SWAPPER_PATH}. See README.")
            eng = Engine(self.cfg["camera"], None, self.set_status, self.cfg)
            recog = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=PROVIDERS)
            recog.prepare(ctx_id=0, det_size=(640, 640))
            self.recog = recog  # kept so "Next face" can load another Face Set while running
            eng.source, problems = load_face_set(folder, recog)
            if problems:
                self.root.after(0, messagebox.showwarning, "Photo notes", "\n".join(problems))
            if eng.source is None:
                raise ValueError("No usable photo in that folder.")
        except Exception as e:  # show any setup failure in the window, not a dead thread
            self.last_error = traceback.format_exc()
            self.set_status(f"Error: {e}")
            self.root.after(0, lambda: self.btn.config(state="normal"))
            return
        self.engine = eng
        self.root.after(0, lambda: self.btn.config(text="Stop", state="normal"))
        self.root.after(0, self.open_output)
        try:
            eng.run()
        except Exception as e:  # a crash mid-run must show up in the window and the debug report
            self.last_error = traceback.format_exc()
            self.set_status(f"Error: {e}")
        self.engine = None
        self.root.after(0, self.close_output)
        self.root.after(0, lambda: self.btn.config(text="Start", state="normal"))

    def quit(self):
        if self.tray:
            self.tray.stop()
        if self.engine:
            self.engine.stop.set()
        self.persist()
        self.root.destroy()


if __name__ == "__main__":
    App().root.mainloop()
