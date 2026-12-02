"""Face Swap Filter: live camera -> Target Face swap -> Virtual Camera (for Discord).

Personal use only (insightface pretrained models are non-commercial).
Hotkeys: F9 swap on/off (off = black), F10 Raw Feed on/off.
"""
import json
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import keyboard
import numpy as np
import onnxruntime
import pyvirtualcam
from insightface.app import FaceAnalysis
from insightface.app.common import Face
from insightface.model_zoo import get_model

ROOT = Path(__file__).parent
FACES_DIR = ROOT / "faces"
SWAPPER_PATH = ROOT / "models" / "inswapper_128.onnx"
MAX_PHOTOS = 10
GRACE_SECONDS = 0.5  # hold last swapped frame this long when the face is lost
MIN_FPS = 15
SIZES = [(1280, 720), (960, 540)]
HOTKEY_SWAP, HOTKEY_RAW = "f9", "f10"
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp"}

try:
    onnxruntime.preload_dlls()  # find CUDA/cuDNN from pip packages
except Exception:  # CPU-only runtime has nothing to preload
    pass
PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]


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
    embeddings, problems = [], []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in PHOTO_EXT:
            continue
        if len(embeddings) + len(problems) >= MAX_PHOTOS:
            problems.append(f"{p.name}: over the {MAX_PHOTOS} photo limit, ignored")
            continue
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        faces = analyser.get(img) if img is not None else []
        if img is None:
            problems.append(f"{p.name}: cannot read file")
        elif len(faces) != 1:
            problems.append(f"{p.name}: needs exactly one face, found {len(faces)}")
        elif cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 20:
            problems.append(f"{p.name}: too blurry")
        else:
            embeddings.append(faces[0].embedding)
    if not embeddings:
        return None, problems
    return Face(embedding=mean_identity(embeddings)), problems


# ---------- Engine ----------
class Engine:
    def __init__(self, cam_index, source, status):
        self.cam_index, self.source, self.status = cam_index, source, status
        self.swap_on, self.raw_on = True, False
        self.stop = threading.Event()
        # detection only: the swapper needs just the landmarks
        self.detector = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=PROVIDERS)
        self.detector.prepare(ctx_id=0, det_size=(320, 320))
        self.swapper = get_model(str(SWAPPER_PATH), providers=PROVIDERS)

    def run(self):
        cap = cv2.VideoCapture(self.cam_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.status(f"Cannot open camera {self.cam_index}")
            return
        size_i = 0
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZES[0][0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZES[0][1])
        cap.set(cv2.CAP_PROP_FPS, 30)
        try:
            cam = pyvirtualcam.Camera(*SIZES[0], 30, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs")
        except RuntimeError:
            cap.release()
            self.status("Virtual Camera failed. Open OBS, click Start Virtual Camera once, click Stop, close OBS, retry. See README.")
            return
        last_good, last_good_t, ticks = None, 0.0, []
        try:
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    continue
                w, h = SIZES[size_i]
                frame = cv2.resize(frame, (w, h))
                out = self.process(frame, last_good, last_good_t)
                if out[1] is not None:
                    last_good, last_good_t = out[1], time.time()
                cam.send(out[0])
                ticks = (ticks + [time.time()])[-30:]
                fps = (len(ticks) - 1) / (ticks[-1] - ticks[0]) if len(ticks) > 1 else 30
                self.status(f"{'RAW' if self.raw_on else 'swap' if self.swap_on else 'BLACK'}  {fps:.0f} fps  {w}x{h}")
                if len(ticks) == 30 and fps < MIN_FPS and size_i + 1 < len(SIZES):
                    size_i += 1
                    cam.close()
                    cam = pyvirtualcam.Camera(*SIZES[size_i], 30, fmt=pyvirtualcam.PixelFormat.BGR, backend="obs")
                    ticks = []
        finally:
            cap.release()
            cam.close()

    def process(self, frame, last_good, last_good_t):
        """Return (frame to send, swapped frame to remember or None)."""
        if self.raw_on:
            return frame, None
        if not self.swap_on:
            return np.zeros_like(frame), None
        faces = self.detector.get(frame)
        if faces:
            biggest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            swapped = self.swapper.get(frame, biggest, self.source, paste_back=True)
            return swapped, swapped
        if last_good is not None and time.time() - last_good_t < GRACE_SECONDS:
            return last_good, None
        return frame, None  # face lost: Raw Feed (decision Q13)

    def toggle_swap(self):
        self.swap_on, self.raw_on = not self.swap_on, False

    def toggle_raw(self):
        self.raw_on = not self.raw_on


# ---------- UI ----------
class App:
    def __init__(self):
        FACES_DIR.mkdir(exist_ok=True)
        self.root = tk.Tk()
        self.root.title("Face Swap Filter")
        self.engine = None
        self.cam = ttk.Combobox(self.root, values=[f"Camera {i}" for i in range(5)], state="readonly")
        self.cam.current(0)
        self.face = ttk.Combobox(self.root, values=self.face_names(), state="readonly")
        self.btn = ttk.Button(self.root, text="Start", command=self.toggle)
        self.msg = tk.StringVar(value="Put photos in faces/<name>/ then pick one.")
        for wdg in (self.cam, self.face, self.btn, ttk.Label(self.root, textvariable=self.msg, wraplength=320)):
            wdg.pack(padx=10, pady=5, fill="x")
        keyboard.add_hotkey(HOTKEY_SWAP, lambda: self.engine and self.engine.toggle_swap())
        keyboard.add_hotkey(HOTKEY_RAW, lambda: self.engine and self.engine.toggle_raw())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    def face_names(self):
        return sorted(p.name for p in FACES_DIR.iterdir() if p.is_dir())

    def set_status(self, text):
        self.root.after(0, self.msg.set, text)

    def toggle(self):
        if self.engine:
            self.quit_engine()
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
        self.msg.set("Loading models (first run downloads them)...")
        self.btn.config(state="disabled")
        threading.Thread(target=self.start_engine, args=(folder,), daemon=True).start()

    def start_engine(self, folder):
        try:
            if not SWAPPER_PATH.exists():
                raise FileNotFoundError(f"Missing {SWAPPER_PATH}. See README.")
            eng = Engine(int(self.cam.get().split()[-1]), None, self.set_status)
            recog = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=PROVIDERS)
            recog.prepare(ctx_id=0, det_size=(640, 640))
            eng.source, problems = load_face_set(folder, recog)
            if problems:
                self.root.after(0, messagebox.showwarning, "Photos skipped", "\n".join(problems))
            if eng.source is None:
                raise ValueError("No usable photo in that folder.")
        except Exception as e:  # show any setup failure in the window, not a dead thread
            self.set_status(f"Error: {e}")
            self.root.after(0, lambda: self.btn.config(state="normal"))
            return
        self.engine = eng
        self.root.after(0, lambda: self.btn.config(text="Stop", state="normal"))
        eng.run()
        self.engine = None
        self.root.after(0, lambda: self.btn.config(text="Start", state="normal"))

    def quit_engine(self):
        self.engine.stop.set()

    def quit(self):
        if self.engine:
            self.engine.stop.set()
        self.root.destroy()


if __name__ == "__main__":
    App().root.mainloop()
