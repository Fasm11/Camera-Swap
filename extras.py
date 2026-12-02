"""Helpers for the app's tools: face library, camera probe, system check, auto-tune choice, theme.
No dependency on app.py: paths and options are passed in, so each piece can be tested on its own."""
import re
import shutil
import time
from pathlib import Path

import cv2

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp"}
SIZES = ["1920x1080", "1280x720", "960x540", "640x360"]  # best to worst


# ---------- Face library ----------
def safe_face_name(name):
    """A folder name that cannot escape the faces folder."""
    name = (name or "").strip()
    if not name or name in (".", "..") or re.search(r'[\\/:*?"<>|]', name) or len(name) > 60:
        raise ValueError('Use a short name without \\ / : * ? " < > |')
    return name


def _face_path(faces_dir, name):
    path = Path(faces_dir) / safe_face_name(name)
    if path.resolve().parent != Path(faces_dir).resolve():
        raise ValueError("That name points outside the faces folder.")
    return path


def list_faces(faces_dir, consent_ok=lambda folder: False):
    """[{name, photos, first, consent}] for every folder in faces_dir."""
    out = []
    for d in sorted(p for p in Path(faces_dir).iterdir() if p.is_dir()):
        photos = sorted(p for p in d.iterdir() if p.suffix.lower() in PHOTO_EXT)
        out.append({"name": d.name, "photos": len(photos), "first": photos[0] if photos else None, "consent": consent_ok(d)})
    return out


def create_face(faces_dir, name):
    path = _face_path(faces_dir, name)
    if path.exists():
        raise ValueError(f"'{path.name}' already exists.")
    path.mkdir(parents=True)
    return path


def add_photos(folder, sources, max_photos=10):
    """Copy image files into a face folder. Returns (added names, notes about what was skipped)."""
    folder, added, notes = Path(folder), [], []
    have = sum(1 for p in folder.iterdir() if p.suffix.lower() in PHOTO_EXT)
    for src in map(Path, sources):
        if src.suffix.lower() not in PHOTO_EXT:
            notes.append(f"{src.name}: not a photo (jpg, png, webp)")
        elif have >= max_photos:
            notes.append(f"{src.name}: the limit is {max_photos} photos per face")
        else:
            target, n = folder / src.name, 1
            while target.exists():  # never overwrite: photo.jpg, photo_2.jpg, ...
                n += 1
                target = folder / f"{src.stem}_{n}{src.suffix}"
            shutil.copy2(src, target)
            added.append(target.name)
            have += 1
    return added, notes


def rename_face(faces_dir, old, new):
    src, dst = _face_path(faces_dir, old), _face_path(faces_dir, new)
    if not src.is_dir():
        raise ValueError(f"'{old}' does not exist.")
    if dst.exists():
        raise ValueError(f"'{dst.name}' already exists.")
    src.rename(dst)  # photo names and times are unchanged, so an earlier consent tick stays valid


def delete_face(faces_dir, name):
    path = _face_path(faces_dir, name)
    if not path.is_dir():
        raise ValueError(f"'{name}' does not exist.")
    shutil.rmtree(path)


# ---------- Camera capabilities ----------
def probe_camera(open_cap, sizes=SIZES, fps_list=(60, 30), seconds=1.0, now=time.perf_counter):
    """What the camera really delivers: {"1920x1080": fastest measured fps, ...} for sizes it accepts.
    `open_cap()` returns a cv2.VideoCapture-like object. Each try takes about `seconds`."""
    caps = {}
    for size in sizes:
        w, h = map(int, size.split("x"))
        best = 0.0
        for fps in fps_list:
            cap = open_cap()
            try:
                if not cap.isOpened():
                    continue
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                cap.set(cv2.CAP_PROP_FPS, fps)
                for _ in range(3):  # the first frames after a mode change are slow
                    cap.read()
                if (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (w, h):
                    continue  # it gave a different size: this size is not supported
                start, frames = now(), 0
                while now() - start < seconds:
                    ok, _ = cap.read()
                    frames += bool(ok)
                elapsed = now() - start
                best = max(best, frames / elapsed if elapsed > 0 else 0.0)
            finally:
                cap.release()
        if best > 0:
            caps[size] = round(best, 1)
    return caps


def best_mode(caps, size, fps, sizes=SIZES):
    """The wanted size and fps if the camera can deliver them, else the closest it can. caps = {} (unknown) keeps the wish."""
    if not caps:
        return size, fps
    if caps.get(size, 0) >= 0.9 * fps:
        return size, fps
    order = sizes[sizes.index(size):] if size in sizes else sizes
    for s in order:  # same fps at a smaller size
        if caps.get(s, 0) >= 0.9 * fps:
            return s, fps
    for f in (60, 30, 24):  # or fewer fps at this size
        if f < fps and caps.get(size, 0) >= 0.9 * f:
            return size, f
    return size, fps


# ---------- System check ----------
def system_check(paths, providers, cameras, has_obs, faces_dir):
    """What is ready and what is missing, in plain words. Each item: name, status (ok/warn/fail/info), detail, fix."""
    items = []

    def add(name, status, detail, fix=""):
        items.append({"name": name, "status": status, "detail": detail, "fix": fix})

    if "CUDAExecutionProvider" in providers:
        add("Graphics card", "ok", "NVIDIA GPU is ready.")
    else:
        add("Graphics card", "warn", "No NVIDIA GPU runtime: it will run on the CPU at a few fps.",
            "Update the NVIDIA driver and run install.bat again.")
    if Path(paths["swapper"]).exists():
        add("Swap model", "ok", "inswapper_128.onnx found.")
    else:
        add("Swap model", "fail", "inswapper_128.onnx is missing.", "Put the file into the models folder next to app.py.")
    if (Path(paths["detector"]) / "det_10g.onnx").exists():
        add("Face detection models", "ok", "Downloaded.")
    else:
        add("Face detection models", "warn", "Not downloaded yet.", "They download by themselves on the first Start (about 300 MB, needs internet).")
    if cameras:
        add("Camera", "ok", f"{len(cameras)} found: {', '.join(cameras[:3])}.")
    else:
        add("Camera", "fail", "No camera found.", "Plug one in, or close other apps that are using it.")
    folders = [d for d in Path(faces_dir).iterdir() if d.is_dir()] if Path(faces_dir).exists() else []
    if folders:
        add("Faces", "ok", f"{len(folders)} face folder(s).")
    else:
        add("Faces", "warn", "No faces yet.", "Open Faces on the Main tab and add 1 to 10 photos of someone who agreed.")
    add("Share in Discord", "info", "Use Share Your Screen and pick the 'Face Swap Output' window."
        + (" OBS Virtual Camera is also available." if has_obs else " OBS is not installed, which is fine."))
    if Path(paths["enhancer"]).exists():
        add("Face enhancer model", "ok", "GFPGANv1.4.onnx found.")
    else:
        add("Face enhancer model", "info", "Not installed (optional).", "Put GFPGANv1.4.onnx into the models folder to enable the enhancer.")
    return items


def format_check(items):
    icon = {"ok": "[OK]  ", "warn": "[!]   ", "fail": "[FIX] ", "info": "[i]   "}
    lines = []
    for it in items:
        lines.append(f"{icon[it['status']]}{it['name']}: {it['detail']}")
        if it["fix"] and it["status"] != "ok":
            lines.append(f"        How: {it['fix']}")
    return "\n".join(lines)


# ---------- Auto-tune ----------
def pick_settings(m, sizes=SIZES):
    """Choose settings from measurements `m` = {"swap_ms", "detect_ms", "frame_ms": {size: ms}, "camera_caps": {size: fps}}.
    Aims at a steady 24 fps: the biggest picture whose per-frame work uses at most 55% of the slot,
    because the rest is needed for the background threads and the window."""
    slot = 1000 / 24
    chosen = next((s for s in sizes if m["frame_ms"].get(s, 1e9) <= 0.55 * slot), sizes[-1])
    chosen, fps = best_mode(m.get("camera_caps") or {}, chosen, 24, sizes)
    detect = m["detect_ms"]  # measured while the swap model runs, as it does for real
    return {
        "size": chosen,
        "fps": fps,
        "smooth_mode": m["swap_ms"] > 0.9 * (1000 / fps),  # the model cannot keep up with every frame: run it behind
        # Detection runs in the background and the optical-flow tracker moves the face every frame, so detection only has to
        # correct drift a few times a second: a cycle of up to 250 ms (4 per second) is fine.
        "detect_samples": 3 if detect * 3 <= 250 else 2 if detect * 2 <= 250 else 1,
        "det_size": 480 if detect <= 80 else 320,
        "track_motion": True,
        "stabilize": True,
        "track_face": True,
    }


def explain_tuning(m, picked):
    slot = 1000 / picked["fps"]
    used = m["frame_ms"].get(picked["size"], 0)
    return (f"Swap model: {m['swap_ms']:.0f} ms per run. Face detection: {m['detect_ms']:.0f} ms (while the swap runs).\n"
            f"Per-frame work at {picked['size']}: {used:.0f} ms of {slot:.0f} ms ({picked['fps']} fps).\n\n"
            f"Suggested: {picked['size']} at {picked['fps']} fps, "
            f"{'smooth mode on' if picked['smooth_mode'] else 'smooth mode off'}, "
            f"{picked['detect_samples']} landmark sample(s), detection size {picked['det_size']}.")


# ---------- Theme ----------
PALETTES = {
    "dark": {"bg": "#1e1f24", "panel": "#2a2c33", "fg": "#e8e8ec", "muted": "#9a9aa5", "accent": "#4c8dff", "field": "#33353d", "border": "#3b3d46"},
    "light": {"bg": "#f3f3f6", "panel": "#ffffff", "fg": "#1b1b1f", "muted": "#6b6b75", "accent": "#2f6fe0", "field": "#ffffff", "border": "#c9c9d1"},
}


def apply_theme(root, name="dark", large=False):
    """Colours and text size for the whole window; safe to call again to switch live. Returns the palette used."""
    import tkinter.font as tkfont
    from tkinter import ttk

    p = PALETTES.get(name, PALETTES["dark"])
    size = 11 if large else 9
    for font_name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        tkfont.nametofont(font_name).configure(size=size)
    root.configure(bg=p["bg"])
    style = ttk.Style(root)
    style.theme_use("clam")  # the only built-in theme that honours custom colours everywhere
    style.configure(".", background=p["bg"], foreground=p["fg"], fieldbackground=p["field"], bordercolor=p["border"],
                    lightcolor=p["panel"], darkcolor=p["panel"], troughcolor=p["panel"], insertcolor=p["fg"])
    style.configure("TButton", background=p["panel"], foreground=p["fg"], padding=6)
    style.map("TButton", background=[("active", p["accent"]), ("disabled", p["bg"])], foreground=[("disabled", p["muted"])])
    style.configure("TNotebook", background=p["bg"], bordercolor=p["border"])
    style.configure("TNotebook.Tab", background=p["panel"], foreground=p["muted"], padding=(10, 4))
    style.map("TNotebook.Tab", background=[("selected", p["accent"])], foreground=[("selected", "#ffffff")])
    for widget in ("TCombobox", "TEntry", "TSpinbox"):
        style.configure(widget, fieldbackground=p["field"], foreground=p["fg"], arrowcolor=p["fg"], background=p["panel"])
    style.map("TCombobox", fieldbackground=[("readonly", p["field"])], foreground=[("readonly", p["fg"])])
    style.configure("TCheckbutton", background=p["bg"], foreground=p["fg"])
    style.map("TCheckbutton", indicatorcolor=[("selected", p["accent"])], background=[("active", p["bg"])])
    style.configure("Treeview", background=p["field"], fieldbackground=p["field"], foreground=p["fg"], rowheight=size * 3)
    style.configure("Faces.Treeview", rowheight=84)  # room for a 72 px thumbnail
    for tree in ("Treeview", "Faces.Treeview"):
        style.map(tree, background=[("selected", p["accent"])], foreground=[("selected", "#ffffff")])
    style.configure("Treeview.Heading", background=p["panel"], foreground=p["fg"])
    style.configure("Muted.TLabel", foreground=p["muted"])
    root.option_add("*TCombobox*Listbox.background", p["field"])  # the drop-down list is a plain Tk widget
    root.option_add("*TCombobox*Listbox.foreground", p["fg"])
    root.option_add("*TCombobox*Listbox.selectBackground", p["accent"])
    return p
