import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

import extras


# ---------- face library ----------
def test_face_names_cannot_escape_or_be_empty():
    assert extras.safe_face_name("  Maya ") == "Maya"
    for bad in ("", "  ", "..", ".", "a/b", "a\\b", "x:y", "q?", "a" * 61, None):
        with pytest.raises(ValueError):
            extras.safe_face_name(bad)


def _png(path, value=128):
    cv2.imwrite(str(path), np.full((32, 32, 3), value, np.uint8))
    return path


def test_face_library_create_add_rename_delete():
    with tempfile.TemporaryDirectory() as d:
        faces = Path(d) / "faces"
        faces.mkdir()
        src = Path(d) / "src"
        src.mkdir()
        photos = [_png(src / f"p{i}.png", i * 10) for i in range(4)]
        (src / "notes.txt").write_text("hi")

        folder = extras.create_face(faces, "Maya")
        with pytest.raises(ValueError):
            extras.create_face(faces, "Maya")  # already there
        added, notes = extras.add_photos(folder, photos + [src / "notes.txt"], max_photos=3)
        assert len(added) == 3 and len(notes) == 2  # one over the limit, one not a photo
        assert any("limit" in n for n in notes) and any("not a photo" in n for n in notes)

        added2, _ = extras.add_photos(extras.create_face(faces, "Sam"), [photos[0], photos[0]])
        assert sorted(added2) == ["p0.png", "p0_2.png"]  # same file twice: second gets a new name, nothing overwritten

        info = {f["name"]: f for f in extras.list_faces(faces, consent_ok=lambda f: f.name == "Sam")}
        assert info["Maya"]["photos"] == 3 and info["Maya"]["first"].suffix == ".png" and not info["Maya"]["consent"]
        assert info["Sam"]["consent"]

        extras.rename_face(faces, "Maya", "Maya2")
        assert (faces / "Maya2").is_dir() and not (faces / "Maya").exists()
        with pytest.raises(ValueError):
            extras.rename_face(faces, "Maya2", "Sam")  # target exists
        with pytest.raises(ValueError):
            extras.rename_face(faces, "Nope", "X")

        extras.delete_face(faces, "Maya2")
        assert not (faces / "Maya2").exists() and (faces / "Sam").exists()
        with pytest.raises(ValueError):
            extras.delete_face(faces, "..")  # must never reach outside the faces folder
        assert faces.exists() and src.exists()


# ---------- camera probe ----------
class FakeCam:
    """Accepts some sizes, delivers fixed fps; time only moves when frames are read."""

    MODES = {(1920, 1080): 30, (1280, 720): 60, (640, 360): 60}  # (w, h) -> best fps; other sizes are refused

    def __init__(self, clock):
        self.clock, self.w, self.h, self.fps = clock, 640, 480, 30

    def isOpened(self):
        return True

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self.want_w = value
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self.want_h = value
            if (self.want_w, value) in self.MODES:
                self.w, self.h = self.want_w, value
        elif prop == cv2.CAP_PROP_FPS:
            self.fps = value

    def get(self, prop):
        return self.w if prop == cv2.CAP_PROP_FRAME_WIDTH else self.h

    def read(self):
        self.clock["t"] += 1.0 / min(self.fps, self.MODES.get((self.w, self.h), 30))
        return True, None

    def release(self):
        pass


def test_probe_camera_reports_supported_sizes_with_measured_fps():
    clock = {"t": 0.0}
    caps = extras.probe_camera(lambda: FakeCam(clock), seconds=1.0, now=lambda: clock["t"])
    assert caps["1920x1080"] == pytest.approx(30, abs=1.5)  # asked for 60, camera only manages 30
    assert caps["1280x720"] == pytest.approx(60, abs=2.5)
    assert caps["640x360"] == pytest.approx(60, abs=2.5)
    assert "960x540" not in caps  # refused size is left out


def test_best_mode_falls_back_to_what_the_camera_can_do():
    caps = {"1920x1080": 30.0, "1280x720": 60.0}
    assert extras.best_mode(caps, "1920x1080", 24) == ("1920x1080", 24)  # fine as asked
    assert extras.best_mode(caps, "1920x1080", 60) == ("1280x720", 60)  # smaller size keeps the fps
    assert extras.best_mode({"1920x1080": 30.0}, "1920x1080", 60) == ("1920x1080", 30)  # else fewer fps
    assert extras.best_mode({}, "1920x1080", 60) == ("1920x1080", 60)  # never probed: keep the wish
    assert extras.best_mode(caps, "800x600", 30) == ("1920x1080", 30)  # unknown size treated from the top


# ---------- system check ----------
def test_system_check_names_what_is_missing_and_how_to_fix_it():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "faces").mkdir()
        paths = {"swapper": d / "inswapper_128.onnx", "enhancer": d / "GFPGANv1.4.onnx", "detector": d / "buffalo_l"}
        items = {i["name"]: i for i in extras.system_check(paths, ["CPUExecutionProvider"], [], False, d / "faces")}
        assert items["Graphics card"]["status"] == "warn"
        assert items["Swap model"]["status"] == "fail" and "models folder" in items["Swap model"]["fix"]
        assert items["Camera"]["status"] == "fail"
        assert items["Faces"]["status"] == "warn"
        assert items["Face enhancer model"]["status"] == "info"
        paths["swapper"].write_bytes(b"x")
        (d / "buffalo_l").mkdir()
        (d / "buffalo_l" / "det_10g.onnx").write_bytes(b"x")
        (d / "faces" / "me").mkdir()
        ok = {i["name"]: i for i in extras.system_check(paths, ["CUDAExecutionProvider"], ["Cam A"], True, d / "faces")}
        assert all(ok[n]["status"] == "ok" for n in ("Graphics card", "Swap model", "Face detection models", "Camera", "Faces"))
        text = extras.format_check(list(ok.values()))
        assert "[OK]" in text and "Cam A" in text


# ---------- auto-tune ----------
def test_pick_settings_chooses_the_biggest_picture_that_fits_and_scales_features():
    fast = {"swap_ms": 44, "detect_ms": 10, "frame_ms": {"1920x1080": 12, "1280x720": 8, "960x540": 6, "640x360": 4}}
    p = extras.pick_settings(fast)
    assert p["size"] == "1920x1080" and p["fps"] == 24 and p["smooth_mode"] is True
    assert p["detect_samples"] == 3 and p["det_size"] == 480
    slow = {"swap_ms": 90, "detect_ms": 120, "frame_ms": {"1920x1080": 60, "1280x720": 35, "960x540": 20, "640x360": 9}}
    s = extras.pick_settings(slow)
    assert s["size"] == "960x540"  # first size with per-frame work <= 55% of the 41.7 ms slot
    assert s["detect_samples"] == 2 and s["det_size"] == 320  # 3 readings would take 360 ms: too slow a cycle
    assert extras.pick_settings(dict(slow, detect_ms=200))["detect_samples"] == 1
    busy_gpu = dict(fast, detect_ms=50)  # detection slowed to 50 ms by the swap model sharing the GPU: still fine in the background
    assert extras.pick_settings(busy_gpu)["detect_samples"] == 3 and extras.pick_settings(busy_gpu)["det_size"] == 480
    capped = dict(fast, camera_caps={"1920x1080": 15.0, "1280x720": 30.0})
    assert extras.pick_settings(capped)["size"] == "1280x720"  # camera cannot do 1080p at 24
    quick_model = dict(fast, swap_ms=20)
    assert extras.pick_settings(quick_model)["smooth_mode"] is False  # model keeps up with every frame
    assert "Suggested" in extras.explain_tuning(fast, p)


# ---------- theme ----------
def test_apply_theme_sets_colours_and_text_size_and_switches_live():
    import tkinter as tk
    from tkinter import ttk

    for attempt in range(5):  # Windows sometimes fails to read Tk's own files when many windows were made in one process
        try:
            root = tk.Tk()
            break
        except tk.TclError as e:
            if "tcl" not in str(e).lower() or attempt == 4:
                raise
            import time
            time.sleep(0.4)
    root.withdraw()
    try:
        pal = extras.apply_theme(root, "dark")
        style = ttk.Style(root)
        assert style.lookup("TLabel", "foreground") == extras.PALETTES["dark"]["fg"]
        assert pal is extras.PALETTES["dark"]
        import tkinter.font as tkfont
        assert tkfont.nametofont("TkDefaultFont").cget("size") == 9
        extras.apply_theme(root, "light", large=True)
        assert style.lookup("TLabel", "foreground") == extras.PALETTES["light"]["fg"]
        assert tkfont.nametofont("TkDefaultFont").cget("size") == 11  # bigger text
        assert extras.apply_theme(root, "nonsense") is extras.PALETTES["dark"]  # unknown name: safe default
    finally:
        root.destroy()
