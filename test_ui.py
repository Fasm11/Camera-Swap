"""Builds the real window (hidden) with every file and dialog redirected, so a test can never touch the user's
settings or faces, or pop up a box that waits for a click."""
import json
import tempfile
from pathlib import Path

import cv2
import keyboard
import numpy as np
import pytest

import app


def test_every_setting_row_has_a_default_and_a_valid_default_value():
    keys = [s["key"] for s in app.SETTING_ROWS]
    assert len(keys) == len(set(keys))  # no setting listed twice
    for spec in app.SETTING_ROWS:
        assert spec["page"] in ("Picture", "Stability", "App")
        assert spec["key"] in app.DEFAULTS
        assert app.parse_setting(spec, app.DEFAULTS[spec["key"]]) == app.DEFAULTS[spec["key"]]


def test_parse_setting_clamps_numbers_and_rejects_bad_choices_and_hotkeys():
    row = {s["key"]: s for s in app.SETTING_ROWS}
    assert app.parse_setting(row["sharpen"], "9") == 2.0 and app.parse_setting(row["sharpen"], -3) == 0.0
    assert app.parse_setting(row["fps"], "30") == 30 and isinstance(app.parse_setting(row["fps"], "30"), int)
    with pytest.raises(ValueError):
        app.parse_setting(row["fps"], "45")  # not an offered frame rate
    with pytest.raises(ValueError):
        app.parse_setting(row["theme"], "purple")
    with pytest.raises(ValueError):
        app.parse_setting(row["sharpen"], "lots")
    assert app.parse_setting(row["hotkey_swap"], " F7 ") == "f7"
    with pytest.raises(ValueError):
        app.parse_setting(row["hotkey_swap"], "notakey123")
    assert app.parse_setting(row["mirror"], True) is True


def _retry_tk(make, tries=5):
    """Creating many Tk windows in one test process sometimes fails on Windows with 'couldn't read file ...tcl' even
    though the file exists (a file-access hiccup, not an app bug). The real app opens one window once, so only tests retry."""
    import time
    import tkinter

    for attempt in range(tries):
        try:
            return make()
        except tkinter.TclError as e:
            if "tcl" not in str(e).lower() or attempt == tries - 1:  # init.tcl, tk.tcl, tcl_findLibrary: all the same hiccup
                raise
            time.sleep(0.4)


@pytest.fixture
def window(monkeypatch):
    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    faces = root / "faces"
    faces.mkdir()
    settings = root / "settings.json"
    monkeypatch.setattr(app, "FACES_DIR", faces)
    monkeypatch.setattr(app, "load_settings", lambda path=settings: _load(path))
    monkeypatch.setattr(app, "save_settings", lambda cfg, path=settings: path.write_text(json.dumps(cfg)))
    shown = {"errors": [], "info": [], "texts": []}
    monkeypatch.setattr(app.messagebox, "showerror", lambda *a, **k: shown["errors"].append(a))
    monkeypatch.setattr(app.messagebox, "showinfo", lambda *a, **k: shown["info"].append(a))
    monkeypatch.setattr(app.App, "show_text", lambda self, title, text: shown["texts"].append((title, text)))
    monkeypatch.setattr(app.App, "setup_tray", lambda self: None)  # no tray thread in tests
    monkeypatch.setattr(app.App, "check_update", lambda self: None)  # no network thread poking Tk while the next test starts
    monkeypatch.setattr(app, "camera_list", lambda: [(0, "Test Camera")])
    win = _retry_tk(app.App)
    win.root.withdraw()
    yield win, faces, settings, shown
    keyboard.unhook_all()
    win.root.destroy()
    tmp.cleanup()


def _load(path):
    cfg = dict(app.DEFAULTS)
    try:
        cfg.update({k: v for k, v in json.loads(Path(path).read_text()).items() if k in app.DEFAULTS})
    except (OSError, ValueError):
        pass
    return cfg


def _photo(path):
    cv2.imwrite(str(path), np.full((40, 30, 3), 150, np.uint8))


def test_window_builds_with_every_setting_and_applies_changes_and_theme(window):
    win, faces, settings, shown = window
    assert set(win.vars) == {s["key"] for s in app.SETTING_ROWS}
    win.vars["sharpen"].set(1.4)
    win.vars["theme"].set("light")
    win.vars["large_text"].set(True)
    win.vars["fps"].set("30")
    assert win.apply_settings() is True
    assert win.cfg["sharpen"] == 1.4 and win.cfg["fps"] == 30 and win.cfg["theme"] == "light"
    saved = json.loads(settings.read_text())
    assert saved["sharpen"] == 1.4 and saved["large_text"] is True  # written to the (temporary) settings file
    from tkinter import ttk
    assert ttk.Style(win.root).lookup("TLabel", "foreground") == app.extras.PALETTES["light"]["fg"]  # theme switched live
    win.vars["sharpen"].set("lots")
    assert win.apply_settings() is False and shown["errors"]  # a bad value is reported, not saved
    assert win.cfg["sharpen"] == 1.4


def test_stable_preset_button_sets_the_steady_values_and_syncs_the_screen(window):
    win, *_ = window
    win.cfg.update(fps=60, detect_samples=1, stability=0.2)
    win.sync_vars()
    win.apply_stable_preset()
    assert win.cfg["fps"] == 24 and win.cfg["detect_samples"] == 3
    assert win.vars["fps"].get() == "24" and win.vars["detect_samples"].get() == "3"


def test_faces_screen_lists_thumbnails_and_new_add_rename_delete_work(window, monkeypatch, tmp_path):
    win, faces, settings, shown = window
    maya = faces / "Maya"
    maya.mkdir()
    _photo(maya / "a.png")
    win.open_faces()
    win.root.update()
    assert win.faces_tree.get_children() == ("Maya",)
    assert win.faces_tree.item("Maya", "values")[0] in (1, "1") and len(win.thumbs) == 1

    monkeypatch.setattr(app.simpledialog, "askstring", lambda *a, **k: "Sam")
    win.face_new()
    assert (faces / "Sam").is_dir() and set(win.faces_tree.get_children()) == {"Maya", "Sam"}

    src = tmp_path / "extra.png"
    _photo(src)
    monkeypatch.setattr(app.filedialog, "askopenfilenames", lambda *a, **k: [str(src)])
    win.faces_tree.selection_set("Sam")
    win.face_add()
    assert (faces / "Sam" / "extra.png").exists()

    win.cfg["presets"]["Maya"] = {"sharpen": 1.0}
    win.cfg["face"] = "Maya"
    win.faces_tree.selection_set("Maya")
    monkeypatch.setattr(app.simpledialog, "askstring", lambda *a, **k: "Maya2")
    win.face_rename()
    assert (faces / "Maya2").is_dir() and not (faces / "Maya").exists()
    assert "Maya2" in win.cfg["presets"] and win.cfg["face"] == "Maya2"  # preset and last-used face follow the new name

    win.faces_tree.selection_set("Maya2")
    monkeypatch.setattr(app.messagebox, "askyesno", lambda *a, **k: False)
    win.face_delete()
    assert (faces / "Maya2").exists()  # said no: nothing deleted
    monkeypatch.setattr(app.messagebox, "askyesno", lambda *a, **k: True)
    win.face_delete()
    assert not (faces / "Maya2").exists() and "Maya2" not in win.cfg["presets"]
    win.faces_tree.selection_set("Sam")
    win.face_use()
    assert win.face.get() == "Sam"


def test_system_check_and_first_run_show_text_once_and_remember(window):
    win, faces, settings, shown = window
    win.show_system_check()
    title, text = shown["texts"][-1]
    assert title == "System check" and "Swap model" in text and "Camera" in text and "Test Camera" in text
    assert win.cfg["setup_done"] is False
    win.first_run()
    assert win.cfg["setup_done"] is True and json.loads(settings.read_text())["setup_done"] is True


def test_probe_result_is_remembered_per_camera_and_unprobed_cameras_keep_the_wish(window, monkeypatch):
    win, faces, settings, shown = window
    monkeypatch.setattr(app.extras, "probe_camera", lambda open_cap: {"1280x720": 60.0, "1920x1080": 30.0})
    win.cfg.update(size="1920x1080", fps=60)
    win._probe_camera(0)  # runs the same code as the button, without a thread
    win.root.update()
    assert win.cfg["camera_caps"]["0"] == {"1280x720": 60.0, "1920x1080": 30.0}
    title, text = shown["texts"][-1]
    assert title == "Camera probe" and "this camera cannot" in text and "1280x720 at 60 fps" in text
    assert json.loads(settings.read_text())["camera_caps"]["0"]["1280x720"] == 60.0  # saved for next time
