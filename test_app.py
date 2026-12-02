import json
import tempfile
from pathlib import Path

import numpy as np

import app


def test_mean_identity_is_unit_and_between_inputs():
    a, b = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    m = app.mean_identity([a * 5, b * 2])
    assert abs(np.linalg.norm(m) - 1) < 1e-9
    assert np.allclose(m, [2**-0.5, 2**-0.5, 0])


def test_settings_defaults_overlay_and_bad_values_ignored():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "s.json"
        assert app.load_settings(p) == app.DEFAULTS  # missing file
        p.write_text(json.dumps({"grace_seconds": 1.5, "lost_face": 7, "junk": 1}))
        cfg = app.load_settings(p)
        assert cfg["grace_seconds"] == 1.5
        assert cfg["lost_face"] == "raw"  # wrong type ignored
        assert "junk" not in cfg
        app.save_settings(cfg, p)
        assert app.load_settings(p) == cfg
        p.write_text("not json")
        assert app.load_settings(p) == app.DEFAULTS


def test_sharpen_region_only_touches_box_and_off_is_noop():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, 50:] = 100  # a soft vertical edge inside the box
    orig = img.copy()
    app.sharpen_region(img, [0, 0, 0, 0], 0.5)  # tiny box: skipped
    app.sharpen_region(img, [10, 10, 90, 90], 0)  # off
    assert (img == orig).all()
    app.sharpen_region(img, [10, 10, 90, 90], 1.0)
    assert not (img[10:90, 10:90] == orig[10:90, 10:90]).all()
    assert (img[:10] == orig[:10]).all() and (img[:, :10] == orig[:, :10]).all()


class IdentitySession:  # stands in for GFPGAN: returns its input unchanged
    def get_inputs(self):
        return [type("I", (), {"name": "in"})()]

    def run(self, _, feeds):
        return [feeds["in"]]


class BrightSession(IdentitySession):  # pretends the enhancer made everything white
    def run(self, _, feeds):
        return [np.ones_like(feeds["in"])]


def _gradient_frame():
    x = np.linspace(0, 255, 640, dtype=np.uint8)
    return np.tile(x[None, :, None], (480, 1, 3)).copy()


def test_enhance_face_identity_model_keeps_picture_and_strength_zero_is_noop():
    frame = _gradient_frame()
    orig = frame.copy()
    kps = app.FFHQ_512 * 0.5 + np.array([200, 100], np.float32)  # a 256px face placed in the frame
    app.enhance_face(IdentitySession(), frame, kps, 0)
    assert (frame == orig).all()
    app.enhance_face(IdentitySession(), frame, kps, 1.0)
    assert np.abs(frame.astype(int) - orig.astype(int)).max() <= 3  # only resampling error


def test_enhance_face_blends_only_around_the_face():
    frame = _gradient_frame()
    orig = frame.copy()
    kps = app.FFHQ_512 * 0.5 + np.array([200, 100], np.float32)
    app.enhance_face(BrightSession(), frame, kps, 1.0)
    assert (frame[:, :40] == orig[:, :40]).all()  # far from the face: untouched
    assert frame[200:260, 300:340].mean() > orig[200:260, 300:340].mean() + 20  # face area brightened


def test_latest_frame_skips_stale_frames():
    import time

    class FastCam:  # produces frame numbers much faster than the consumer reads
        n = 0

        def read(self):
            time.sleep(0.002)
            FastCam.n += 1
            return True, FastCam.n

    r = app.LatestFrame(FastCam())
    first = r.get()
    time.sleep(0.2)  # slow consumer
    second = r.get()
    r.stop()
    assert second - first > 20  # a queue would have returned first + 1
    assert app.LatestFrame(type("Dead", (), {"read": lambda s: (False, None)})()).get(0.05) is None


def test_smooth_kps_damps_jitter_but_follows_real_moves():
    prev = np.array([[100, 100]] * 5, np.float32)
    assert (app.smooth_kps(None, prev, 200) == prev).all()
    jitter = app.smooth_kps(prev, prev + 1.0, 200)  # 1 px wobble on a 200 px face
    assert 0 < np.abs(jitter - prev).max() < 1.0  # only part of the wobble passes
    big = app.smooth_kps(prev, prev + 40.0, 200)  # real head move
    assert np.allclose(big, prev + 40.0)


def test_color_match_moves_swapped_face_toward_live_tone_only_where_swapped():
    rng = np.random.default_rng(0)
    orig = np.full((120, 120, 3), 128, np.uint8)
    live = np.clip(rng.normal([130, 160, 190], 6, (60, 60, 3)), 0, 255).astype(np.uint8)  # warm skin
    fake = np.clip(rng.normal([190, 150, 110], 6, (60, 60, 3)), 0, 255).astype(np.uint8)  # cool tone
    orig[30:90, 30:90] = live
    swapped = orig.copy()
    swapped[30:90, 30:90] = fake
    before = np.abs(swapped[40:80, 40:80].mean((0, 1)) - live[10:50, 10:50].mean((0, 1))).sum()
    app.color_match(swapped, orig, [20, 20, 100, 100], 1.0)
    after = np.abs(swapped[40:80, 40:80].mean((0, 1)) - live[10:50, 10:50].mean((0, 1))).sum()
    assert after < before / 3
    assert (swapped[:15] == 128).all()  # background untouched
    clean = swapped.copy()
    app.color_match(clean, orig, [20, 20, 100, 100], 0)
    assert (clean == swapped).all()  # strength 0 is a no-op


def test_blurry_photo_is_used_with_a_note_and_limit_still_applies():
    import cv2

    class OneFace:
        def get(self, img):
            return [type("F", (), {"embedding": np.array([1.0, 2.0, 3.0])})()]

    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        cv2.imwrite(str(folder / "flat.png"), np.full((64, 64, 3), 128, np.uint8))  # zero sharpness
        source, notes = app.load_face_set(folder, OneFace())
        assert source is not None  # was rejected before
        assert len(notes) == 1 and "blurry" in notes[0] and "used anyway" in notes[0]
        for i in range(app.MAX_PHOTOS + 1):
            cv2.imwrite(str(folder / f"p{i:02d}.png"), np.full((64, 64, 3), 128, np.uint8))
        _, notes = app.load_face_set(folder, OneFace())
        assert sum("photo limit" in n for n in notes) == 2  # 12 photos, 10 used


def test_debug_info_has_facts_and_hides_face_name():
    cfg = dict(app.DEFAULTS, face="Secret Person")
    text = app.debug_info(cfg, "swap 28 fps", "Traceback: boom")
    assert "Secret Person" not in text
    for needle in ("Python:", "onnxruntime", "Settings:", "swap 28 fps", "Traceback: boom"):
        assert needle in text
    assert "Last error: -" in app.debug_info(cfg, "", "")
    err = f'File "{Path.home()}\\x\\app.py", line 1'
    assert str(Path.home()) not in app.debug_info(cfg, "", err)


def test_is_newer_compares_numbers_not_text():
    assert app.is_newer("1.10", "1.9")  # text compare would say no
    assert app.is_newer("2.0", "1.9.9")
    assert not app.is_newer("1.1", "1.1")
    assert not app.is_newer("1.0", "1.1")
    assert not app.is_newer("<html>404</html>", "1.1")  # junk from a bad page is ignored
    assert not app.is_newer("", "1.1")


def test_version_file_is_valid_and_read():
    assert app.is_newer(app.VERSION, "0")  # VERSION file parses and is above the "0" fallback


def test_camera_list_hides_our_own_virtual_camera():
    names = [n for _, n in app.camera_list()]
    assert names  # at least the fallback list
    assert not any("virtual camera" in n.lower() for n in names)


def test_virtual_camera_is_optional(monkeypatch):
    def no_obs(*a, **k):
        raise RuntimeError("virtual camera output could not be started")

    monkeypatch.setattr(app.pyvirtualcam, "Camera", no_obs)
    on = type("E", (), {"cfg": {"use_obs": True}})()
    off = type("E", (), {"cfg": {"use_obs": False}})()
    assert app.Engine.try_open_cam(on, 0) is None  # OBS missing: no crash, window-only mode
    assert app.Engine.try_open_cam(off, 0) is None


def test_padded_box_grows_and_clips():
    assert app.padded_box([100, 100, 200, 200], 1000, 1000) == (40, 40, 260, 260)
    assert app.padded_box([0, 0, 50, 50], 60, 60) == (0, 0, 60, 60)  # clipped to the frame


def test_process_swaps_only_inside_a_crop_with_shifted_landmarks():
    from types import SimpleNamespace

    seen = {}

    class FakeSwapper:
        def get(self, img, face, source, paste_back):
            seen["shape"], seen["kps"] = img.shape, face.kps.copy()
            return img + 10  # visible change, same size as the crop it was given

    face = SimpleNamespace(bbox=np.array([300, 200, 400, 320], np.float32),
                           kps=np.array([[320, 230], [380, 230], [350, 260], [325, 290], [375, 290]], np.float32))
    e = app.Engine.__new__(app.Engine)  # skip model loading
    e.cfg = dict(app.DEFAULTS, color_match=0, sharpen=0, enhance=False)
    e.detector = SimpleNamespace(get=lambda f: [face])
    e.swapper, e.source, e.enhancer = FakeSwapper(), None, None
    e.raw_on, e.swap_on, e.prev_kps = False, True, None
    frame = np.full((720, 1280, 3), 50, np.uint8)
    out, remembered = e.process(frame, None, 0)
    x1, y1, x2, y2 = app.padded_box(face.bbox, 1280, 720)
    assert seen["shape"][:2] == (y2 - y1, x2 - x1)  # swapper never saw the whole frame
    assert np.allclose(seen["kps"], np.array([[320, 230], [380, 230], [350, 260], [325, 290], [375, 290]]) - [x1, y1])
    assert (out[y1:y2, x1:x2] == 60).all()
    assert (out[:y1] == 50).all() and (out[:, :x1] == 50).all() and (out[:, x2:] == 50).all()
    assert (frame == 50).all()  # the camera frame itself is never edited
    assert remembered is out


def test_consent_resets_when_photos_change():
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        (folder / "a.jpg").write_bytes(b"x")
        assert not app.has_consent(folder)
        app.save_consent(folder)
        assert app.has_consent(folder)
        (folder / "b.png").write_bytes(b"y")
        assert not app.has_consent(folder)
        assert json.loads((folder / ".consent.json").read_text()).keys() == {"a.jpg"}
