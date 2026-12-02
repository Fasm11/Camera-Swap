import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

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


def test_kps_filter_steadies_jitter_but_keeps_up_with_real_moves():
    base = np.array([[100, 100], [160, 100], [130, 130], [105, 160], [155, 160]], np.float32)
    rng = np.random.default_rng(0)
    f, cutoff = app.KpsFilter(), app.stability_to_cutoff(0.7)
    assert (f(base, 200, 0.0, cutoff) == base).all()  # first sample passes through
    f.reset()
    raw, out = [], []
    for i in range(300):  # 5 s at 60 Hz, face held still, detector noisy by 1.5 px
        noisy = base + rng.normal(0, 1.5, base.shape)
        filtered = f(noisy, 200, i / 60, cutoff)
        if i > 60:
            raw.append(np.abs(noisy - base).mean())
            out.append(np.abs(filtered - base).mean())
    assert np.mean(out) < 0.5 * np.mean(raw)  # jitter at least halved
    lag = []
    for i in range(18):  # face glides 120 px in 0.3 s
        target = base + [120 * (i + 1) / 18, 0]
        lag.append(np.abs(f(target, 200, 5 + (i + 1) / 60, cutoff) - target).mean())
    assert max(lag) < 15  # still follows a fast move closely
    for j in range(90):
        settled = f(target, 200, 5.3 + (j + 1) / 60, cutoff)
    assert np.abs(settled - target).mean() < 1  # and settles exactly


def test_stability_setting_maps_to_a_lower_cutoff_when_higher():
    assert app.stability_to_cutoff(0) > app.stability_to_cutoff(0.7) > app.stability_to_cutoff(1)
    assert app.stability_to_cutoff(5) == app.stability_to_cutoff(1)  # clamped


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
    on = type("E", (), {"cfg": {"use_obs": True, "fps": 60}})()
    off = type("E", (), {"cfg": {"use_obs": False, "fps": 60}})()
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
    e.cfg = dict(app.DEFAULTS, color_match=0, sharpen=0, enhance=False, smooth_mode=False, track_face=False)  # fake detector answers in frame coordinates
    e.detector = SimpleNamespace(get=lambda f: [face])
    e.swapper, e.source, e.enhancer = FakeSwapper(), None, None
    e.raw_on, e.swap_on, e.kps_filter, e.cm_state, e.last_bbox, e.since_full = False, True, app.KpsFilter(), {}, None, 0
    frame = np.full((720, 1280, 3), 50, np.uint8)
    out, remembered = e.process(frame, None, 0)
    x1, y1, x2, y2 = app.padded_box(face.bbox, 1280, 720)
    assert seen["shape"][:2] == (y2 - y1, x2 - x1)  # swapper never saw the whole frame
    assert np.allclose(seen["kps"], np.array([[320, 230], [380, 230], [350, 260], [325, 290], [375, 290]]) - [x1, y1])
    assert (out[y1:y2, x1:x2] == 60).all()
    assert (out[:y1] == 50).all() and (out[:, :x1] == 50).all() and (out[:, x2:] == 50).all()
    assert (frame == 50).all()  # the camera frame itself is never edited
    assert remembered is out


def test_paste_aligned_round_trips_the_aligned_face_back_into_place():
    from insightface.utils import face_align

    rng = np.random.default_rng(0)
    base = cv2_smooth(rng.integers(0, 255, (300, 300, 3), dtype=np.uint8))
    kps = np.array([[120, 120], [180, 120], [150, 150], [125, 185], [175, 185]], np.float32)
    fake, _ = face_align.norm_crop2(base, kps, 128)  # pretend the model returned the unchanged aligned face
    out = app.paste_aligned(base, fake, kps)
    inner = (slice(115, 195), slice(115, 185))  # well inside the feathered edge
    assert np.abs(out[inner].astype(int) - base[inner].astype(int)).mean() < 6
    assert np.abs(out[:20].astype(int) - base[:20].astype(int)).max() == 0  # far outside the pasted square: untouched


def cv2_smooth(img):
    import cv2

    return cv2.GaussianBlur(img, (0, 0), 6)


def test_paste_aligned_follows_the_face_when_it_moves():
    from insightface.utils import face_align

    base = cv2_smooth(np.random.default_rng(1).integers(0, 255, (300, 300, 3), dtype=np.uint8))
    kps = np.array([[120, 120], [180, 120], [150, 150], [125, 185], [175, 185]], np.float32)
    fake, _ = face_align.norm_crop2(base, kps, 128)
    white = np.full((128, 128, 3), 255, np.uint8)
    black = np.zeros((300, 300, 3), np.uint8)
    a = app.paste_aligned(black, white, kps)
    b = app.paste_aligned(black, white, kps + [40, 0])  # the face moved 40 px right since the model ran
    ca, cb = np.argwhere(a[:, :, 0] > 128).mean(0), np.argwhere(b[:, :, 0] > 128).mean(0)
    assert abs((cb[1] - ca[1]) - 40) < 3 and abs(cb[0] - ca[0]) < 3  # pasted face moved with it


def test_smooth_mode_never_shows_the_real_face_before_the_first_result_then_pastes():
    from types import SimpleNamespace

    UNSET = app.LatestWorker.UNSET

    class FakeWorker:
        def __init__(self, result=UNSET):
            self.result, self.submitted = result, None

        def submit(self, *job):
            self.submitted = job

    info = (np.array([[320, 230], [380, 230], [350, 260], [325, 290], [375, 290]], np.float32),
            np.array([300, 200, 400, 320], np.float32))
    e = app.Engine.__new__(app.Engine)
    e.cfg = dict(app.DEFAULTS, color_match=0, sharpen=0, enhance=False, smooth_mode=True, track_motion=False)
    e.det_worker, e.swap_worker, e.source, e.enhancer, e.cm_state = FakeWorker(), FakeWorker(), None, None, {}
    e.raw_on, e.swap_on = False, True
    frame = np.full((720, 1280, 3), 50, np.uint8)
    out, remembered = e.process(frame, None, 0)
    assert (out == 0).all() and remembered is None  # nothing detected yet: black, never the live face
    assert e.swap_worker.submitted is None
    e.det_worker.result = info
    out, remembered = e.process(frame, None, 0)
    assert (out == 0).all() and remembered is None  # face known but the model has not answered: still black
    assert e.swap_worker.submitted[0].shape[0] < 720  # the swap worker got a crop, not the whole frame
    e.swap_worker.result = np.full((128, 128, 3), 200, np.uint8)
    out, remembered = e.process(frame, None, 0)
    assert out[260, 350, 0] > 150 and remembered is out  # face area now shows the model's result
    assert (out[:100] == 50).all()  # rest of the picture is the live frame
    e.det_worker.result = None  # face left the picture: normal lost-face behaviour (raw feed by default)
    out, _ = e.process(frame, None, 0)
    assert out is frame


def test_find_face_picks_biggest_smooths_and_resets_when_lost():
    from types import SimpleNamespace

    small = SimpleNamespace(bbox=np.array([0, 0, 40, 40], np.float32), kps=np.zeros((5, 2), np.float32))
    big = SimpleNamespace(bbox=np.array([100, 100, 300, 300], np.float32), kps=np.full((5, 2), 150, np.float32))
    answers = [[small, big], [], [small]]
    e = app.Engine.__new__(app.Engine)
    e.cfg = dict(app.DEFAULTS, track_face=False)
    e.detector = SimpleNamespace(get=lambda f: answers.pop(0))
    e.last_bbox, e.since_full, e.kps_filter, e.cm_state = None, 0, app.KpsFilter(), {"stats": 1}
    kps, bbox = e.find_face(np.zeros((400, 400, 3), np.uint8))
    assert bbox[2] == 300 and np.allclose(kps, 150)  # the big face, not the small one
    assert e.kps_filter.x is not None and e.last_bbox is not None
    assert e.find_face(np.zeros((400, 400, 3), np.uint8)) is None  # no faces
    assert e.kps_filter.x is None and e.last_bbox is None and e.cm_state == {}  # tracking and colour state cleared


def test_latest_worker_runs_newest_job_only_and_reports_errors():
    import time

    ran = []

    def slow(v, extra):
        ran.append(v)
        time.sleep(0.05)
        return v * 10

    w = app.LatestWorker(slow)
    assert w.result is app.LatestWorker.UNSET  # no answer yet
    for v in (1, 2, 3, 4, 5):
        w.submit(v, "x")
    time.sleep(0.3)
    w.stop()
    assert ran[-1] == 5 and len(ran) < 5  # intermediate jobs were dropped, newest ran
    assert w.result == 50

    def boom():
        raise ValueError("model exploded")

    w2 = app.LatestWorker(boom)
    w2.submit()
    time.sleep(0.2)
    assert "model exploded" in w2.error
    w2.stop()


class BrightSquareDetector:
    """Finds the bright square in whatever image it is given, like a detector would find a face; records image sizes."""

    def __init__(self):
        self.shapes = []

    def get(self, img):
        self.shapes.append(img.shape[:2])
        ys, xs = np.where(img[:, :, 0] > 200)
        if len(xs) == 0:
            return []
        from types import SimpleNamespace
        x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
        return [SimpleNamespace(bbox=np.array([x1, y1, x2, y2], np.float32),
                                kps=np.array([[x1, y1], [x2, y1], [x1, y2]], np.float32))]


def _tracking_engine(track=True):
    e = app.Engine.__new__(app.Engine)
    e.cfg = dict(app.DEFAULTS, track_face=track)
    e.detector, e.last_bbox, e.since_full = BrightSquareDetector(), None, 0
    return e


def test_tracking_searches_near_last_face_and_returns_frame_coordinates():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[300:400, 600:700] = 255  # the "face"
    e = _tracking_engine()
    first = e.detect(frame)[0]
    assert e.detector.shapes[0] == (720, 1280)  # nothing known yet: full frame
    h, w = e.detector.shapes[1]
    assert h < 400 and w < 400  # then a crop around the found face, so landmarks come from a crop every time
    e.last_bbox = first.bbox
    second = e.detect(frame)[0]
    h, w = e.detector.shapes[-1]
    assert h < 400 and w < 400  # tracking: a crop around the last face
    assert len(e.detector.shapes) == 3  # no extra full-frame look
    assert np.allclose(second.bbox, first.bbox)  # still reported in full-frame coordinates
    assert np.allclose(second.kps, first.kps)


def test_tracking_falls_back_to_full_frame_when_face_moved_out_and_rechecks_periodically():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[300:400, 600:700] = 255
    e = _tracking_engine()
    e.last_bbox = np.array([100, 100, 200, 200], np.float32)  # face is no longer there
    assert len(e.detect(frame)) == 1
    assert (720, 1280) in e.detector.shapes and e.since_full == 0  # crop was empty, so a full-frame look found it
    e.last_bbox = np.array([600, 300, 700, 400], np.float32)
    e.since_full = app.FULL_CHECK_EVERY  # time for a full look
    before = len(e.detector.shapes)
    e.detect(frame)
    assert (720, 1280) in e.detector.shapes[before:]
    off = _tracking_engine(track=False)
    off.last_bbox = np.array([600, 300, 700, 400], np.float32)
    off.detect(frame)
    assert off.detector.shapes == [(720, 1280)]  # tracking off: always and only full frame


def _textured_frame(shift=(0.0, 0.0), angle=0.0, scale=1.0, size=(1280, 720)):
    """A fixed random texture, moved by a known similarity transform: a stand-in for a face moving in the picture."""
    base = np.random.default_rng(42).integers(0, 255, (size[1], size[0]), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 2.0)
    base = cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX)
    m = cv2.getRotationMatrix2D((640, 360), angle, scale)
    m[:, 2] += shift
    img = cv2.warpAffine(base, m, size, borderMode=cv2.BORDER_REFLECT)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), m


KPS0 = np.array([[560, 300], [720, 300], [640, 370], [575, 440], [705, 440]], np.float32)
BOX0 = np.array([500, 230, 780, 520], np.float32)


def test_face_tracker_follows_motion_with_subpixel_accuracy():
    f0, _ = _textured_frame()
    t = app.FaceTracker()
    assert not t.active
    t.start(f0, KPS0, BOX0)
    assert t.active and len(t.pts) >= 8
    worst = 0.0
    for i in range(1, 60):  # sway 40 px side to side, up to ~6 px per frame, with a slight turn and zoom
        ang, sc = 4 * np.sin(i / 9), 1 + 0.03 * np.sin(i / 13)
        frame, m = _textured_frame(shift=(40 * np.sin(i / 7), 15 * np.sin(i / 11)), angle=ang, scale=sc)
        assert t.update(frame)
        truth = cv2.transform(KPS0.reshape(-1, 1, 2), m).reshape(-1, 2)
        worst = max(worst, t.error(truth))
    assert worst < 1.5  # full-frame pixels, on a 1280 px wide picture


def test_face_tracker_is_steadier_than_noisy_detections_and_loses_track_on_a_cut():
    rng = np.random.default_rng(1)
    f0, _ = _textured_frame()
    t = app.FaceTracker()
    t.start(f0, KPS0, BOX0)
    det_err, trk_err, trk_out = [], [], []
    for i in range(1, 90):
        frame, m = _textured_frame(shift=(30 * np.sin(i / 8), 0))
        truth = cv2.transform(KPS0.reshape(-1, 1, 2), m).reshape(-1, 2)
        assert t.update(frame)
        if i % 3 == 0:  # a noisy detection arrives every third frame (it shares the GPU, so it is slow)
            noisy = truth + rng.normal(0, 2.5, truth.shape).astype(np.float32)
            t.correct(noisy, BOX0 + (truth[0] - KPS0[0]).tolist() * 2, 0.12)
            det_err.append(np.abs(noisy - truth).mean())
        if i > 10:
            trk_err.append(t.error(truth))
            trk_out.append(t.output()[0].copy())
    assert np.mean(trk_err) < 0.6 * np.mean(det_err)  # far less error than the detector's own noise
    other = cv2.cvtColor(np.random.default_rng(7).integers(0, 255, (720, 1280), dtype=np.uint8), cv2.COLOR_GRAY2BGR)
    assert t.update(other) is False and not t.active  # a different picture: track lost, reset


def test_track_info_starts_follows_and_snaps_back_to_a_far_detection():
    e = app.Engine.__new__(app.Engine)
    e.tracker, e.last_info = app.FaceTracker(), None
    f0, _ = _textured_frame()
    info = (KPS0.copy(), BOX0.copy())
    kps, box = e.track_info(f0, info)  # first frame: starts from the detection
    assert np.allclose(kps, KPS0, atol=0.01)
    f1, m = _textured_frame(shift=(25, 10))
    truth = cv2.transform(KPS0.reshape(-1, 1, 2), m).reshape(-1, 2)
    kps, _ = e.track_info(f1, info)  # same stale detection, face has moved: the tracker follows, the detection does not drag it back
    assert np.abs(kps - truth).mean() < 1.5
    far = (KPS0 + 300, BOX0 + 300)  # a "detection" in a completely different place
    kps, _ = e.track_info(f1, far)
    assert np.allclose(kps, KPS0 + 300, atol=0.5)  # too far from the track: trust the detector
    assert e.track_info(f1, None) is None and not e.tracker.active  # face gone: tracker reset


def test_face_mask_is_an_oval_with_a_faded_forehead():
    m = app.MASK128
    assert m.shape == (128, 128) and 0 <= m.min() and m.max() <= 1
    assert m[70, 64] > 0.95  # the middle of the face is fully the swapped face
    assert m[2, 2] < 0.01 and m[2, 125] < 0.01 and m[125, 2] < 0.01 and m[125, 125] < 0.01  # square corners are never shown
    assert m[6, 64] < 0.05 < m[60, 64]  # forehead edge fades out
    assert abs(float(m[70, 20]) - float(m[70, 108])) < 0.05  # symmetric left to right


def test_estimate_noise_tracks_real_noise_and_ignores_smooth_content():
    rng = np.random.default_rng(0)
    smooth = np.tile(np.linspace(0, 255, 200, dtype=np.float32), (200, 1))
    assert app.estimate_noise(smooth) < 0.5  # a clean gradient is not noise
    for sigma in (2.0, 5.0):
        noisy = np.clip(smooth + rng.normal(0, sigma, smooth.shape), 0, 255)
        assert app.estimate_noise(noisy) == pytest.approx(sigma, rel=0.2)
    assert app.estimate_noise(np.zeros((4, 4))) == 0.0  # too small to say


def test_paste_aligned_grain_adds_noise_only_in_the_face_and_zero_grain_adds_none():
    from insightface.utils import face_align

    base = cv2_smooth(np.random.default_rng(3).integers(0, 255, (300, 300, 3), dtype=np.uint8))
    kps = np.array([[120, 120], [180, 120], [150, 150], [125, 185], [175, 185]], np.float32)
    fake, _ = face_align.norm_crop2(base, kps, 128)
    clean = app.paste_aligned(base, fake, kps, grain=0.0)
    noisy = app.paste_aligned(base, fake, kps, grain=5.0)
    inner = (slice(120, 190), slice(120, 180))
    assert app.estimate_noise(cv2.cvtColor(noisy, cv2.COLOR_BGR2GRAY)[inner]) > 2 + app.estimate_noise(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)[inner])
    assert (noisy[:20] == base[:20]).all()  # outside the face nothing changes


def test_color_match_follows_a_real_lighting_change_fast_but_not_small_noise():
    rng = np.random.default_rng(0)
    base = np.full((120, 120, 3), 128, np.uint8)

    def out_tone(state, live_tone):
        live = np.clip(rng.normal(live_tone, 4, (60, 60, 3)), 0, 255).astype(np.uint8)
        fake = np.clip(rng.normal([190, 150, 110], 4, (60, 60, 3)), 0, 255).astype(np.uint8)
        o, s = base.copy(), base.copy()
        o[30:90, 30:90], s[30:90, 30:90] = live, fake
        app.color_match(s, o, [20, 20, 100, 100], 1.0, state)
        return s[40:80, 40:80].mean((0, 1))

    state = {}
    for _ in range(12):
        dim = out_tone(state, [90, 110, 130])
    for _ in range(6):  # a lamp is switched on: the live face is suddenly much brighter
        out = out_tone(state, [170, 195, 220])
    target = np.array([170, 195, 220], float)
    assert np.abs(out - target).mean() < 0.4 * np.abs(dim - target).mean()  # after 6 frames (a quarter second) it is most of the way there
    assert state.get("jumps", 0) >= 0  # bookkeeping exists
    slow = {}
    for _ in range(12):
        out_tone(slow, [90, 110, 130])
    before = dict(slow)
    out_tone(slow, [96, 116, 136])  # small wobble: must not trigger the fast mode
    assert slow.get("boost", 0) == 0 and before.get("boost", 0) == 0


def _synthetic_face():
    """A 300x300 crop: grey wall, skin oval with dark eyes and red lips, a blue mug on the right cheek, a skin-coloured hand patch."""
    skin = (140, 170, 215)  # BGR
    img = np.full((300, 300, 3), 110, np.uint8)
    rng = np.random.default_rng(0)
    face = np.zeros((300, 300), np.uint8)
    cv2.ellipse(face, (150, 160), (95, 120), 0, 0, 360, 255, -1)
    img[face > 0] = np.clip(rng.normal(skin, 4, (int((face > 0).sum()), 3)), 0, 255).astype(np.uint8)
    for cx in (115, 185):
        cv2.ellipse(img, (cx, 130), (14, 7), 0, 0, 360, (40, 40, 50), -1)  # eyes
    cv2.ellipse(img, (150, 212), (24, 9), 0, 0, 360, (90, 80, 170), -1)  # lips
    cv2.rectangle(img, (205, 150), (250, 225), (200, 60, 30), -1)  # a blue mug over the right cheek
    img[230:262, 90:130] = skin  # a hand-coloured patch low on the left (not detectable by colour)
    kps = np.array([[115, 130], [185, 130], [150, 165], [125, 212], [175, 212]], np.float32)
    return img, kps


def test_occlusion_alpha_puts_a_mug_in_front_but_keeps_eyes_lips_and_skin():
    img, kps = _synthetic_face()
    alpha = app.occlusion_alpha(img, kps)
    assert alpha.shape == (300, 300)
    assert alpha[185, 228] < 0.3  # the mug: keep the live picture there
    assert alpha[190, 95] > 0.9 and alpha[110, 150] > 0.9  # plain cheek and forehead: show the swapped face
    assert alpha[130, 115] > 0.8 and alpha[130, 185] > 0.8  # eyes are dark but protected
    assert alpha[212, 150] > 0.8  # lips are red but protected
    assert alpha[245, 110] > 0.8  # a skin-coloured hand is not detected: documented limit
    assert (app.occlusion_alpha(img, np.array([[100, 100], [103, 100], [101, 110], [99, 120], [103, 120]], np.float32)) == 1).all()  # tiny face: no guess


def test_occlusion_alpha_smooths_over_time_with_state():
    img, kps = _synthetic_face()
    clean = img.copy()
    clean[150:226, 205:251] = (140, 170, 215)  # no mug
    state = {}
    for _ in range(6):
        app.occlusion_alpha(img, kps, state)  # the mug has been there a while
    one_frame_without = app.occlusion_alpha(clean, kps, state)  # one frame where it looks gone
    fresh = app.occlusion_alpha(clean, kps)
    assert one_frame_without[185, 228] < fresh[185, 228] - 0.2  # history keeps it from popping back at once


def test_enhanced_face_follows_the_face_when_it_moves_and_zero_strength_is_noop():
    base = np.zeros((400, 400, 3), np.uint8)
    kps = app.FFHQ_512 * 0.5 + np.array([60, 70], np.float32)
    white = np.full((512, 512, 3), 255, np.uint8)
    img = base.copy()
    app.paste_enhanced(img, white, kps, 0)
    assert (img == 0).all()
    a, b = base.copy(), base.copy()
    app.paste_enhanced(a, white, kps, 1.0)
    app.paste_enhanced(b, white, kps + [50, 20], 1.0)  # the face moved since the enhancer ran
    ca, cb = np.argwhere(a[:, :, 0] > 128).mean(0), np.argwhere(b[:, :, 0] > 128).mean(0)
    assert abs((cb[1] - ca[1]) - 50) < 3 and abs((cb[0] - ca[0]) - 20) < 3
    assert (a[:20] == 0).all()  # far from the face: untouched


def test_smooth_mode_enhancer_runs_in_the_background_and_sharpens_until_it_answers():
    from types import SimpleNamespace

    UNSET = app.LatestWorker.UNSET

    class FakeWorker:
        def __init__(self, result=UNSET):
            self.result, self.submitted = result, None

        def submit(self, *job):
            self.submitted = job

    info = (np.array([[320, 230], [380, 230], [350, 260], [325, 290], [375, 290]], np.float32),
            np.array([300, 200, 400, 320], np.float32))
    e = app.Engine.__new__(app.Engine)
    e.cfg = dict(app.DEFAULTS, color_match=0, sharpen=0, enhance=True, enhance_strength=1.0, smooth_mode=True,
                 track_motion=False, grain_match=0)
    e.det_worker = FakeWorker(info)
    e.swap_worker = FakeWorker(np.full((128, 128, 3), 120, np.uint8))
    e.enh_worker, e.enhancer, e.source, e.cm_state = FakeWorker(), object(), None, {}
    e.raw_on, e.swap_on = False, True
    frame = np.full((720, 1280, 3), 50, np.uint8)
    out, _ = e.process(frame, None, 0)
    assert e.enh_worker.submitted is not None  # the face went to the enhancer thread
    before = out[260, 350, 0]
    e.enh_worker.result = np.full((512, 512, 3), 255, np.uint8)  # the enhancer answered
    out, _ = e.process(frame, None, 0)
    assert out[260, 350, 0] > before + 40  # its result is now placed on the face
    e.enh_worker.result = None  # alignment failed: no crash, plain output
    e.process(frame, None, 0)


def test_occlusion_setting_blends_the_live_picture_back_in_front():
    from types import SimpleNamespace

    UNSET = app.LatestWorker.UNSET

    class FakeWorker:
        def __init__(self, result=UNSET):
            self.result = result

        def submit(self, *job):
            pass

    img, kps = _synthetic_face()
    frame = np.full((600, 600, 3), 90, np.uint8)
    frame[100:400, 100:400] = img  # the synthetic face sits in the big frame
    bbox = np.array([105, 40, 295, 280], np.float32) + 100
    info = (kps + 100, bbox)
    e = app.Engine.__new__(app.Engine)
    e.cfg = dict(app.DEFAULTS, color_match=0, sharpen=0, enhance=False, smooth_mode=True, track_motion=False, grain_match=0, occlusion=True)
    e.det_worker, e.swap_worker = FakeWorker(info), FakeWorker(np.full((128, 128, 3), 255, np.uint8))
    e.enhancer, e.enh_worker, e.source, e.cm_state = None, None, None, {}
    e.raw_on, e.swap_on = False, True
    out, _ = e.process(frame, None, 0)
    assert tuple(out[285, 328]) == tuple(frame[285, 328])  # the mug stays the live mug
    assert out[290, 250, 0] > 230  # plain cheek: the white "swapped face"


def test_pacer_spaces_frames_evenly_and_never_bursts_to_catch_up():
    clock = {"t": 100.0}

    def now():  # a real clock moves on by itself; the pacer's last-milliseconds busy-wait relies on that
        clock["t"] += 0.0001
        return clock["t"]

    p = app.Pacer(24, now=now, sleep=lambda s: clock.__setitem__("t", clock["t"] + s))
    slots = []
    for work in (0.005, 0.030, 0.001, 0.010):  # processing times shorter than the 41.7 ms slot
        p.wait()
        slots.append(clock["t"])
        clock["t"] += work
    gaps = np.diff(slots)
    assert np.allclose(gaps, 1 / 24, atol=0.004)  # even, whatever the work took
    assert p.late == 0
    p.wait()
    clock["t"] += 0.200  # one very slow frame (5 slots)
    assert p.wait() is True and p.late == 1
    first, second = clock["t"], None
    clock["t"] += 0.001
    p.wait()
    second = clock["t"]
    assert second - first >= 1 / 24 - 0.004  # after falling behind: back to normal spacing, no burst of quick frames


def test_average_samples_cuts_detector_noise_and_ignores_a_different_face():
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    truth_k = np.array([[100, 100], [160, 100], [130, 130], [105, 160], [155, 160]], np.float32)
    truth_b = np.array([80, 70, 180, 190], np.float32)
    e = app.Engine.__new__(app.Engine)
    e.cfg = dict(app.DEFAULTS, detect_samples=3)
    e._detect_near = lambda frame, bb: [SimpleNamespace(bbox=truth_b + rng.normal(0, 1.5, 4).astype(np.float32),
                                                        kps=truth_k + rng.normal(0, 1.5, (5, 2)).astype(np.float32))]
    single, averaged = [], []
    for _ in range(200):
        k0 = truth_k + rng.normal(0, 1.5, (5, 2)).astype(np.float32)
        k, b = e.average_samples(None, k0, truth_b)
        single.append(np.abs(k0 - truth_k).mean())
        averaged.append(np.abs(k - truth_k).mean())
    assert np.mean(averaged) < 0.8 * np.mean(single)  # three readings are steadier than one
    other = SimpleNamespace(bbox=np.array([600, 600, 700, 700], np.float32), kps=truth_k + 500)
    e._detect_near = lambda frame, bb: [other]  # only a different face is found nearby
    k, b = e.average_samples(None, truth_k, truth_b)
    assert np.allclose(k, truth_k) and np.allclose(b, truth_b)  # not mixed in


def test_stable_preset_only_uses_real_settings_with_right_types():
    for key, value in app.STABLE_24.items():
        assert key in app.DEFAULTS and type(value) is type(app.DEFAULTS[key])
    assert app.STABLE_24["fps"] == 24


def test_preset_roundtrip_ignores_bad_keys_and_types():
    cfg = dict(app.DEFAULTS, sharpen=1.2, color_match=0.2, stabilize=False)
    preset = app.preset_from(cfg)
    assert set(preset) == set(app.PRESET_KEYS)
    other = dict(app.DEFAULTS)
    assert app.apply_preset(other, preset)
    assert other["sharpen"] == 1.2 and other["color_match"] == 0.2 and other["stabilize"] is False
    safe = dict(app.DEFAULTS)
    assert not app.apply_preset(safe, {"sharpen": "lots", "hotkey_swap": "f1", "nope": 1})  # wrong type, not a look key, unknown
    assert safe == app.DEFAULTS


def test_tray_icon_is_a_drawn_image():
    img = app.make_tray_icon()
    assert img.size == (64, 64) and img.getbbox() is not None


def _fake_zip(entries):
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_download_update_replaces_changed_top_level_files_only(monkeypatch):
    zipped = _fake_zip({
        "Camera-Swap-main/app.py": "new code",
        "Camera-Swap-main/VERSION": "9.9\n",
        "Camera-Swap-main/faces/.gitkeep": "",  # a folder entry: must be skipped
        "Camera-Swap-main/../evil.txt": "x",  # path trick: must be skipped
        "Camera-Swap-main/a\\b.txt": "x",  # backslash name: must be skipped
    })
    monkeypatch.setattr(app.urllib.request, "urlopen", lambda url, timeout=0: type("R", (), {"read": lambda s: zipped})())
    with tempfile.TemporaryDirectory() as d:
        dest = Path(d)
        (dest / "app.py").write_text("old code")
        (dest / "settings.json").write_text("mine")
        (dest / "models").mkdir()
        (dest / "models" / "m.onnx").write_text("model")
        assert sorted(app.download_update(dest)) == ["VERSION", "app.py"]
        assert (dest / "app.py").read_text() == "new code"
        assert (dest / "settings.json").read_text() == "mine"  # user files untouched
        assert (dest / "models" / "m.onnx").read_text() == "model"
        assert not (dest / "faces").exists() and not (dest.parent / "evil.txt").exists()
        assert app.download_update(dest) == []  # second run: already current


def test_download_update_refuses_a_zip_without_app_py(monkeypatch):
    import pytest

    zipped = _fake_zip({"Camera-Swap-main/README.md": "hi"})
    monkeypatch.setattr(app.urllib.request, "urlopen", lambda url, timeout=0: type("R", (), {"read": lambda s: zipped})())
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError):
            app.download_update(Path(d))
        assert list(Path(d).iterdir()) == []  # nothing written


def test_color_match_state_smooths_stats_over_time_so_colour_does_not_pump():
    rng = np.random.default_rng(0)
    orig = np.full((120, 120, 3), 128, np.uint8)

    def pair(live_tone):
        live = np.clip(rng.normal(live_tone, 6, (60, 60, 3)), 0, 255).astype(np.uint8)
        fake = np.clip(rng.normal([190, 150, 110], 6, (60, 60, 3)), 0, 255).astype(np.uint8)
        o, s = orig.copy(), orig.copy()
        o[30:90, 30:90], s[30:90, 30:90] = live, fake
        return s, o

    def result(state, tone):
        s, o = pair(tone)
        app.color_match(s, o, [20, 20, 100, 100], 1.0, state)
        return s[40:80, 40:80].mean((0, 1))

    state = {}
    for _ in range(10):
        steady = result(state, [130, 160, 190])
    spiked = result(state, [60, 90, 120])  # one frame where the live tone reads very differently
    fresh = result({}, [60, 90, 120])
    # with history the output moves only part of the way toward the odd frame; without it, all the way
    assert np.abs(spiked - steady).sum() < 0.4 * np.abs(fresh - steady).sum()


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
