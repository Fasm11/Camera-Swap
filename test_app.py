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
