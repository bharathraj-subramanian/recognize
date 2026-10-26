"""v2 face probe plumbing: crop capping and scoring maths (no model download)."""
import numpy as np
from PIL import Image

from idv.workers import face


def test_cap_crop_shrinks_large_crops_only():
    assert face.cap_crop(Image.new("RGB", (400, 400))).size == (160, 160)
    small = Image.new("RGB", (120, 120))
    assert face.cap_crop(small) is small                      # smaller than the cap: untouched, as in training
    assert face.cap_crop(Image.new("RGB", (300, 300)), cap=100).size == (100, 100)


def test_probe_features_dispatch_follows_the_probe_version(monkeypatch):
    seen = {}
    monkeypatch.setattr(face, "clip_layer_features", lambda imgs, layers: seen.setdefault("v2", (imgs[0].size, layers)) and np.zeros((1, 3)))
    monkeypatch.setattr(face, "clip_features", lambda imgs: seen.setdefault("v1", True) and np.zeros((1, 3)))
    crop = Image.new("RGB", (500, 500))
    face.probe_features(crop, {"version": "2", "layers": [12, 24], "crop_cap": 160})
    face.probe_features(crop, {"version": "1"})
    assert seen["v2"] == ((160, 160), [12, 24]) and seen["v1"] is True


def test_probe_p_applies_standardisation_then_platt():
    probe = {"mean": [1.0, 0.0], "std": [2.0, 1.0], "coef": [1.0, -0.5], "intercept": 0.1, "platt_a": 2.0, "platt_b": -0.3}
    p = face.probe_p(np.array([[3.0, 2.0]]), probe)           # z = (3-1)/2*1 + (2-0)/1*-0.5 + 0.1 = 0.1 ; p = sigmoid(2*0.1-0.3)
    assert np.allclose(p, 1 / (1 + np.exp(0.1)), atol=1e-9)
