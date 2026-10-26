"""Rotation robustness of face.detect(): a rotated face must come back upright (within 20 deg of the upright original).
Real models and held-out sample faces; skipped where they are not available. The full gate is eval/train_orientation.py
(316 held-out faces x 10 angles, every angle >= 95%: see eval/reports/orientation_metrics.txt)."""
from pathlib import Path

import pytest

from idv import models
from idv.workers import face

ROOT = Path(__file__).resolve().parent.parent
FACES = sorted((ROOT / "data" / "eval_samples" / "faces_gan" / "real").glob("*.jpg"))[:3]


def wrap(a: float) -> float:
    return (a + 180) % 360 - 180


@pytest.fixture(scope="module")
def ready():
    if not FACES or models.face_stack() is None or face.load_orientation_head() is None:
        pytest.skip("face models, orientation head or sample faces not available")


@pytest.mark.parametrize("angle", [45, 90, 180, -150])
def test_rotated_face_is_turned_back_upright(ready, angle):
    from PIL import Image
    for f in FACES:
        im = Image.open(f).convert("RGB")
        o0 = face.detect(im)
        o = face.detect(im.rotate(angle, resample=Image.BICUBIC, expand=True))
        assert o0 is not None and o is not None, f"{f.name}: no face at {angle} deg"
        assert abs(wrap(angle + o.rotation - o0.rotation)) <= 20, f"{f.name} at {angle}: rotation {o.rotation}"


def test_exif_orientation_is_honoured(ready, tmp_path):
    from PIL import Image
    im = Image.open(FACES[0]).convert("RGB")
    sideways = im.rotate(90, expand=True)
    exif = Image.Exif()
    exif[0x0112] = 6   # EXIF orientation 6: the viewer must rotate 90 deg clockwise to display upright
    p = tmp_path / "tagged.jpg"
    sideways.save(p, exif=exif.tobytes())
    o = face.detect(p)
    assert o is not None and abs(wrap(o.rotation)) <= 20   # exif_transpose already made it upright
