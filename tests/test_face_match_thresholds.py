"""Each face-embedding space has its own calibrated match threshold."""
import numpy as np

from idv.workers.consistency import FACE_THRESHOLDS, check_face_match


def pair(cos):
    return np.array([1.0, 0.0]), np.array([cos, np.sqrt(1 - cos ** 2)])


def test_arcface_and_facenet_use_their_own_thresholds():
    doc, selfie = pair(0.30)   # a typical genuine ArcFace selfie-vs-ID score
    assert check_face_match(doc, selfie, kind="face_arcface").passed is True
    assert check_face_match(doc, selfie, kind="face").passed is False


def test_arcface_threshold_sits_above_the_measured_impostor_tail():
    match, dup = FACE_THRESHOLDS["face_arcface"]
    assert 0.221 < match < 0.30 and dup > match   # 0.221 = 1-in-10,000 different-person score on public faces
