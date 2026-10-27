"""Pure-logic tests for the face/voice workers: no model downloads or GPU needed."""
import numpy as np

from idv.fusion import fuse
from idv.schema import Check
from idv.workers import face, voice
from idv.workers.consistency import check_duplicate, check_head_turn


def test_yaw_proxy_frontal_is_zero_and_signed():
    lm = np.array([[40, 50], [80, 50], [60, 70], [45, 90], [75, 90]], float)  # nose centred
    assert abs(face.yaw_proxy(lm)) < 1e-6
    lm[2, 0] = 75  # nose toward image-right
    assert face.yaw_proxy(lm) > 0.3


def test_head_turn_direction_conventions():
    still = [0.0] * 8
    assert face.head_turn_direction(still) == 0
    nose_to_image_right = [0, 0, 0.1, 0.3, 0.45, 0.5, 0.5, 0.5]
    assert face.head_turn_direction(nose_to_image_right) == -1      # user turned to THEIR left (un-mirrored)
    assert face.head_turn_direction(nose_to_image_right, mirrored=True) == 1
    assert face.head_turn_direction([0.0, 0.1]) is None             # too few frames: cannot tell (not "no turn")


def test_head_turn_check_uses_expected_direction():
    assert check_head_turn("left", -1).passed is True
    c = check_head_turn("left", 0)
    assert c.passed is False and c.llr_contribution > 0


def test_merge_spans_merges_overlapping_flagged_windows():
    wins = [(0, 4), (2, 6), (4, 8), (6, 10)]
    spans = voice.merge_spans(wins, [0.9, 0.8, 0.2, 0.7])
    assert [(s.start_s, s.end_s) for s in spans] == [(0, 10)]  # (0-4),(2-6) overlap and (6-10) touches => one span
    assert spans[0].score == 0.9
    gap = voice.merge_spans([(0, 4), (6, 10)], [0.9, 0.9])
    assert [(s.start_s, s.end_s) for s in gap] == [(0, 4), (6, 10)]  # a real gap stays two spans


def test_windows_cover_short_and_long_audio():
    assert voice._windows(3.0) == [(0.0, 3.0)]
    w = voice._windows(9.0)
    assert w[0] == (0.0, 4.0) and w[-1][1] == 9.0


def test_speech_fraction():
    assert voice._speech_fraction([(1.0, 3.0)], 0.0, 4.0) == 0.5


def test_probe_p_is_monotone_in_decision_score():
    probe = {"mean": [0.0, 0.0], "std": [1.0, 1.0], "coef": [1.0, 0.0], "intercept": 0.0, "platt_a": 1.0, "platt_b": 0.0}
    p = face.probe_p(np.array([[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]]), probe)
    assert p[0] < p[1] < p[2] and abs(p[1] - 0.5) < 1e-9


def test_duplicate_check_does_not_count_as_a_modality():
    dup = check_duplicate([])
    other = Check(check_id="META.EXIF.COHERENCE", modality="metadata", kind="consistency", quality=1.0, llr_contribution=-0.6)
    _, band, _, mods = fuse([dup, other])
    assert band == "insufficient_evidence" and mods == ["metadata"]


def test_missing_probe_means_no_face_check(monkeypatch):
    monkeypatch.setattr(face, "_probe", {})
    assert face.load_probe() is None
    assert face.classify_generated.__doc__
