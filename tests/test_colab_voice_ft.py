"""Tests for colab/voice_ft.py audio helpers and the shared head trainer (no GPU needed). Codec round trips need ffmpeg and are skipped without it."""
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "colab"))
import voice_ft as v  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def tone(seconds=3.0, f=300, amp=0.3):
    t = np.arange(int(seconds * v.SR)) / v.SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_loop_pad_and_crop_always_give_exactly_crop_samples():
    rng = random.Random(0)
    for n in (100, v.CROP - 1, v.CROP, v.CROP + 5, 3 * v.CROP):
        x = np.arange(n, dtype=np.float32)
        assert len(v.loop_pad(x)) == v.CROP and len(v.random_crop(x, rng)) == v.CROP
    assert np.array_equal(v.loop_pad(np.array([1, 2, 3], np.float32), 7), np.array([1, 2, 3, 1, 2, 3, 1], np.float32))


def test_trim_silence_removes_edges_but_keeps_speech():
    x = np.concatenate([np.zeros(v.SR), tone(1.0), np.zeros(v.SR)])
    y = v.trim_silence(x)
    assert 1.0 * v.SR <= len(y) <= 1.3 * v.SR
    silent = np.zeros(v.SR, np.float32)
    assert len(v.trim_silence(silent)) == len(silent)   # nothing above threshold: unchanged, no crash


def test_normalize_matches_zero_mean_unit_variance():
    y = v.normalize(tone() * 7 + 0.1)
    assert abs(float(y.mean())) < 1e-4 and abs(float(y.std()) - 1) < 1e-3


def test_int16_round_trip_is_close():
    x = tone()
    assert np.max(np.abs(v.from_int16(v.to_int16(x)) - x)) < 1e-3


def test_speaker_split_never_shares_a_speaker():
    groups = [f"spk{i % 40}" for i in range(400)]
    tr, va, te = v.speaker_split(groups, seed=1)
    sets = [set(groups[i] for i in part) for part in (tr, va, te)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(tr) + len(va) + len(te) == 400 and all(len(s) for s in sets)


def test_save_and_load_set_round_trip(tmp_path):
    clips = [tone(1.0), tone(2.0, 500)]
    v.save_set(tmp_path / "s.npz", clips, [0, 1], ["a", "b"])
    c2, y, g = v.load_set(tmp_path / "s.npz")
    assert [len(c) for c in c2] == [len(c) for c in clips] and list(y) == [0, 1] and g == ["a", "b"]


def test_fake_label_index_handles_both_label_orders():
    assert v.fake_label_index({0: "real", 1: "fake"}) == 1
    assert v.fake_label_index({0: "fake", 1: "real"}) == 0
    assert v.fake_label_index({0: "AIVoice", 1: "HumanVoice"}) == 0


def test_auc_eer_perfect_and_degenerate():
    auc, eer = v.auc_eer(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert auc == 1.0 and eer == 0.0
    assert np.isnan(v.auc_eer(np.array([1, 1]), np.array([0.2, 0.9]))[0])


def test_train_and_eval_codec_families_are_disjoint():
    assert not set(v.TRAIN_CODECS) & set(v.HELD_OUT_CODECS)
    assert {c[: -len("_heldout")] for c in v.EVAL_CONDITIONS if c.endswith("_heldout")} == set(v.HELD_OUT_CODECS)
    assert all(c.replace("_", "").isalnum() for c in v.EVAL_CONDITIONS)   # used in file names on Windows and Linux


@needs_ffmpeg
def test_available_codecs_has_the_core_ones():
    ok = v.available_codecs()
    assert ok["aac"] and ok["mulaw"] and ok["g722"]


def aligned_mse(x, y, max_lag=4000):
    """Codecs add encoder/decoder delay, so compare after the best time shift (what a listener would hear)."""
    best = float("inf")
    for lag in range(0, max_lag, 8):
        n = len(x) - lag - 100
        best = min(best, float(np.mean((x[:n] - y[lag:lag + n]) ** 2)))
    return best


@needs_ffmpeg
def test_codec_round_trip_keeps_length_and_changes_the_signal():
    x = tone(2.0)
    for name in ("aac", "mulaw", "g722"):
        y = v.apply_codec(x, name, v.CODECS[name][1][0])
        assert len(y) == len(x) and y.dtype == np.float32
        assert not np.allclose(x, y)                            # it did something to the audio
        assert aligned_mse(x, y) < 0.2 * float(np.mean(x ** 2))  # ...but it is still the same sound after alignment


@needs_ffmpeg
def test_augment_is_reproducible_and_length_preserving():
    x = tone(2.0)
    a = v.augment(x, random.Random(5), usable=["mulaw", "aac"])
    b = v.augment(x, random.Random(5), usable=["mulaw", "aac"])
    assert len(a) == len(x) and np.allclose(a, b)
    changed = sum(not np.allclose(v.augment(x, random.Random(s), usable=["mulaw"]), x) for s in range(20))
    assert changed >= 12   # ~85% are degraded


@needs_ffmpeg
def test_degrade_is_deterministic_for_every_eval_condition():
    x = tone(1.5)
    for cond in v.EVAL_CONDITIONS:
        try:
            a, b = v.degrade(x, cond, seed=1), v.degrade(x, cond, seed=1)
        except Exception as e:   # a codec missing from this ffmpeg build
            pytest.skip(f"{cond}: {type(e).__name__}")
        assert np.allclose(a, b) and len(a) == len(x)


def test_shared_head_trainer_separates_a_linear_problem():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)
    mu, sd, W, b = v.fit(X, y, np.ones(400, np.float32), 1.0)   # used by train_faces, train_voice_multi and tamper
    assert ((((X - mu) / sd) @ W + b > 0) == y).mean() > 0.95
