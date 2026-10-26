"""Hardware-aware model settings: batch sizes per GPU tier, fp16 switch, overrides, and batched == unbatched scoring."""
from pathlib import Path

import numpy as np
import pytest

from idv import models

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def gpu(monkeypatch):
    def set_gpu(vram_gb, dev="cuda"):
        monkeypatch.setattr(models, "device", lambda: dev)
        monkeypatch.setattr(models, "hardware", lambda: {"device": dev, "where": "test", "gpu": "x", "vram_gb": vram_gb})
    return set_gpu


def test_batch_size_follows_vram_tiers(gpu, monkeypatch):
    for k in ("IDV_BATCH_CLIP", "IDV_BATCH_VOICE_WINDOWS"):
        monkeypatch.delenv(k, raising=False)
    gpu(4.0)                                   # RTX 2050 laptop
    assert models.batch_size("clip") == 8 and models.batch_size("voice_windows") == 4
    gpu(15.0)                                  # Colab T4
    assert models.batch_size("clip") == 64 and models.batch_size("voice_windows") == 48
    gpu(8.0)
    assert models.batch_size("clip") == 24
    gpu(0.0, dev="cpu")
    assert models.batch_size("clip") == 2 and models.batch_size("voice_windows") == 1


def test_batch_size_env_override_and_bad_values(gpu, monkeypatch):
    gpu(15.0)
    monkeypatch.setenv("IDV_BATCH_CLIP", "5")
    assert models.batch_size("clip") == 5
    for bad in ("0", "-3", "lots", ""):
        monkeypatch.setenv("IDV_BATCH_CLIP", bad)
        assert models.batch_size("clip") == 64


def test_half_precision_only_on_gpu_and_can_be_disabled(gpu, monkeypatch):
    monkeypatch.delenv("IDV_FP32", raising=False)
    gpu(4.0)
    assert models.use_half()
    monkeypatch.setenv("IDV_FP32", "1")
    assert not models.use_half()
    monkeypatch.delenv("IDV_FP32")
    gpu(0.0, dev="cpu")
    assert not models.use_half()


def test_forcing_cpu_device(monkeypatch):
    monkeypatch.setenv("IDV_DEVICE", "cpu")
    assert models.device() == "cpu"


def test_hardware_report_has_the_expected_keys():
    h = models.hardware()
    assert set(h) >= {"device", "where", "gpu", "vram_gb"} and h["where"] in ("local", "colab")


def test_batched_voice_windows_score_the_same_as_one_at_a_time(monkeypatch):
    """Real model on a real public clip. Skipped where the model or sample is not available (e.g. fresh checkout)."""
    from idv.workers import voice
    clips = sorted((ROOT / "data" / "eval_samples" / "audio_ood" / "real").glob("*"))
    if not clips or models.hf_classifier("voice_cls") is None:
        pytest.skip("voice model or sample clip not available")
    x = None
    for c in clips[:10]:
        x = voice.load_audio(c)
        if x is not None and len(x) > 9 * voice.SR:   # long enough for several windows
            break
    if x is None or len(x) <= 9 * voice.SR:
        pytest.skip("no sample long enough")
    wins = voice._windows(len(x) / voice.SR)
    monkeypatch.setenv("IDV_BATCH_VOICE_WINDOWS", "1")
    one = np.array(voice._classify_windows(x, wins))
    monkeypatch.setenv("IDV_BATCH_VOICE_WINDOWS", "8")
    many = np.array(voice._classify_windows(x, wins))
    assert len(one) == len(wins) >= 3
    assert np.allclose(one, many, atol=0.02), (one, many)
