"""Voice probe: the saved file is well-formed and the scoring maths is right. No model download needed."""
import json

import numpy as np
import pytest

from idv import models
from idv.workers import voice


def test_probe_file_is_consistent():
    d = json.loads(models.VOICE_PROBE_PATH.read_text(encoding="utf-8"))
    assert d["model"] == models.model_id("voice_cls")
    assert len(d["mean"]) == len(d["std"]) == len(d["coef"]) == 1025   # 1024 pooled features + 1 logit margin
    assert min(d["std"]) > 0 and 0 < d.get("layer", (d.get("layers") or [0])[0]) <= 24


def test_probe_p_matches_a_hand_computation():
    torch = pytest.importorskip("torch")
    probe = {"layer": 1, "mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0], "coef": [1.0, -1.0, 0.5], "intercept": 0.25}

    class Out:   # two rows; hidden_states[1] is (batch, time, 2) and is mean-pooled over time
        logits = torch.tensor([[2.0, 0.0], [0.0, 3.0]])                    # class 0 = fake, class 1 = real
        hidden_states = (None, torch.tensor([[[1.0, 3.0], [3.0, 1.0]], [[0.0, 0.0], [2.0, 4.0]]]))
    p = voice._probe_p(Out, probe, {1})
    # row 0: pooled (2, 2), margin = 2 - 0 -> z = 2 - 2 + 1 + .25 ; row 1: pooled (1, 2), margin = 0 - 3 -> z = 1 - 2 - 1.5 + .25
    assert np.allclose(p, [1 / (1 + np.exp(-1.25)), 1 / (1 + np.exp(2.25))], atol=1e-6)


def test_probe_for_another_checkpoint_is_ignored(monkeypatch, tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"model": "someone/else", "layer": 6}), encoding="utf-8")
    monkeypatch.setattr(models, "VOICE_PROBE_PATH", f)
    monkeypatch.setattr(voice, "_probe", None)
    assert voice.load_probe() is None   # falls back to the plain classifier instead of scoring with foreign weights


def test_v2_probe_layer_list_is_read(monkeypatch, tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"model": models.model_id("voice_cls"), "version": "2", "layers": [6]}), encoding="utf-8")
    monkeypatch.setattr(models, "VOICE_PROBE_PATH", f)
    monkeypatch.setattr(voice, "_probe", None)
    assert voice.load_probe()["layer"] == 6
