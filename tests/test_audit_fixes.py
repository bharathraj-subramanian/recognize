"""Regression guards for the 2026-10-26 audit: one source per threshold and helper, no repeated face detection, VAD
loaded once. No models are needed."""
import ast
from pathlib import Path

import numpy as np

from idv import explain, fusion, models, quality, validation
from idv.workers import face, voice

ROOT = Path(__file__).resolve().parent.parent


def _defs(path: str) -> set[str]:
    return {n.name for n in ast.parse((ROOT / path).read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef)}


def test_thresholds_have_one_source():
    assert validation.MIN_QUALITY is fusion.MIN_QUALITY and explain.LOW_QUALITY is fusion.MIN_QUALITY
    assert validation.MIN_SPEECH_S is quality.MIN_SPEECH_S and voice.MIN_SPEECH_S is quality.MIN_SPEECH_S


def test_training_scripts_share_one_copy_of_each_helper():
    assert not _defs("colab/feat_faces.py") & {"square_crop", "cap_crop"}           # the product's own crop (idv.workers.face)
    for script in ("colab/tamper.py", "colab/train_faces.py", "colab/train_voice_multi.py"):
        assert "fit" not in _defs(script), script                                   # shared: colab/voice_ft.fit
    assert not _defs("eval/eval_detectors.py") & {"auc_eer", "ece"}


def test_selfie_face_is_detected_once(monkeypatch):
    calls = []
    obs = face.FaceObs(None, (0, 0, 10, 10), np.zeros((5, 2)), 0.99, 1, (10, 10), image="img")
    monkeypatch.setattr(face, "detect", lambda p: calls.append(p) or obs)
    monkeypatch.setattr(face, "classify_generated", lambda p, o: (0.1, 0.8))
    monkeypatch.setattr(models, "face_stack", lambda: ("mtcnn", "resnet"))
    monkeypatch.setattr(models, "arcface", lambda: "session")
    monkeypatch.setattr(face, "_arcface", lambda o: np.ones(512))
    checks, emb, q = face.analyze_face_image("selfie.jpg")
    assert len(calls) == 1 and emb is not None and q == 0.8


def test_vad_model_loads_once(monkeypatch):
    import silero_vad
    loads = []
    monkeypatch.setattr(silero_vad, "load_silero_vad", lambda: loads.append(1) or "vad")
    monkeypatch.setattr(silero_vad, "get_speech_timestamps", lambda *a, **k: [{"start": 0.0, "end": 1.0}])
    voice._vad.cache_clear()
    try:
        x = np.zeros(voice.SR, dtype=np.float32)
        assert voice.speech_segments(x) == voice.speech_segments(x) == [(0.0, 1.0)]
        assert loads == [1]
    finally:
        voice._vad.cache_clear()   # never leave the fake model cached for other tests


def test_ai_words_in_compressed_pixels_are_not_a_declaration(tmp_path):
    import io

    from PIL import Image

    from idv.workers.metadata import declared_ai
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 90, 60)).save(buf, "JPEG")
    raw = buf.getvalue()
    app11 = b"\xff\xeb" + (2 + 12).to_bytes(2, "big") + b"JPjumbc2pa.."         # a C2PA box, as genuine signed photos carry
    signed = raw[:2] + app11 + raw[2:]
    pixels = signed[:-2] + b"FLUX" + signed[-2:]                                  # "flux" by chance in the image data
    (tmp_path / "a.jpg").write_bytes(pixels)
    assert declared_ai(tmp_path / "a.jpg") == []
    app11_ai = b"\xff\xeb" + (2 + 16).to_bytes(2, "big") + b"JPjumbc2pa..flux"     # the generator named in the manifest
    (tmp_path / "b.jpg").write_bytes(raw[:2] + app11_ai + raw[2:])
    assert declared_ai(tmp_path / "b.jpg") != []


def test_failed_model_loads_are_retried_on_request(monkeypatch):
    monkeypatch.setattr(models, "_cache", {"ok": "model", "failed": None})
    models.forget_failures()
    assert models._cache == {"ok": "model"}


def test_large_photos_are_shrunk_before_the_face_search():
    from PIL import Image
    assert face._open(Image.new("RGB", (4000, 3000))).size == (1600, 1200)
    assert face._open(Image.new("RGB", (800, 600))).size == (800, 600)


def test_a_chatgpt_label_is_named_in_the_explanation(tmp_path):
    from PIL import Image, PngImagePlugin

    from idv.explain import build_explanation
    from idv.workers.metadata import analyze_metadata
    info = PngImagePlugin.PngInfo()   # what a ChatGPT download carries: a C2PA claim by OpenAI, IPTC trainedAlgorithmicMedia
    info.add_text("c2pa", "jumb c2pa.claim OpenAI ChatGPT digitalSourceType trainedAlgorithmicMedia")
    Image.new("RGB", (32, 32), (90, 120, 140)).save(tmp_path / "chatgpt.png", pnginfo=info)
    checks = analyze_metadata(tmp_path / "chatgpt.png")
    ai = next(c for c in checks if c.check_id == "META.PROVENANCE.AI")
    assert ai.passed is False and ai.detail["maker"] == "OpenAI ChatGPT"
    assert "made with OpenAI ChatGPT" in build_explanation(checks)[0].text
    Image.new("RGB", (32, 32), (90, 120, 140)).save(tmp_path / "plain.png")   # the same image re-saved without the label
    assert next(c for c in analyze_metadata(tmp_path / "plain.png") if c.check_id == "META.PROVENANCE.AI").passed is True
