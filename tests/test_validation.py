"""Validation reports for uploads. Images/audio/video are generated on the fly; face detection is stubbed so the
tests need no models (the real detector is exercised in the manual end-to-end run)."""
import io
import subprocess

import numpy as np
import pytest
import soundfile as sf
from PIL import Image, ImageFilter

from idv import validation
from idv.uploads import Upload
from idv.validation import MediaReport, summarize, validate_media
from idv.workers import face


def fake_face(n=1, rel=0.4):
    return face.FaceObs(None, (10, 10, 60, 10 + 100 * rel), np.zeros((5, 2)), 0.99, n, (100, 100))


def img_bytes(size=(400, 400), blur=False, level=128, noise=True) -> bytes:
    rng = np.random.default_rng(0)
    arr = np.clip(rng.normal(level, 40 if noise else 0, (*size[::-1], 3)), 0, 255).astype(np.uint8)
    im = Image.fromarray(arr)
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(12))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def wav_bytes(seconds=3.0, amp=0.3, sr=16000, silent=False) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    x = np.zeros_like(t) if silent else amp * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t)) / 2
    buf = io.BytesIO()
    sf.write(buf, x.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def by_label(rep: MediaReport, label: str):
    return next(f for f in rep.findings if f.label == label)


@pytest.fixture(autouse=True)
def stub_face(monkeypatch):
    monkeypatch.setattr(face, "detect", lambda x: fake_face())


# ------------------------------------------------------------- images
def test_good_selfie_is_ok_and_contributes_face_and_metadata():
    rep = validate_media("selfie", Upload("me.png", img_bytes()))
    assert rep.status in ("ok", "warn")            # random noise has no faces; stub supplies one
    assert by_label(rep, "Face").value == "found"
    assert {"face", "metadata"} <= set(rep.modalities)


def test_document_contributes_document_not_face(monkeypatch):
    rep = validate_media("document", Upload("id.png", img_bytes()))
    assert "document" in rep.modalities and "face" not in rep.modalities


def test_no_face_warns_and_skips_face_modality(monkeypatch):
    monkeypatch.setattr(face, "detect", lambda x: None)
    rep = validate_media("selfie", Upload("me.png", img_bytes()))
    f = by_label(rep, "Face")
    assert f.status == "warn" and "skipped" in f.advice and "face" not in rep.modalities and not rep.blocked


def test_multiple_and_tiny_faces_warn(monkeypatch):
    monkeypatch.setattr(face, "detect", lambda x: fake_face(n=3, rel=0.05))
    rep = validate_media("selfie", Upload("me.png", img_bytes()))
    assert by_label(rep, "Face").status == "warn" and by_label(rep, "Face size").status == "warn"


def test_blurry_dark_and_small_images_are_flagged():
    rep = validate_media("selfie", Upload("me.png", img_bytes(blur=True, level=25)))
    assert by_label(rep, "Sharpness").status == "warn"
    assert by_label(rep, "Exposure").status == "warn"
    assert by_label(rep, "Overall quality").status == "warn"
    small = validate_media("selfie", Upload("me.png", img_bytes(size=(120, 120))))
    assert by_label(small, "Size").status == "warn"


def test_hard_failures_block_and_explain():
    for kind, up in (("selfie", Upload("x.exe", b"abc")), ("selfie", Upload("x.png", b"not an image")),
                     ("audio", Upload("x.wav", b"RIFFjunk" * 20)), ("selfie", Upload("x.png", b""))):
        rep = validate_media(kind, up)
        assert rep.blocked and by_label(rep, "Validation").advice


# ------------------------------------------------------------- audio
def test_audio_with_enough_signal_is_usable_voice():
    pytest.importorskip("torch")
    rep = validate_media("audio", Upload("v.wav", wav_bytes(4.0)))
    assert not rep.blocked
    assert by_label(rep, "Duration").status == "ok"


def test_silent_audio_warns_and_skips_voice():
    pytest.importorskip("torch")
    rep = validate_media("audio", Upload("v.wav", wav_bytes(3.0, silent=True)))
    assert by_label(rep, "Speech").status == "warn" and "voice" not in rep.modalities
    assert by_label(rep, "Level").value == "almost silent"


def test_too_long_audio_is_rejected():
    rep = validate_media("audio", Upload("v.wav", wav_bytes(65.0, sr=8000)))
    assert rep.blocked and "longer" in by_label(rep, "Validation").advice


# ------------------------------------------------------------- video
def make_video(tmp_path, with_audio: bool) -> bytes:
    out = tmp_path / "v.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=480x480:rate=10"]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=300:duration=2"]
    cmd += ["-pix_fmt", "yuv420p", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return out.read_bytes()


def test_video_without_audio_warns_about_voice(tmp_path):
    rep = validate_media("video", Upload("v.mp4", make_video(tmp_path, with_audio=False)))
    assert not rep.blocked
    assert by_label(rep, "Audio track").status == "warn" and "voice" not in rep.modalities
    assert by_label(rep, "Face visible").value.startswith("6 of 6")
    assert "face_video" in rep.modalities


def test_video_without_a_visible_face_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(face, "detect", lambda x: None)
    rep = validate_media("video", Upload("v.mp4", make_video(tmp_path, with_audio=False)))
    assert by_label(rep, "Face visible").status == "warn" and "face_video" not in rep.modalities


def test_face_detector_failure_degrades_to_a_warning(monkeypatch):
    def boom(x):
        raise RuntimeError("no model")
    monkeypatch.setattr(face, "detect", boom)
    rep = validate_media("selfie", Upload("me.png", img_bytes()))
    assert by_label(rep, "Face check").status == "warn" and not rep.blocked


# ------------------------------------------------------------- summary
def rep_with(kind, mods, status="ok"):
    r = MediaReport(kind, modalities=list(mods))
    if status != "ok":
        r.add("x", "y", status)
    return r


def test_summarize_counts_modalities_and_requires_two():
    _, msg, lvl = summarize({}, has_mrz=False)
    assert lvl == "warn" and "Add evidence" in msg
    mods, msg, lvl = summarize({"selfie": rep_with("selfie", ["face", "metadata"])}, has_mrz=False)
    assert lvl == "ok" and mods == ["face", "metadata"]
    mods, msg, lvl = summarize({}, has_mrz=True)
    assert lvl == "warn" and mods == ["document"] and "Fewer than two" in msg


def test_summarize_blocks_on_any_rejected_file():
    mods, msg, lvl = summarize({"selfie": rep_with("selfie", ["face"]), "audio": rep_with("audio", [], "fail")}, True)
    assert lvl == "fail" and "rejected" in msg
