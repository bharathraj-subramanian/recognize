"""Pre-scoring validation of uploaded media: tells a reviewer what each file is, whether it is usable, and what to fix
(PDF 1.5: a quality gate asks for recapture before scoring). Hard failures (bad file, too big/long) block scoring; quality
problems are warnings that say whether the modality will be skipped or just down-weighted.

Nothing here scores identity evidence. Reports hold no raw media, so they are safe to cache."""
from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from .fusion import MIN_QUALITY            # fusion ignores a modality below this
from .quality import MIN_SPEECH_S          # the voice worker skips a recording with less speech
from .uploads import LIMITS, MB, Upload, UploadError, save_upload

Status = Literal["ok", "warn", "fail"]
_RANK = {"ok": 0, "warn": 1, "fail": 2}

MIN_SIDE_PX = 300            # below this a face is too small to say much
MIN_VIDEO_SIDE_PX = 360
MIN_FACE_REL_SIZE = 0.15     # face height / image height
SHARPNESS_WARN = 60.0        # Laplacian variance
DARK, BRIGHT = 60.0, 200.0   # mean grey level
VIDEO_FRAMES = 6
MIN_FACE_FRAME_FRACTION = 0.5


@dataclass
class Finding:
    label: str
    value: str
    status: Status = "ok"
    advice: str = ""


@dataclass
class MediaReport:
    kind: str
    findings: list[Finding] = field(default_factory=list)
    modalities: list[str] = field(default_factory=list)   # modalities this file is expected to contribute
    quality: float | None = None

    @property
    def status(self) -> Status:
        return max((f.status for f in self.findings), key=_RANK.__getitem__, default="ok")

    @property
    def blocked(self) -> bool:
        return self.status == "fail"

    def add(self, label: str, value: str, status: Status = "ok", advice: str = "") -> None:
        self.findings.append(Finding(label, value, status, advice))


def _probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,width,height,avg_frame_rate:format=duration", "-of", "json", str(path)],
                         capture_output=True, timeout=15, check=True).stdout
    return json.loads(out)


def _fps(s: str) -> float:
    try:
        a, b = s.split("/")
        return float(a) / float(b) if float(b) else 0.0
    except Exception:
        return 0.0


# ------------------------------------------------------------------ images
def _grey_stats(img_rgb: np.ndarray) -> tuple[float, float]:
    import cv2
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var()), float(g.mean())


def _check_image(path: Path, kind: str, rep: MediaReport) -> None:
    from PIL import Image

    from .quality import image_quality
    with Image.open(path) as im:
        w, h = im.size
        rgb = np.asarray(im.convert("RGB"))
    rep.add("Size", f"{w} x {h} px", "ok" if min(w, h) >= MIN_SIDE_PX else "warn",
            "" if min(w, h) >= MIN_SIDE_PX else f"Very small image (under {MIN_SIDE_PX}px); use a larger photo.")
    sharp, mean = _grey_stats(rgb)
    if sharp < SHARPNESS_WARN:
        rep.add("Sharpness", f"{sharp:.0f}", "warn", "Looks blurry or heavily compressed; recapture in focus if possible.")
    else:
        rep.add("Sharpness", f"{sharp:.0f}")
    if mean < DARK or mean > BRIGHT:
        rep.add("Exposure", f"mean {mean:.0f}/255", "warn", "Too dark." if mean < DARK else "Too bright or washed out.")
    else:
        rep.add("Exposure", f"mean {mean:.0f}/255")
    rep.quality = image_quality(rgb[:, :, ::-1].copy())   # image_quality expects BGR
    rep.add("Overall quality", f"{rep.quality:.2f}", "ok" if rep.quality >= MIN_QUALITY else "warn",
            "" if rep.quality >= MIN_QUALITY else "Low quality; detectors will be down-weighted or ignored.")

    from .workers import face
    try:
        obs = face.detect(path)
    except Exception as e:  # model missing / failed to load
        rep.add("Face check", "unavailable", "warn", f"Could not run face detection ({type(e).__name__}).")
        return
    if obs is None:
        what = "Face checks and the portrait match will be skipped for this photo." if kind == "selfie" \
            else "No portrait found: the face match against the selfie will be skipped."
        rep.add("Face", "none found", "warn", what + " Use a clear, front-facing, well-lit photo.")
        return
    rep.add("Face", "found" if obs.n_faces == 1 else f"{obs.n_faces} found",
            "ok" if obs.n_faces == 1 else "warn",
            "" if obs.n_faces == 1 else "Several faces in frame: the largest is scored; make sure that is the applicant.")
    if obs.rel_size < MIN_FACE_REL_SIZE:
        rep.add("Face size", f"{obs.rel_size:.0%} of height", "warn", "Face is small in the frame; move closer or crop.")
    else:
        rep.add("Face size", f"{obs.rel_size:.0%} of height")
    if kind == "selfie":
        rep.modalities.append("face")
    else:
        rep.modalities.append("document")  # portrait available for the match
    rep.modalities.append("metadata")


# ------------------------------------------------------------------ audio
def _check_audio_samples(x: np.ndarray, sr: int, rep: MediaReport, label_prefix: str = "") -> bool:
    """Add speech/clipping/level findings; return True if there is enough speech to be scored."""
    from .quality import audio_quality
    from .workers import voice
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    clipped = float(np.mean(np.abs(x) >= 0.99)) if x.size else 0.0
    segs = voice.speech_segments(x)
    speech = float(sum(e - s for s, e in segs))
    ok = speech >= MIN_SPEECH_S
    rep.add(f"{label_prefix}Speech", f"{speech:.1f} s of {len(x) / sr:.1f} s", "ok" if ok else "warn",
            "" if ok else f"Under {MIN_SPEECH_S:.0f} s of speech: the voice checks will be skipped. Record a longer, clearer sample.")
    if peak < 0.02:
        rep.add(f"{label_prefix}Level", "almost silent", "warn", "Recording is nearly silent; check the microphone.")
    elif clipped > 0.01:
        rep.add(f"{label_prefix}Level", f"{clipped:.1%} clipped", "warn", "Audio is distorted by clipping; lower the input gain.")
    else:
        rep.add(f"{label_prefix}Level", "ok")
    if ok:
        q = audio_quality(x, sr, speech)
        rep.quality = q if rep.quality is None else min(rep.quality, q)
        rep.add(f"{label_prefix}Quality" if label_prefix else "Audio quality", f"{q:.2f}", "ok" if q >= MIN_QUALITY else "warn",
                "" if q >= MIN_QUALITY else "Noisy or too short; the voice score will be down-weighted.")
    return ok


def _check_audio(path: Path, rep: MediaReport) -> None:
    from .workers import voice
    info = _probe(path)
    dur = float(info["format"]["duration"])
    rep.add("Duration", f"{dur:.1f} s")
    x = voice.load_audio(path)
    if x is None:
        rep.add("Decode", "failed", "fail", "Could not decode the audio.")
        return
    if _check_audio_samples(x, voice.SR, rep):
        rep.modalities.append("voice")


# ------------------------------------------------------------------ video
def _check_video(path: Path, rep: MediaReport) -> None:
    from .workers import face, voice
    info = _probe(path)
    vs = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    has_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    if not vs:
        rep.add("Video stream", "none", "fail", "The file has no video track.")
        return
    w, h, fps = int(vs[0].get("width", 0)), int(vs[0].get("height", 0)), _fps(vs[0].get("avg_frame_rate", "0/1"))
    rep.add("Duration", f"{float(info['format']['duration']):.1f} s")
    rep.add("Resolution", f"{w} x {h} @ {fps:.0f} fps", "ok" if min(w, h) >= MIN_VIDEO_SIDE_PX else "warn",
            "" if min(w, h) >= MIN_VIDEO_SIDE_PX else "Low resolution; face detail may be lost.")
    frames, _ = face.sample_frames(path, VIDEO_FRAMES)
    if not frames:
        rep.add("Frames", "unreadable", "fail", "Could not read frames from this video.")
        return
    try:
        found = sum(1 for f in frames if face.detect(f) is not None)
    except Exception as e:
        rep.add("Face check", "unavailable", "warn", f"Could not run face detection ({type(e).__name__}).")
        found = None
    if found is not None:
        ok = found / len(frames) >= MIN_FACE_FRAME_FRACTION
        rep.add("Face visible", f"{found} of {len(frames)} sampled frames", "ok" if ok else "warn",
                "" if ok else "The face is missing in most frames: the video checks will be skipped. Keep the face in frame.")
        if ok:
            rep.modalities.append("face_video")
            rep.modalities.append("metadata")
    if not has_audio:
        rep.add("Audio track", "none", "warn", "No audio: spoken-digit and voice checks cannot use this video. Upload a voice recording.")
        return
    rep.add("Audio track", "present")
    x = voice.load_audio(path)
    if x is None:
        rep.add("Audio decode", "failed", "warn", "Could not decode the audio track.")
    elif _check_audio_samples(x, voice.SR, rep, "Audio: "):
        rep.modalities.append("voice")


# ------------------------------------------------------------------ entry points
def validate_media(kind: str, up: Upload) -> MediaReport:
    """Validate one upload. Never raises for bad input; problems become findings. Temp files are always removed."""
    rep = MediaReport(kind)
    exts, max_bytes, max_s = LIMITS[kind]
    rep.add("File", f"{up.name} ({len(up.data) / MB:.1f} MB)")
    with tempfile.TemporaryDirectory(prefix="idv_validate_") as td:
        try:
            path = save_upload(Path(td), kind, up)   # extension, size, emptiness, decodability, duration caps
        except UploadError as e:
            rep.add("Validation", "rejected", "fail", str(e))
            return rep
        try:
            if kind in ("selfie", "document"):
                _check_image(path, kind, rep)
            elif kind == "audio":
                _check_audio(path, rep)
            else:
                _check_video(path, rep)
        except Exception as e:
            rep.add("Analysis", "failed", "warn", f"Quality checks could not run ({type(e).__name__}); scoring may still work.")
    rep.modalities = sorted(set(rep.modalities))
    return rep


def summarize(reports: dict[str, MediaReport], has_mrz: bool) -> tuple[list[str], str, Status]:
    """Predict which modalities will count and whether that is enough. Returns (modalities, message, status)."""
    mods: set[str] = set()
    for r in reports.values():
        if not r.blocked:
            mods.update(r.modalities)
    if has_mrz:
        mods.add("document")
    if "document" in reports and not reports["document"].blocked and "face" in mods:
        mods.add("document")  # portrait vs selfie match
    mods = sorted(mods)
    if any(r.blocked for r in reports.values()):
        return mods, "Remove or replace the rejected file(s) before scoring.", "fail"
    if not reports and not has_mrz:
        return mods, "Add evidence to begin.", "warn"
    if len(mods) < 2:
        return mods, ("Fewer than two usable modalities: the result will be 'insufficient evidence' unless a hard rule "
                      "fires. Add or recapture evidence."), "warn"
    return mods, f"{len(mods)} usable modalities: {', '.join(mods)}.", "ok"
