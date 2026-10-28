"""Handling of user-uploaded evidence for the dashboard: validation, size/duration caps, temp storage that is always
deleted after scoring (PDF risk 13: keep embeddings and artifacts, not raw media), and the challenge-window check.

Uploads are untrusted. We whitelist extensions, cap size, verify images with Pillow and media with a time-limited ffprobe,
and cap duration. The PDF also asks for ffmpeg in a sandboxed container; that is NOT done here, so do not expose this to
untrusted users."""
from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import session
from .pipeline import run_case
from .schema import Case

MB = 1024 * 1024
LIMITS = {  # kind -> (allowed extensions, max bytes, max seconds or None for images)
    "selfie": ({".jpg", ".jpeg", ".png"}, 15 * MB, None),
    "document": ({".jpg", ".jpeg", ".png"}, 15 * MB, None),
    "video": ({".mp4", ".webm", ".mov"}, 100 * MB, 30.0),
    "audio": ({".wav", ".flac", ".mp3", ".m4a", ".ogg", ".webm", ".aac", ".opus", ".amr"}, 30 * MB, 60.0),  # last 3: phone recorders
}
# Uploads are not live capture, so the 30 s nonce window cannot apply to the upload step (recording + uploading takes
# longer). This window covers issue -> score. Controlled capture earns more trust than uploads (PDF 6.1); this earns less.
CHALLENGE_WINDOW_S = 600.0
# A clip recorded in the dashboard's live recorder must reach the server this soon after the challenge was issued
# (camera permission, ~10 s of recording, sending): too short for anyone to fetch and re-edit a fake to the new code.
LIVE_WINDOW_S = 120.0
# session_id -> case_id of challenges already used: one challenge per case, so an answer recorded for one case cannot pass
# another within the window. shortcut: per-process memory, lost on restart (the 10 min window bounds the gap); move to the
# database when more than one process serves cases.
_used_challenges: dict[str, str] = {}


class UploadError(ValueError):
    """A problem the reviewer can fix; the message is safe to show."""


@dataclass
class Upload:
    name: str
    data: bytes


def _probe_seconds(path: Path) -> float:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                             capture_output=True, timeout=15, check=True).stdout
        return float(json.loads(out)["format"]["duration"])
    except Exception:
        raise UploadError("Could not read this file as audio/video (corrupt or unsupported).")


def remux_recording(data: bytes) -> bytes:
    """A browser's MediaRecorder writes WebM without a duration or index, so ffprobe reports no length and OpenCV counts
    no frames. Re-packing it with ffmpeg (no re-encoding) writes both. Returns the input unchanged if ffmpeg fails."""
    with tempfile.TemporaryDirectory(prefix="idv_live_") as td:
        src, dst = Path(td) / "in.webm", Path(td) / "out.webm"
        src.write_bytes(data)
        try:
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-map", "0", "-c", "copy", str(dst)],
                           capture_output=True, timeout=30, check=True)
            return dst.read_bytes()
        except Exception:
            return data


def save_upload(tmpdir: Path, kind: str, up: Upload) -> Path:
    """Validate and write one upload to tmpdir under a fixed, safe name. Raises UploadError."""
    exts, max_bytes, max_s = LIMITS[kind]
    suffix = Path(up.name).suffix.lower()
    if suffix not in exts:
        raise UploadError(f"{kind}: unsupported file type '{suffix or up.name}'. Allowed: {', '.join(sorted(exts))}")
    if len(up.data) == 0:
        raise UploadError(f"{kind}: the file is empty.")
    if len(up.data) > max_bytes:
        raise UploadError(f"{kind}: file is {len(up.data) / MB:.1f} MB; the limit is {max_bytes // MB} MB.")
    path = tmpdir / f"{kind}{suffix}"  # never use the client-supplied name on disk
    path.write_bytes(up.data)
    if max_s is None:
        from PIL import Image
        try:
            with Image.open(path) as im:
                im.verify()
        except Exception:
            raise UploadError(f"{kind}: not a valid image.")
    else:
        secs = _probe_seconds(path)
        if secs > max_s:
            raise UploadError(f"{kind}: {secs:.0f} s is longer than the {max_s:.0f} s limit.")
        if secs < 0.5:
            raise UploadError(f"{kind}: recording is too short.")
    return path


def run_uploaded_case(*, selfie: Upload | None = None, document: Upload | None = None, video: Upload | None = None,
                      audio: Upload | None = None, mrz_text: str = "", name: str = "", doc_number: str = "",
                      challenge: session.Challenge | None = None, transcript: str = "", mirrored_video: bool = False,
                      con=None, live_received_at: float | None = None) -> Case:
    """Score a case from raw uploads. Temp files are deleted before returning, whatever happens.
    live_received_at: server time the live recorder's clip arrived (the video is then a live capture, not an upload)."""
    if not any((selfie, document, video, audio, mrz_text.strip())):
        raise UploadError("Add at least one piece of evidence.")
    if challenge is not None and session.verify_token(challenge.token, max_age=CHALLENGE_WINDOW_S) is None:
        raise UploadError(f"The challenge expired (valid {CHALLENGE_WINDOW_S / 60:.0f} min). Issue a new one.")
    if live_received_at is not None and (challenge is None or video is None
                                         or live_received_at - challenge.issued_at > LIVE_WINDOW_S):
        raise UploadError(f"A live recording must answer a challenge issued at most {LIVE_WINDOW_S / 60:.0f} min before it "
                          "was recorded. Issue a new challenge and record again.")
    if challenge is not None and challenge.session_id in _used_challenges:
        raise UploadError(f"This challenge was already used for case {_used_challenges[challenge.session_id]}. "
                          "Issue a new one and ask the person to record the new digits.")
    with tempfile.TemporaryDirectory(prefix="idv_upload_") as td:
        tmp = Path(td)
        paths = {k: save_upload(tmp, k, u) for k, u in
                 (("selfie", selfie), ("document", document), ("video", video), ("audio", audio)) if u is not None}
        kw: dict = dict(
            claimed={k: v for k, v in (("name", name.strip()), ("doc_number", doc_number.strip())) if v},
            selfie_path=paths.get("selfie"), doc_image_path=paths.get("document"), video_path=paths.get("video"),
            audio_path=paths.get("audio"), mirrored_video=mirrored_video,
            capture="live" if live_received_at is not None else "upload",
            mrz_lines=[l.strip() for l in mrz_text.splitlines() if l.strip()] or None, con=con)
        if challenge is not None:
            if transcript.strip():
                kw["transcript"] = transcript.strip()   # reviewer-typed transcript overrides ASR
            if paths.get("audio") or paths.get("video") or transcript.strip():
                kw["challenge_digits"] = challenge.digits
            if paths.get("video"):
                kw["challenge_direction"] = challenge.head_direction
        case = run_case(**kw)
    if challenge is not None:   # consumed only once a case is scored: a failed attempt may be retried with it
        _used_challenges[challenge.session_id] = case.case_id
    return case
