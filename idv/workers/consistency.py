"""Cross-modal consistency checks (PDF approach C). These take precomputed observations
(ASR transcript, head-yaw sign, embeddings) so they are testable without models."""
from __future__ import annotations

import numpy as np

from ..fusion import MIN_QUALITY
from ..schema import Check
from ..session import normalize_spoken_digits

# (match, duplicate) cosine thresholds per embedding space (face.embed_kind()).
# ArcFace R50: 12,403 different-person pairs of public faces exceed 0.191 at 0.1% and 0.221 at 0.01%; real same-person
# selfie-vs-ID pairs measured 0.30-0.59. VGGFace2 FaceNet (fallback): different people reached 0.46, so it is unreliable.
FACE_THRESHOLDS = {"face_arcface": (0.25, 0.40), "face": (0.35, 0.60)}
VOICE_DUPLICATE_THRESHOLD = 0.86  # WavLM x-vector cosine; 0.86 is the model card's same-speaker threshold


MIN_ASR_CONF = 0.5   # below this a wrong transcript is more likely a mishearing than a wrong answer


def check_digits(expected: str, transcript: str, asr_conf: float = 1.0) -> Check:
    """A clearly heard wrong answer fails (a replay says other words); nothing heard, or a wrong answer heard with low
    confidence, is 'could not tell' (passed=None) so a quiet or noisy genuine recording cannot trigger rule R3."""
    observed = normalize_spoken_digits(transcript)
    ok = expected in observed   # 'going to read 4 8 1...' adds a 2; a random 6-digit code cannot appear by chance
    unsure = not ok and (not transcript.strip() or asr_conf < MIN_ASR_CONF)
    return Check(check_id="XMODAL.CHALLENGE.DIGITS", modality="voice+session", kind="consistency",
                 passed=None if unsure else ok, expected=expected,
                 observed=(observed or "(none)") + (f" (speech recognition unsure, confidence {asr_conf:.2f})" if unsure else ""),
                 llr_contribution=0.0 if unsure else -0.9 if ok else 4.0, quality=max(asr_conf, 0.5),
                 model_version="whisper@asr")


def check_head_turn(expected_direction: str, observed: str | None) -> Check:
    """observed: 'left' / 'right' / 'up' / 'down' / 'none' (face seen, no clear move), or None = too few frames with a face
    to tell (passed=None: a dark or badly framed video is not evidence of a replay)."""
    if observed is None:
        return Check(check_id="XMODAL.CHALLENGE.HEAD", modality="face_video+session", kind="consistency",
                     passed=None, expected=expected_direction, observed="face found in too few frames to tell",
                     llr_contribution=0.0, quality=0.0, model_version="pose@2")
    obs = observed
    ok = obs == expected_direction
    return Check(check_id="XMODAL.CHALLENGE.HEAD", modality="face_video+session", kind="consistency",
                 passed=ok, expected=expected_direction, observed=obs,
                 llr_contribution=-0.7 if ok else 3.0, quality=1.0, model_version="pose@2")


PORTRAIT_MARGIN = 0.10   # with a poor ID portrait, a score this close below the threshold is 'could not tell'


def check_face_match(doc_emb, selfie_emb, quality: float = 1.0, kind: str = "face_arcface",
                     portrait_quality: float = 1.0) -> Check:
    """A mismatch on a poor selfie (quality < MIN_QUALITY) is 'could not tell': a tiny or blurry face scores low even for the
    same person, so it must not fire R4 and skip the abstention that asks for a new selfie.
    A poor ID portrait (small, printed, photographed) also pulls the same person below the threshold (0.21 and 0.30 measured
    on one person's two cards, against 0.30-0.59 with clear portraits), but cannot be retaken: a score just below the
    threshold is then 'could not tell', while a clearly different face (different people score near 0) still fails."""
    a, b = np.asarray(doc_emb, float), np.asarray(selfie_emb, float)
    cos = float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))
    thr = FACE_THRESHOLDS[kind][0]
    ok = cos >= thr
    poor_selfie = not ok and quality < MIN_QUALITY
    poor_portrait = not ok and portrait_quality < MIN_QUALITY and cos >= thr - PORTRAIT_MARGIN
    unsure = poor_selfie or poor_portrait
    why = (f" (selfie quality {quality:.2f}: too poor to tell)" if poor_selfie
           else f" (ID portrait quality {portrait_quality:.2f}: too poor to tell a score this close)" if poor_portrait else "")
    llr = 0.0 if unsure else float(np.clip((thr - cos) * 12.0, -3.0, 4.0))
    return Check(check_id="XMODAL.FACE_MATCH", modality="face+document", kind="consistency", passed=None if unsure else ok,
                 expected=f">={thr:.2f}", observed=f"{cos:.2f}" + why,
                 llr_contribution=llr, quality=quality,
                 model_version="arcface-r50" if kind == "face_arcface" else "facenet-vggface2",
                 detail={"cosine": cos, "threshold": thr, "selfie_quality": quality, "portrait_quality": portrait_quality})


def check_duplicate(hits: list[tuple[str, float, str]]) -> Check:
    if hits:
        top = hits[0]
        return Check(check_id="XMODAL.DUPLICATE", modality="session", kind="consistency", passed=False,
                     observed=f"similar to case {top[0]} (sim {top[1]:.2f}) under identity '{top[2]}'",
                     llr_contribution=3.5, quality=1.0, model_version="dedup@1",
                     detail={"hits": [{"case_id": h[0], "sim": h[1], "identity": h[2]} for h in hits[:5]]})
    return Check(check_id="XMODAL.DUPLICATE", modality="session", kind="consistency", passed=True,
                 observed="no conflicting prior applications", llr_contribution=-0.3, quality=1.0,
                 model_version="dedup@1")
