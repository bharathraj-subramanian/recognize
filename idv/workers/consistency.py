"""Cross-modal consistency checks (PDF approach C). These take precomputed observations
(ASR transcript, head-yaw sign, embeddings) so they are testable without models."""
from __future__ import annotations

import numpy as np

from ..schema import Check
from ..session import normalize_spoken_digits

# (match, duplicate) cosine thresholds per embedding space (face.embed_kind()).
# ArcFace R50: 12,403 different-person pairs of public faces exceed 0.191 at 0.1% and 0.221 at 0.01%; real same-person
# selfie-vs-ID pairs measured 0.30-0.59. VGGFace2 FaceNet (fallback): different people reached 0.46, so it is unreliable.
FACE_THRESHOLDS = {"face_arcface": (0.25, 0.40), "face": (0.35, 0.60)}
VOICE_DUPLICATE_THRESHOLD = 0.86  # WavLM x-vector cosine; 0.86 is the model card's same-speaker threshold


def check_digits(expected: str, transcript: str, asr_conf: float = 1.0) -> Check:
    observed = normalize_spoken_digits(transcript)
    ok = observed == expected
    return Check(check_id="XMODAL.CHALLENGE.DIGITS", modality="voice+session", kind="consistency",
                 passed=ok, expected=expected, observed=observed or "(none)",
                 llr_contribution=-0.9 if ok else 4.0, quality=max(asr_conf, 0.5), model_version="whisper@asr")


def check_head_turn(expected_direction: str, observed_yaw_sign: int) -> Check:
    """observed_yaw_sign: +1 = turned right, -1 = turned left, 0 = no turn."""
    obs = {1: "right", -1: "left", 0: "none"}[observed_yaw_sign]
    ok = obs == expected_direction
    return Check(check_id="XMODAL.CHALLENGE.HEAD", modality="face_video+session", kind="consistency",
                 passed=ok, expected=expected_direction, observed=obs,
                 llr_contribution=-0.7 if ok else 3.0, quality=1.0, model_version="pose@1")


def check_face_match(doc_emb, selfie_emb, quality: float = 1.0, age_gap_years: float = 0.0,
                     kind: str = "face_arcface") -> Check:
    a, b = np.asarray(doc_emb, float), np.asarray(selfie_emb, float)
    cos = float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))
    thr = FACE_THRESHOLDS[kind][0] - (0.05 if age_gap_years >= 10 else 0.0)  # widen for old doc photos
    ok = cos >= thr
    llr = float(np.clip((thr - cos) * 12.0, -3.0, 4.0))
    return Check(check_id="XMODAL.FACE_MATCH", modality="face+document", kind="consistency", passed=ok,
                 expected=f">={thr:.2f}", observed=f"{cos:.2f}", llr_contribution=llr, quality=quality,
                 model_version="arcface-r50" if kind == "face_arcface" else "facenet-vggface2",
                 detail={"cosine": cos, "threshold": thr})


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
