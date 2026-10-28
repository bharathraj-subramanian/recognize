"""Quality-weighted log-likelihood-ratio fusion with abstention (PDF 6.2).

logit(z) = b0 + sum_i w_i * q_i * clip(llr_i, -c, c); Risk = 100 * g(z)
where g is an optional isotonic calibrator. Missing modalities contribute 0.
"""
from __future__ import annotations

import math
import os
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .rules import evaluate_rules
from .schema import Band, Check

CLIP_C = 4.0
MIN_QUALITY = 0.5
MIN_MODALITIES = 2
BANDS = ((30, "approve"), (70, "review"))  # <30 approve, <70 review, else reject
FUSER_PATH = Path(os.environ.get("IDV_FUSER", Path(__file__).resolve().parent.parent / "eval" / "fuser.json"))


def logit(p: float, eps: float = 1e-4) -> float:
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def llr_from_p(p: float, prior: float = 0.5) -> float:
    """Calibrated probability -> LLR relative to the training prior."""
    return logit(p) - logit(prior)


# The AI-image detectors lose their cues on degraded input (measured: pooled AUC 0.84 clean, 0.63 degraded on held-out
# generator families) and re-saved ChatGPT images land at p 0.37-0.47. A score in this band, or from a poor input, is
# "inconclusive": no evidence either way, rather than weak reassurance that the face is real.
UNSURE_P = (0.3, 0.7)


def detector_evidence(p: float, quality: float) -> tuple[float, bool]:
    """(LLR, inconclusive) for an AI-image detector score."""
    if UNSURE_P[0] <= p < UNSURE_P[1] or quality < MIN_QUALITY:
        return 0.0, True
    return llr_from_p(p), False


def band_for(risk: int) -> Band:
    for limit, name in BANDS:
        if risk < limit:
            return name  # type: ignore[return-value]
    return "reject_recommended"


def modalities_of(c: Check) -> list[str]:
    return [m for m in c.modality.split("+") if m != "session"]


MIN_EVIDENCE = 0.05   # |LLR| below this is "nothing found" (e.g. a photo with no metadata): not evidence from that modality


def usable_modalities(checks: list[Check]) -> set[str]:
    return {m for c in checks if c.quality >= MIN_QUALITY and abs(c.llr_contribution) >= MIN_EVIDENCE for m in modalities_of(c)}


def feature_vector(checks: list[Check], slots: list[str]) -> np.ndarray:
    """q-weighted, clipped LLR per canonical check slot, split by sign: [positive parts | negative parts].
    Absent checks contribute 0. The split lets the fuser learn that 'detector fired' is strong evidence
    while 'detector saw nothing' is only weak reassurance (it says nothing about e.g. a replay attack)."""
    by_id = {c.check_id: c for c in checks}
    x = np.zeros(2 * len(slots))
    for i, s in enumerate(slots):
        c = by_id.get(s)
        if c is not None:
            v = c.quality * float(np.clip(c.llr_contribution, -CLIP_C, CLIP_C))
            x[i], x[len(slots) + i] = max(v, 0.0), min(v, 0.0)
    return x


@dataclass
class Fuser:
    slots: list[str] = field(default_factory=list)
    weights: list[float] | None = None
    bias: float = math.log(0.1 / 0.9)  # default prior: ~10% risky before evidence
    cal_x: list[float] | None = None  # isotonic calibrator knots (raw prob -> calibrated prob)
    cal_y: list[float] | None = None

    def raw_prob(self, checks: list[Check]) -> float:
        if self.weights is not None:
            z = self.bias + float(feature_vector(checks, self.slots) @ np.asarray(self.weights))
        else:  # untrained default: unit weights over whatever is present
            z = self.bias + sum(
                c.quality * float(np.clip(c.llr_contribution, -CLIP_C, CLIP_C)) for c in checks
            )
        return sigmoid(z)

    def calibrate(self, p: float) -> float:
        if self.cal_x and self.cal_y:
            return float(np.interp(p, self.cal_x, self.cal_y))
        return p

    def risk(self, checks: list[Check]) -> int:
        p = self.calibrate(self.raw_prob(checks))
        return int(round(100 * min(max(p, 0.0), 1.0)))

    def save(self, path: Path = FUSER_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Fuser":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


_cached: Fuser | None = None


def load_fuser(path: Path = FUSER_PATH) -> Fuser:
    global _cached
    if _cached is None:
        _cached = Fuser.load(path) if Path(path).exists() else Fuser()
    return _cached


def fuse(checks: list[Check], fuser: Fuser | None = None) -> tuple[int | None, Band, list[str], list[str]]:
    """Return (risk, band, rules_fired, modalities_used). risk is None on abstention."""
    fuser = fuser or load_fuser()
    fired, floor = evaluate_rules(checks)
    mods = sorted(usable_modalities(checks))
    if len(mods) < MIN_MODALITIES and not fired:
        return None, "insufficient_evidence", fired, mods
    risk = fuser.risk(checks)
    risk = max(risk, floor)  # rules can only raise risk
    return risk, band_for(risk), fired, mods
