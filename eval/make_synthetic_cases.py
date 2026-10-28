"""Compose labelled cases from simulated per-check outputs (PDF 6.5 Phase 3 step 1).

No public dataset pairs face, voice and document of one person, so cases are composed by a scenario
sampler. Detector outputs are simulated (noisy calibrated-ish probabilities), which means any metric
computed on these cases measures the fuser's plumbing, NOT real-world detection accuracy."""
from __future__ import annotations

import numpy as np

from idv.fusion import detector_evidence
from idv.schema import Check

ARTIFACT = {  # check_id -> modality
    "FACE.IMG.GENERATED": "face", "FACE.VIDEO.TEMPORAL": "face_video",
    "VOICE.SPOOF.CLS": "voice",
}
CONSISTENCY = {  # check_id -> (modality, attack LLR, genuine LLR)
    "DOC.MRZ.INTEGRITY": ("document", 5.0, -1.5),
    "XMODAL.CHALLENGE.DIGITS": ("voice+session", 4.0, -0.9),
    "XMODAL.FACE_MATCH": ("face+document", 3.0, -1.0),
    "XMODAL.DUPLICATE": ("face+document", 3.5, -0.3),
    "META.PROVENANCE.AI": ("metadata", 6.0, 0.0),
}
SLOTS = list(ARTIFACT) + list(CONSISTENCY)

FAKES = {  # one dominant signal per attack, so evidence is not collinear (PDF 6.7: portrait swap keeps MRZ intact)
    "genuine": set(),
    "fake_face": {"FACE.IMG.GENERATED", "FACE.VIDEO.TEMPORAL"},
    "fake_voice": {"VOICE.SPOOF.CLS"},
    "forged_mrz": {"DOC.MRZ.INTEGRITY"},
    "face_mismatch": {"XMODAL.FACE_MATCH"},
    "replay": {"XMODAL.CHALLENGE.DIGITS"},
    "synthetic_identity": {"XMODAL.DUPLICATE"},
    "ai_declared": {"META.PROVENANCE.AI"},
    "all_fake": set(SLOTS),
}
SCENARIOS = list(FAKES)


# Detector separability d' = sqrt(2) * Phi^-1(AUC) from MEASURED AUCs (see PROGRESS.md), so the simulated fuser data does not
# assume better detectors than we have. FACE.IMG.GENERATED: pooled leave-one-generator-out AUC 0.84 (eval/reports).
# VOICE.SPOOF.CLS: out-of-domain AUC 0.944. FACE.VIDEO.TEMPORAL is NOT measured: an assumed value.
# No DOC.TAMPER.MAP: the only tamper detector built was at chance on documents (eval/reports/tamper_metrics.txt), so the
# score has no slot for it rather than a weight learned from a simulated detector that does not exist.
DPRIME = {"FACE.IMG.GENERATED": 1.41, "FACE.VIDEO.TEMPORAL": 1.41, "VOICE.SPOOF.CLS": 2.25}


def sample_case(rng: np.random.Generator, scenario: str, quality_floor: float = 0.4) -> tuple[list[Check], int]:
    fakes = FAKES[scenario]
    checks: list[Check] = []
    for cid, mod in ARTIFACT.items():
        fake = cid in fakes
        q = float(rng.uniform(quality_floor, 1.0))
        d = DPRIME[cid] * (0.5 + 0.5 * q)          # poor input quality -> less informative detector
        s_obs = rng.normal(d / 2 if fake else -d / 2, 1.0)
        llr = d * s_obs                             # equal-variance Gaussian => LLR is d' * s: a calibrated detector
        p = 1 / (1 + np.exp(-llr))
        if cid.startswith("FACE."):                 # as the product does: a mid-range or poor-input face score is no evidence
            llr = detector_evidence(float(p), q)[0]
        checks.append(Check(check_id=cid, modality=mod, kind="artifact", p_synthetic=float(p),
                            llr_contribution=float(llr), quality=q, model_version="sim@1"))
    for cid, (mod, atk, gen) in CONSISTENCY.items():
        fake = cid in fakes
        checks.append(Check(check_id=cid, modality=mod, kind="consistency", passed=not fake,
                            llr_contribution=float(rng.normal(atk if fake else gen, 0.4)),
                            quality=float(rng.uniform(0.6, 1.0)), model_version="sim@1"))
    return checks, int(scenario != "genuine")


def dropout(checks: list[Check], rng: np.random.Generator, p: float = 0.3, keep_min_modalities: int = 2) -> list[Check]:
    """Modality dropout: randomly remove whole modalities (PDF risk 5)."""
    mods = sorted({m for c in checks for m in c.modality.split("+") if m != "session"})
    gone = {m for m in mods if rng.random() < p}
    kept = [c for c in checks if not (set(c.modality.split("+")) - {"session"}) & gone]
    left = {m for c in kept for m in c.modality.split("+") if m != "session"}
    return kept if len(left) >= keep_min_modalities else checks


def make_dataset(n: int, seed: int, attack_frac: float = 0.4):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sc = "genuine" if rng.random() > attack_frac else str(rng.choice(SCENARIOS[1:]))
        checks, y = sample_case(rng, sc)
        out.append((dropout(checks, rng), y, sc))
    return out
