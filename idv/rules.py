"""Hard-fail / floor rules R1-R7 (PDF 6.2). Rules run before fusion and can only
raise risk. The PDF's effect column was ambiguous in the source PDF text layer; the
mapping below follows the rule semantics (R5 is a policy reject, not fraud)."""
from __future__ import annotations

from dataclasses import dataclass

from .schema import Check


@dataclass(frozen=True)
class Rule:
    rule_id: str
    name: str
    floor: int
    policy: bool = False


RULES = {
    "R1": Rule("R1", "Document integrity (MRZ check digits / UIDAI signature)", 85),
    "R2": Rule("R2", "Declared AI provenance", 90),
    "R3": Rule("R3", "Challenge failure", 80),
    "R4": Rule("R4", "Face mismatch", 85),
    "R5": Rule("R5", "Duplicate identity", 70, policy=True),
    "R6": Rule("R6", "Field contradiction", 70),
    "R7": Rule("R7", "Expired document", 60),
    # Not in the PDF's R1-R7: added so one confident artifact detector cannot be outvoted by passing consistency checks
    # (PDF risk 4: "review" is the safe landing for a single detector; auto-reject needs a hard rule or agreeing modalities).
    "R8": Rule("R8", "Strong single detector", 40),
    # A number or MRZ read from the photo that breaks its check digit or format: a crude fake, or one misread character.
    # Review (40) brings it to a person without auto-rejecting a genuine card (a typed MRZ that fails is R1).
    "R9": Rule("R9", "Check digit / format failure on a number read from the photo", 40),
}

STRONG_P = 0.90   # detector confidence that the evidence is synthetic
STRONG_Q = 0.70   # input quality; a confident score on poor input is not trusted (PDF: quality-weighted evidence)


def strong_detector_hits(checks: list[Check]) -> list[Check]:
    return [c for c in checks if c.kind == "artifact" and c.p_synthetic is not None
            and c.p_synthetic >= STRONG_P and c.quality >= STRONG_Q]

# check_id -> rule fired when that check has passed == False
CHECK_TO_RULE = {
    "DOC.MRZ.INTEGRITY": "R1",
    "META.PROVENANCE.AI": "R2",
    "XMODAL.CHALLENGE.DIGITS": "R3",
    "XMODAL.CHALLENGE.HEAD": "R3",
    "XMODAL.FACE_MATCH": "R4",
    "XMODAL.DUPLICATE": "R5",
    "DOC.MRZ.EXPIRY": "R7",
    "DOC.QR.SIGNATURE": "R1",
    "DOC.QR.PHOTO_MATCH": "R4",
    "DOC.QR.FIELDS": "R6",
    "DOC.FIELD.NAME_VS_CLAIM": "R6",
    "DOC.VALIDITY": "R7",
    "DOC.ID.NUMBER": "R9",
}


def rule_for(c: Check) -> str | None:
    """The rule a failed check fires: its own detail["rule"] when it set one (an MRZ read from a photo: R9 instead of R1)."""
    return c.detail.get("rule") or CHECK_TO_RULE.get(c.check_id)


def evaluate_rules(checks: list[Check]) -> tuple[list[str], int]:
    """Return (rules fired, risk floor)."""
    fired: list[str] = []
    for c in checks:
        rid = rule_for(c)
        if rid and c.passed is False and rid not in fired:
            fired.append(rid)
    if strong_detector_hits(checks):
        fired.append("R8")
    floor = max((RULES[r].floor for r in fired), default=0)
    return fired, floor
