"""Faithful explanations (PDF 6.5 Phase 3 step 5): templated sentences built only
from check records, ranked by |LLR|. A sentence without a valid citation is dropped."""
from __future__ import annotations

from typing import Callable

from .fusion import MIN_QUALITY, UNSURE_P
from .rules import RULES, rule_for, strong_detector_hits
from .schema import Check, ExplanationLine


def _span_txt(c: Check) -> str:
    if not c.spans:
        return ""
    s = max(c.spans, key=lambda x: x.score)
    return f" between {s.start_s:.1f} s and {s.end_s:.1f} s"


LOW_QUALITY = MIN_QUALITY   # the abstention rule's cut-off: below it a modality does not count as "good"

# check_id -> (sentence when risky, sentence when reassuring)
TEMPLATES: dict[str, Callable[[Check], tuple[str, str]]] = {
    "FACE.IMG.GENERATED": lambda c: (
        f"The face image shows traces of AI generation (p={c.p_synthetic:.2f}).",
        "The face image shows no strong generation traces."),
    "FACE.VIDEO.TEMPORAL": lambda c: (
        f"The face video looks synthetic across sampled frames (p={c.p_synthetic:.2f}).",
        "The face video looks natural across sampled frames."),
    "VOICE.SPOOF.CLS": lambda c: (
        f"The voice shows synthetic-speech traces{_span_txt(c)}.",
        "The voice shows no synthetic-speech traces."),
    "DOC.MRZ.INTEGRITY": lambda c: (
        "The machine-readable zone fails its ICAO 9303 check digits.",
        "The machine-readable zone passes all ICAO 9303 check digits."),
    "DOC.MRZ.EXPIRY": lambda c: (
        "The document has expired.", "The document is within its validity period."),
    "DOC.QR.SIGNATURE": lambda c: (
        "The Aadhaar QR code's UIDAI digital signature is INVALID: the card data has been altered or forged.",
        "The Aadhaar QR code carries a valid UIDAI digital signature (the card data is genuine)."),
    "DOC.QR.PHOTO_MATCH": lambda c: (
        "The photo signed into the Aadhaar QR code is not the person in the selfie.",
        "The photo signed into the Aadhaar QR code matches the selfie."),
    "DOC.QR.FIELDS": lambda c: (
        "The claimed name contradicts the name signed into the Aadhaar QR code.",
        "The claimed name matches the name signed into the Aadhaar QR code."),
    "DOC.ID.NUMBER": lambda c: (
        f"The document number breaks its format rules ({c.observed}).",
        f"The document number follows its format rules ({c.observed})."),
    "DOC.FIELD.NAME_VS_CLAIM": lambda c: (
        "The claimed name does not appear on the document.",
        "The claimed name appears on the document."),
    "DOC.VALIDITY": lambda c: (
        "The document's validity date has passed.", "The document is within its printed validity date."),
    "META.PROVENANCE.AI": lambda c: (
        "Embedded provenance metadata declares the image as AI-generated"
        + (f" (signed as made with {c.detail['maker']})" if c.detail.get("maker") else "") + ".",
        "No declared AI-provenance metadata was found."),
    "META.EXIF.COHERENCE": lambda c: (
        "Image metadata is internally inconsistent.", "Image metadata is coherent."),
    "XMODAL.CHALLENGE.DIGITS": lambda c: (
        "The spoken digits did not match the challenge.",
        "The spoken digits matched the live challenge."),
    "XMODAL.CHALLENGE.HEAD": lambda c: (
        f"The head did not move as asked (asked {c.expected}, saw {c.observed}).",
        f"The head moved as asked ({c.expected})."),
    "XMODAL.FACE_MATCH": lambda c: (
        "The selfie does not match the document portrait closely enough.",
        "The selfie matches the document portrait."),
    "XMODAL.DUPLICATE": lambda c: (
        "The same face or document number is already linked to a different identity.",
        "No conflicting prior applications were found."),
}


def build_explanation(checks: list[Check], max_lines: int = 6) -> list[ExplanationLine]:
    ranked = sorted(checks, key=lambda c: abs(c.llr_contribution), reverse=True)
    lines: list[ExplanationLine] = []
    strong = {c.check_id for c in strong_detector_hits(checks)}
    for c in ranked:
        tpl = TEMPLATES.get(c.check_id)
        if tpl is None or abs(c.llr_contribution) < 0.05:
            continue
        risky, ok = tpl(c)
        text = risky if c.llr_contribution > 0 else ok
        if c.kind == "artifact" and c.quality < LOW_QUALITY:   # detectors lose their cues on poor input (measured on face and voice)
            text += f" The input quality is low (q={c.quality:.2f}), so this is weak evidence."
        rid = rule_for(c)
        if c.passed is False and rid:
            tag = " [policy]" if RULES[rid].policy else ""
            text += f" (rule {rid}{tag})"
        if c.check_id in strong:
            text += " (rule R8: a confident single detector sends the case to review)"
        lines.append(ExplanationLine(text=text, cites=[c.check_id]))
        if len(lines) >= max_lines:
            break
    for c in checks:   # said out loud: an inconclusive detector is neither evidence of AI generation nor reassurance
        if c.detail.get("inconclusive") and c.p_synthetic is not None and len(lines) < max_lines:
            why = (f"the input quality is too low (q={c.quality:.2f})" if c.quality < MIN_QUALITY
                   else f"its score p={c.p_synthetic:.2f} is in the uncertain range {UNSURE_P[0]:.1f} to {UNSURE_P[1]:.1f}")
            lines.append(ExplanationLine(text=f"The AI-image detector is inconclusive on this {'video' if 'VIDEO' in c.check_id else 'face'}: "
                                              f"{why}, so it counts neither for nor against.", cites=[c.check_id]))
    return validate_explanation(lines, checks)


def insufficient_hint(checks: list[Check]) -> str:
    """Why a case abstained and what to add: a verdict needs two independent kinds of usable evidence."""
    from .fusion import usable_modalities
    have = sorted(usable_modalities(checks))
    sources = {c.detail.get("source") for c in checks if c.detail.get("source")}
    ask = []
    weak_face = next((c for c in checks if c.check_id == "FACE.IMG.GENERATED" and c.quality < LOW_QUALITY), None)
    if weak_face is not None:
        ask.append(f"a new selfie: the face in this one is too small or unclear (quality {weak_face.quality:.2f}); "
                   "hold the camera at arm's length, face filling the frame, in good light")
    if "selfie" not in sources:
        ask.append("a selfie (it is compared with the face on the ID card)")
    if "document" not in sources:
        ask.append("the ID card photo")
    ask.append("a voice recording or a short video for more evidence")
    return (f"A verdict needs at least two independent kinds of evidence; this case has "
            f"{', '.join(have) if have else 'none that is usable'}. Add " + "; ".join(ask) + ".")


def validate_explanation(lines: list[ExplanationLine], checks: list[Check]) -> list[ExplanationLine]:
    """Drop any sentence with no citation or a citation to a check that does not exist."""
    known = {c.check_id for c in checks}
    return [l for l in lines if l.cites and all(cid in known for cid in l.cites)]
