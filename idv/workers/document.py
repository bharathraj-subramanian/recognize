"""Document worker: MRZ integrity (R1) and expiry (R7).
The lines are typed by the reviewer or read from the ID photo by EasyOCR in idcard.analyze_card."""
from __future__ import annotations

from datetime import date

from ..mrz import MRZResult, parse_mrz, parse_yymmdd
from ..schema import Check
from .idcard import MIN_OCR_CONF


def analyze_document(mrz_lines: list[str] | None = None, ocr_conf: float = 1.0, today: date | None = None,
                     from_ocr: bool = False) -> tuple[list[Check], MRZResult | None]:
    """from_ocr: the lines were read from a photo. Then a failed check digit fires R9 (review, 40) instead of R1: one misread
    character ('<' read as 'K') breaks it as surely as a crude fake does, so a person checks it; a typed MRZ keeps R1.
    Checks keep verdicts only: the number, birth date and name in the MRZ are not stored."""
    if not mrz_lines:
        return [], None
    res = parse_mrz(mrz_lines)
    if res is None:   # usually OCR missed or split a line: not evidence either way (a hard rule must not fire on it)
        return [Check(check_id="DOC.MRZ.INTEGRITY", modality="document", kind="consistency", passed=None,
                      llr_contribution=0.0, quality=min(ocr_conf, 0.6),
                      observed="MRZ could not be read as 2 lines of 44 or 3 lines of 30 characters; type the lines to check them",
                      model_version="mrz@1")], None
    q = float(ocr_conf)
    sure = q >= MIN_OCR_CONF   # an unsure OCR read can neither prove nor disprove the document (as in idcard)

    def judged(ok: bool, llr_bad: float, llr_ok: float, trusted: bool) -> tuple[bool | None, float]:
        if not sure or (not ok and not trusted):
            return None, 0.0
        return ok, llr_ok if ok else llr_bad

    passed, llr = judged(res.all_valid, 2.0 if from_ocr else 5.0, -1.5, trusted=True)
    observed = ", ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in res.checks.items())
    detail: dict = {"checks": res.checks}
    if from_ocr and passed is False:
        observed += " (read from the photo: type the MRZ lines to check them)"
        detail["rule"] = "R9"   # review, not the R1 reject: it may be one misread character
    checks = [Check(check_id="DOC.MRZ.INTEGRITY", modality="document", kind="consistency",
                    passed=passed, llr_contribution=llr, quality=q, observed=observed,
                    model_version="mrz@1", detail=detail)]

    exp = parse_yymmdd(res.fields.get("expiry", ""), future_ok=True, today=today)
    if exp is not None:   # an OCR'd expiry counts only when its own check digit confirms the reading
        passed, llr = judged(exp >= (today or date.today()), 2.0, -0.2, trusted=not from_ocr or res.checks.get("expiry", False))
        checks.append(Check(check_id="DOC.MRZ.EXPIRY", modality="document", kind="consistency",
                            passed=passed, llr_contribution=llr, quality=q,
                            observed=exp.isoformat(), model_version="mrz@1"))
    return checks, res
