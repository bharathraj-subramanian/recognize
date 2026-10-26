"""Document worker: MRZ integrity (R1), expiry (R7), MRZ vs printed fields (R6).
OCR of the MRZ from an image is optional (needs a model); callers may pass the lines directly."""
from __future__ import annotations

from datetime import date

from ..mrz import MRZResult, parse_mrz, parse_yymmdd
from ..schema import Check


def ocr_mrz_lines(image_path: str) -> list[str] | None:
    """Best-effort MRZ OCR. Returns None if no OCR backend is installed or nothing found."""
    try:
        from paddleocr import PaddleOCR  # type: ignore
    except Exception:
        return None
    try:
        res = PaddleOCR(lang="en", show_log=False).ocr(image_path, cls=False)
        lines = [t[1][0].replace(" ", "") for page in res or [] for t in page or []]
        cand = [l for l in lines if l.count("<") >= 3 and len(l) in (30, 44)]
        return cand[-3:] if cand else None
    except Exception:
        return None


def analyze_document(mrz_lines: list[str] | None = None, printed: dict[str, str] | None = None,
                     ocr_conf: float = 1.0, today: date | None = None) -> tuple[list[Check], MRZResult | None]:
    """printed: optional visual-zone fields {doc_number, dob(YYMMDD), expiry(YYMMDD), surname}."""
    if not mrz_lines:
        return [], None
    res = parse_mrz(mrz_lines)
    if res is None:
        return [Check(check_id="DOC.MRZ.INTEGRITY", modality="document", kind="consistency", passed=False,
                      llr_contribution=2.0, quality=min(ocr_conf, 0.6), observed="unparseable MRZ shape",
                      model_version="mrz@1")], None
    q = float(ocr_conf)
    checks = [Check(check_id="DOC.MRZ.INTEGRITY", modality="document", kind="consistency",
                    passed=res.all_valid, llr_contribution=5.0 if not res.all_valid else -1.5, quality=q,
                    observed=", ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in res.checks.items()),
                    model_version="mrz@1", detail={"fields": res.fields, "checks": res.checks})]

    exp = parse_yymmdd(res.fields.get("expiry", ""), future_ok=True, today=today)
    if exp is not None:
        expired = exp < (today or date.today())
        checks.append(Check(check_id="DOC.MRZ.EXPIRY", modality="document", kind="consistency",
                            passed=not expired, llr_contribution=2.0 if expired else -0.2, quality=q,
                            observed=exp.isoformat(), model_version="mrz@1"))
    if printed:
        bad = [k for k in ("doc_number", "dob", "expiry", "surname")
               if k in printed and printed[k].strip().upper().replace(" ", "")
               != res.fields.get(k, "").strip().upper().replace(" ", "")]
        checks.append(Check(check_id="DOC.FIELD.MRZ_VS_VISUAL", modality="document", kind="consistency",
                            passed=not bad, llr_contribution=4.0 if bad else -1.0, quality=q,
                            observed=("mismatch: " + ", ".join(bad)) if bad else "all fields agree",
                            model_version="mrz@1"))
    return checks, res
