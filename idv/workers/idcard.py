"""Identity-document checks from the card image itself, for any card.

* Aadhaar Secure QR: the QR payload is digitally signed by UIDAI (RSA-2048, SHA-256). The signature is verified offline
  against UIDAI's published certificates (idv/certs/uidai, from uidai.gov.in "Data and Downloads"). A changed name,
  number or photo cannot keep a valid signature, so this is proof, not a score. The photo inside the QR is then
  compared with the selfie (a card with a swapped printed photo still carries the true holder in its QR).
* Every card: OCR (EasyOCR) -> document type -> ID-number rules (Aadhaar Verhoeff check digit, PAN pattern and surname
  letter, driving-licence and voter-ID patterns), printed name vs the claimed name, validity date.
  These are consistency checks: they catch invented numbers and edited text, not a careful forgery of a card with no QR.
Privacy: checks keep verdicts and masked numbers only; no name, address, photo or full number read from a card is stored.
"""
from __future__ import annotations

import re
import zlib
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .. import models
from ..schema import Check

CERT_DIR = Path(__file__).resolve().parent.parent / "certs" / "uidai"
MIN_OCR_CONF = 0.5     # below this an OCR'd field is too unsure to accuse anyone of forgery
NAME_LINE_MIN = 0.6    # a line this similar to the claimed name is the name line (its own OCR confidence then decides)

# ------------------------------------------------------------------ Verhoeff (Aadhaar's last digit)
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
      [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1], [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
      [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
      [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1], [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(number: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


# ------------------------------------------------------------------ Aadhaar Secure QR
def _uidai_keys():
    from cryptography import x509
    keys = []
    for p in sorted(CERT_DIR.glob("*.cer")):
        raw = p.read_bytes()
        cert = x509.load_pem_x509_certificate(raw) if raw.lstrip().startswith(b"-----") else x509.load_der_x509_certificate(raw)
        keys.append((p.stem, cert.public_key()))
    return keys


def decode_secure_qr(text: str) -> dict | None:
    """Parse UIDAI's Secure QR (a big decimal number -> gzip -> 0xFF-separated fields, JPEG2000 photo, 256-byte signature).
    None if the text is not a Secure QR."""
    if not text or not text.strip().isdigit() or len(text.strip()) < 500:
        return None
    n = int(text.strip())
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    try:
        data = zlib.decompress(raw, 16 + zlib.MAX_WBITS)
    except zlib.error:
        return None
    if len(data) < 300:
        return None
    signed, signature = data[:-256], data[-256:]
    v2 = data[:2] == b"V2"
    n_text = 18 if v2 else 16          # V2 adds a version field and the mobile number's last 4 digits
    fields, pos = [], 0
    for _ in range(n_text):
        end = data.find(b"\xff", pos)
        if end < 0:
            break
        fields.append(data[pos:end].decode("iso-8859-1"))
        pos = end + 1
    off = 1 if v2 else 0
    get = lambda i: fields[i + off] if len(fields) > i + off else ""
    indicator = int(get(0)) if get(0).isdigit() else 0          # 0 none, 1 email hash, 2 mobile hash, 3 both
    photo = data[pos: len(data) - 256 - 32 * {0: 0, 1: 1, 2: 1, 3: 2}.get(indicator, 0)]
    return {"version": "V2" if v2 else "V1", "reference_id": get(1), "name": get(2), "dob": get(3), "gender": get(4),
            "photo": photo, "signed": signed, "signature": signature}


def verify_uidai_signature(signed: bytes, signature: bytes, keys=None) -> str | None:
    """Name of the UIDAI certificate whose key verifies the signature, or None."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    for name, key in (keys if keys is not None else _uidai_keys()):
        try:
            key.verify(signature, signed, padding.PKCS1v15(), hashes.SHA256())
            return name
        except InvalidSignature:
            continue
    return None


def read_qr(path) -> str | None:
    """QR text from a card photo. Dense codes are hard to read from a photo, so try the straightened, enlarged and
    binarised QR region too."""
    import cv2
    try:
        import zxingcpp
    except ImportError:
        return None
    img = cv2.imread(str(path))
    if img is None:
        return None
    variants = [img]
    ok, pts = cv2.QRCodeDetector().detect(img)
    if ok and pts is not None:
        p = pts.reshape(-1, 2).astype(np.float32)
        S = 1200
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        warp = cv2.warpPerspective(g, cv2.getPerspectiveTransform(p, np.float32([[0, 0], [S, 0], [S, S], [0, S]])), (S, S))
        warp = cv2.copyMakeBorder(warp, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
        variants += [warp, cv2.resize(warp, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
                     cv2.threshold(warp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
                     cv2.adaptiveThreshold(warp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 5)]
    for v in variants:
        for r in zxingcpp.read_barcodes(v):
            if r.text:
                return r.text
    return None


# ------------------------------------------------------------------ OCR and document type
def ocr_lines(path) -> list[tuple[str, float]]:
    reader = models.ocr()
    if reader is None:
        return []
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        return []
    s = 1600 / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)   # big phone photos: same text, 3x faster
    return [(t.strip(), float(c)) for _, t, c in reader.readtext(img) if t.strip()]


PAN_RE = re.compile(r"\b([A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z])\b")
# 12 digits not touching more digits: a 16-digit VID (Virtual ID) must not be read as the Aadhaar number
AADHAAR_RE = re.compile(r"(?<!\d)(?<!\d )(\d{4})\s?(\d{4})\s?(\d{4})(?!\s?\d)")
MASKED_AADHAAR_RE = re.compile(r"\bX{4}\s?X{4}\s?\d{4}\b")
DL_RE = re.compile(r"\b([A-Z]{2})[- ]?(\d{2})[- ]?((?:19|20)\d{2})[- ]?(\d{7})\b")
EPIC_RE = re.compile(r"\b([A-Z]{3}\d{7})\b")
DATE_RE = re.compile(r"\b(\d{2})[-/.](\d{2})[-/.]((?:19|20)\d{2})\b")
STATES = set("AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TN TR TS UK UP WB".split())


def doc_type(text: str) -> str:
    t = text.upper()
    if "<<" in t:
        return "passport"
    if "INCOME TAX" in t or "PERMANENT ACCOUNT" in t or PAN_RE.search(t):
        return "pan"
    if "DRIVING" in t or "LICENCE" in t or "LICENSE" in t:
        return "driving_licence"
    if "ELECTION" in t or "ELECTOR" in t:
        return "voter_id"
    if ("AADHAAR" in t or "UIDAI" in t or "UNIQUE IDENTIFICATION" in t or MASKED_AADHAAR_RE.search(t)
            or "GOVERNMENT OF INDIA" in t and AADHAAR_RE.search(t)):
        return "aadhaar"   # the masked form XXXX XXXX 1234 is UIDAI's own privacy format; the header is logo artwork
    return "other"


def _mask(s: str) -> str:
    return "*" * max(len(s) - 4, 0) + s[-4:]


def _words(s: str) -> list[str]:
    return re.sub(r"[^A-Z]", " ", s.upper()).split()   # a line break is a word break: OCR puts each text box on its own line


def _name_score(a: str, b: str) -> float:
    """Mean over the words of `a` of the best match in `b`. An initial ("S") matches any word starting with that letter:
    cards often print "BHARATHRAJ S" for "Bharathraj Subramanian"."""
    a, b = _words(a), _words(b)
    if not a or not b:
        return 0.0

    def sim(w: str, x: str) -> float:
        return 1.0 if min(len(w), len(x)) == 1 and w[0] == x[0] else SequenceMatcher(None, w, x).ratio()
    return float(np.mean([max(sim(w, x) for x in b) for w in a]))


def _doc(check_id, passed, llr, q, observed, expected=None, detail=None, version="idcard@1") -> Check:
    return Check(check_id=check_id, modality="document", kind="consistency", passed=passed, llr_contribution=llr,
                 quality=q, observed=observed, expected=expected, model_version=version, detail=detail or {})


def _number(ok: bool, sure: bool, llr_ok: float, conf: float, observed: str, expected: str, kind: str) -> Check:
    """The number is read from a photo, and one misread character (8 for 3, NH for MH) breaks a check digit or format rule,
    while a crude fake breaks it too. So a sure failure fires R9 (review, 40), not a reject: a person checks the number by
    eye. An unsure read (confidence < MIN_OCR_CONF) is 'could not tell'."""
    passed = ok if sure else None
    if not ok:
        observed += " (read from the photo: check the number on the card by eye)"
    llr = (llr_ok if ok else 2.0) if sure else 0.0
    return _doc("DOC.ID.NUMBER", passed, llr, conf, observed, expected, {"doc_type": kind})


def number_check(kind: str, text: str, conf: float, claimed_name: str = "", today: date | None = None) -> Check | None:
    """Rules of the ID number printed on the card. Judged only at OCR confidence >= MIN_OCR_CONF; a failure fires R9 (review)."""
    T = text.upper().replace("O", "0") if kind == "aadhaar" else text.upper()
    sure = conf >= MIN_OCR_CONF
    if kind == "aadhaar":
        m = AADHAAR_RE.search("\n".join(l for l in T.splitlines() if "VID" not in l))
        if not m:
            return None
        num = "".join(m.groups())
        ok = verhoeff_ok(num)
        return _number(ok, sure, -0.8, conf, f"Aadhaar {_mask(num)}: check digit {'valid' if ok else 'INVALID'}",
                       "valid Verhoeff check digit", kind)
    if kind == "pan":
        m = PAN_RE.search(T)
        if not m:
            return None   # usually one misread character, not a forgery: no evidence either way
        pan = m.group(1)
        # individuals: 5th letter = surname initial. Any word may be the surname (initials, father's name first, typing order)
        initials = {w[0] for w in _words(claimed_name)}
        ok = not initials or pan[3] != "P" or pan[4] in initials
        return _number(ok, sure, -0.6, conf,
                       f"PAN {_mask(pan)}: pattern valid" + ("" if ok else "; 5th letter is no initial of the claimed name"),
                       "pattern + surname initial", kind)
    if kind == "driving_licence":
        m = DL_RE.search(T)
        if not m:
            return None
        st, _, yr, _ = m.groups()
        ok = st in STATES and int(yr) <= (today or date.today()).year
        return _number(ok, sure, -0.5, conf,
                       f"licence number {_mask(''.join(m.groups()))}: {'valid' if ok else 'INVALID'} state/year",
                       "state code + RTO + year + serial", kind)
    if kind == "voter_id":
        m = EPIC_RE.search(T)
        if not m:
            return None
        return _number(True, sure, -0.4, conf, f"EPIC {_mask(m.group(1))}: pattern valid", "AAA9999999", kind)
    return None


def validity_check(text: str, conf: float, today: date | None = None) -> Check | None:
    """Expiry for licences: the latest date on a "valid till / expires / upto" line or the two lines after it (OCR often
    reads the label and its date as separate lines). Dates elsewhere on the card (birth, issue) are not read as an expiry."""
    dates = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not re.search(r"VALID|EXPIR|TILL|UPTO", line.upper()):
            continue
        window = [l for l in lines[i:i + 3] if not re.search(r"DOB|BIRTH|ISSUE", l.upper())]   # those dates are not expiries
        for d, m, y in DATE_RE.findall("\n".join(window)):
            try:
                dates.append(date(int(y), int(m), int(d)))
            except ValueError:
                pass
    if not dates:
        return None
    end = max(dates)
    ok = end >= (today or date.today())
    sure = conf >= MIN_OCR_CONF
    return _doc("DOC.VALIDITY", ok if sure else None, (-0.3 if ok else 2.0) if sure else 0.0, conf,
                f"valid until {end.year}" if ok else f"expired in {end.year}", "not expired", {})


def name_check(text: str, claimed_name: str, conf: float) -> Check | None:
    if not claimed_name.strip():
        return None
    words = [w for w in _words(claimed_name) if len(w) > 1]
    if not words:
        return None
    s = _name_score(" ".join(words), text)
    ok = s >= 0.8
    sure = conf >= MIN_OCR_CONF
    return _doc("DOC.FIELD.NAME_VS_CLAIM", ok if sure else None, (-0.7 if ok else 2.0) if sure else 0.0, conf,
                f"claimed name {'found' if ok else 'NOT found'} on the card (similarity {s:.2f})", ">= 0.80", {})


# ------------------------------------------------------------------ entry point
def analyze_card(path, selfie_embedding=None, claimed: dict | None = None, today: date | None = None) -> list[Check]:
    claimed = claimed or {}
    checks: list[Check] = []
    qr = decode_secure_qr(read_qr(path) or "")
    if qr is not None:
        signer = verify_uidai_signature(qr["signed"], qr["signature"])
        checks.append(_doc("DOC.QR.SIGNATURE", signer is not None, -3.0 if signer else 6.0, 1.0,
                           f"UIDAI signature {'valid' if signer else 'INVALID'} (Secure QR {qr['version']})",
                           "valid UIDAI digital signature", {"doc_type": "aadhaar", "certificate": signer or ""}, "uidai-secure-qr"))
        if signer and selfie_embedding is not None and qr["photo"]:
            checks += _qr_photo_match(qr["photo"], selfie_embedding)
        if signer and claimed.get("name"):
            s = _name_score(claimed["name"], qr["name"])
            checks.append(_doc("DOC.QR.FIELDS", s >= 0.8, -1.0 if s >= 0.8 else 3.0, 1.0,
                               f"claimed name {'matches' if s >= 0.8 else 'does NOT match'} the signed QR name", ">= 0.80",
                               {}, "uidai-secure-qr"))
    lines = ocr_lines(path)
    if not lines:
        return checks
    text = "\n".join(t for t, _ in lines)
    conf = float(np.median([c for _, c in lines]))
    kind = "aadhaar" if qr is not None else doc_type(text)
    if kind == "aadhaar" and qr is None:   # no evidence either way; tells the reviewer how to get the proof
        checks.append(_doc("DOC.QR.SIGNATURE", None, 0.0, 0.0, "Aadhaar detected but its QR code could not be read from this "
                           "photo: upload a close-up of the QR (or a screenshot of the e-Aadhaar) to verify UIDAI's signature",
                           "readable Secure QR", {"doc_type": "aadhaar"}, "uidai-secure-qr"))
    if kind == "passport":
        from .document import analyze_document
        mrz = [(t.replace(" ", ""), c) for t, c in lines if t.count("<") >= 3 and len(t.replace(" ", "")) in (30, 44)]
        mrz = mrz[-3:] if len(mrz) >= 3 else mrz[-2:]
        if mrz:   # judged with the MRZ lines' own confidence, not the card's
            checks += analyze_document([t for t, _ in mrz], ocr_conf=min(c for _, c in mrz), today=today, from_ocr=True)[0]
    else:
        # A number is judged with the confidence of the line it was read from, not the card's average: one blurry
        # number line on an otherwise clear card must not count as a forgery.
        number = next((c for t, lc in lines if (c := number_check(kind, t, lc, claimed.get("name", ""), today))), None)
        expiry = validity_check(text, conf, today) if kind == "driving_licence" else None   # passports: MRZ expiry
        # The name too is judged with the confidence of the line it was read from: "VIJAY" read as "VUAY" at 0.47 on a card
        # with median 0.76 is a misread, not someone else's card.
        # Only a line that resembles the claimed name gives its confidence ("VUAY P G" vs "Vijay P G": 0.67): an unrelated
        # smudged line must not excuse a clearly printed different name.
        name = claimed.get("name", "")
        best = max(lines, key=lambda l: _name_score(name, l[0])) if name.strip() else None
        name_conf = best[1] if best and _name_score(name, best[0]) >= NAME_LINE_MIN else conf
        for c in (number, expiry, name_check(text, name, name_conf)):
            if c is not None:
                checks.append(c)
    for c in checks:
        c.detail.setdefault("doc_type", kind)
    return checks


def _qr_photo_match(jp2: bytes, selfie_embedding) -> list[Check]:
    """The signed QR photo vs the selfie. The QR photo is small (about 60x80 px), so it is enlarged before detection."""
    import io
    from PIL import Image
    from . import face
    try:
        im = Image.open(io.BytesIO(jp2)).convert("RGB")
    except Exception:
        return []
    im = im.resize((im.width * 4, im.height * 4), Image.BICUBIC)
    obs = face.detect(im)
    e = face.embed(im, obs) if obs is not None else None
    if e is None:
        return []
    from ..fusion import MIN_QUALITY
    from .consistency import FACE_THRESHOLDS
    kind = face.embed_kind()
    thr = FACE_THRESHOLDS[kind][0]
    q = face.face_quality(obs.image, obs)
    cos = float(np.dot(e, selfie_embedding) / (np.linalg.norm(e) * np.linalg.norm(selfie_embedding) or 1.0))
    ok = cos >= thr
    unsure = not ok and q < MIN_QUALITY   # a poor face scores low even for the same person: not evidence of a mismatch
    return [_doc("DOC.QR.PHOTO_MATCH", None if unsure else ok,
                 0.0 if unsure else float(np.clip((thr - cos) * 12.0, -3.0, 4.0)), q,
                 f"{cos:.2f}" + (f" (QR photo quality {q:.2f}: too poor to tell)" if unsure else ""), f">={thr:.2f}",
                 {"cosine": cos}, "uidai-secure-qr+" + kind)]
