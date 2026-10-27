"""Document checks for any card: Aadhaar Secure QR signature (built here in UIDAI's format and signed with a throwaway key,
since a real UIDAI-signed QR cannot be shipped), ID-number rules, printed name, validity, and privacy of what is stored."""
import gzip
import random
from datetime import date

import pytest

from idv.rules import evaluate_rules
from idv.workers import idcard

crypto = pytest.importorskip("cryptography")
from cryptography.hazmat.primitives import hashes  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import padding, rsa  # noqa: E402


def make_qr(name="Test Person", tamper=False):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    fields = ["V2", "2", "123420261026", name, "01-01-2000", "M", "C/O X", "Dist", "", "1", "Loc", "600001", "PO", "State", "St",
              "Sub", "Vtc", "4321"]
    body = b"\xff".join(f.encode() for f in fields) + b"\xff" + b"\xff\x4f\xff\x51fakejp2" + b"\x11" * 32
    sig = key.sign(body, padding.PKCS1v15(), hashes.SHA256())
    if tamper:
        body = body.replace(name.encode(), b"Evil Person")
    data = gzip.compress(body + sig)
    return str(int.from_bytes(data, "big")), [("test", key.public_key())]


def test_genuine_secure_qr_verifies_and_parses():
    text, keys = make_qr()
    qr = idcard.decode_secure_qr(text)
    assert qr["version"] == "V2" and qr["name"] == "Test Person" and qr["dob"] == "01-01-2000"
    assert qr["photo"].startswith(b"\xff\x4f\xff\x51")
    assert idcard.verify_uidai_signature(qr["signed"], qr["signature"], keys) == "test"


def test_altered_secure_qr_fails_the_signature():
    text, keys = make_qr(tamper=True)
    qr = idcard.decode_secure_qr(text)
    assert qr["name"] == "Evil Person"
    assert idcard.verify_uidai_signature(qr["signed"], qr["signature"], keys) is None


def test_real_uidai_certificates_load():
    keys = idcard._uidai_keys()
    assert len(keys) >= 5 and all(k.key_size == 2048 for _, k in keys)


def test_non_qr_text_is_ignored():
    assert idcard.decode_secure_qr("hello") is None and idcard.decode_secure_qr("1" * 600) is None


def _verhoeff_digit(base: str) -> str:
    return next(d for d in "0123456789" if idcard.verhoeff_ok(base + d))


def test_verhoeff():
    assert idcard.verhoeff_ok("2363")              # textbook example: 236 -> check digit 3
    assert not idcard.verhoeff_ok("2364")
    rng = random.Random(0)
    for _ in range(50):
        base = "".join(rng.choice("0123456789") for _ in range(11))
        good = base + _verhoeff_digit(base)
        assert idcard.verhoeff_ok(good)
        bad = good[:5] + str((int(good[5]) + 1) % 10) + good[6:]   # any single changed digit is caught
        assert not idcard.verhoeff_ok(bad)


def test_aadhaar_number_rule_and_masking():
    base = "23456789012"
    num = base + _verhoeff_digit(base)
    ok = idcard.number_check("aadhaar", f"GOVERNMENT OF INDIA\n{num[:4]} {num[4:8]} {num[8:]}", 0.9)
    assert ok.passed is True and num not in ok.observed and num[-4:] in ok.observed
    bad = idcard.number_check("aadhaar", f"{num[:4]} {num[4:8]} {num[8:11]}{(int(num[11]) + 1) % 10}", 0.9)
    assert bad.passed is False and evaluate_rules([bad]) == (["R9"], 40) and "by eye" in bad.observed   # review, not reject
    unsure = idcard.number_check("aadhaar", f"{num[:4]} {num[4:8]} {num[8:11]}{(int(num[11]) + 1) % 10}", 0.2)
    assert unsure.passed is None and evaluate_rules([unsure])[0] == []   # never accuse on unreadable text


def test_pan_pattern_and_surname_letter():
    assert idcard.number_check("pan", "INCOME TAX DEPARTMENT ABCPE1234F", 0.9, "Anna Eriksson").passed is True
    assert idcard.number_check("pan", "INCOME TAX DEPARTMENT ABCPK1234F", 0.9, "Anna Eriksson").passed is False
    assert idcard.number_check("pan", "ABCPS1234X", 0.9, "S Bharathraj").passed is True     # surname may be any word
    assert idcard.number_check("pan", "ABCPS1234X", 0.9, "Bharathraj S").passed is True
    assert idcard.number_check("pan", "INCOME TAX DEPARTMENT no number", 0.9) is None   # a misread is not a forgery


def _with_check_digit(base: str) -> str:
    return base + next(d for d in "0123456789" if idcard.verhoeff_ok(base + d))


def test_vid_on_a_masked_aadhaar_is_not_read_as_the_aadhaar_number():
    vid = _with_check_digit("913456789012345")   # a valid 16-digit VID
    text = f"Government of India\nXXXX XXXX 1234\nVID : {vid[:4]} {vid[4:8]} {vid[8:12]} {vid[12:]}"
    assert idcard.number_check("aadhaar", text, 0.9) is None
    no_label = f"XXXX XXXX 1234\n{vid[:4]} {vid[4:8]} {vid[8:12]} {vid[12:]}"   # VID printed without its label
    assert idcard.number_check("aadhaar", no_label, 0.9) is None


def test_e_aadhaar_wording_is_not_an_expiry(monkeypatch):
    text = "Aadhaar is valid throughout the country\nDownload Date: 12/03/2024\nDOB: 01/01/2000"
    monkeypatch.setattr(idcard, "read_qr", lambda p: None)
    monkeypatch.setattr(idcard, "ocr_lines", lambda p: [(t, 0.9) for t in ["XXXX XXXX 1234", *text.splitlines()]])
    checks = idcard.analyze_card("card.jpg", today=date(2026, 10, 26))
    assert not any(c.check_id == "DOC.VALIDITY" for c in checks) and evaluate_rules(checks)[0] == []


def test_a_blurry_number_line_on_a_clear_card_is_not_a_forgery(monkeypatch):
    num = _with_check_digit("23456789012")
    bad = f"{num[:4]} {num[4:8]} {num[8:11]}{(int(num[11]) + 1) % 10}"   # one digit misread
    lines = [("Government of India", 0.95), ("Name ANNA ERIKSSON", 0.95), ("DOB 01/01/2000", 0.95), ("MALE", 0.95), (bad, 0.2)]
    monkeypatch.setattr(idcard, "read_qr", lambda p: None)
    monkeypatch.setattr(idcard, "ocr_lines", lambda p: lines)
    checks = idcard.analyze_card("card.jpg")
    number = next(c for c in checks if c.check_id == "DOC.ID.NUMBER")
    assert number.passed is None and evaluate_rules(checks)[0] == []


def test_doc_type_detection():
    assert idcard.doc_type("INCOME TAX DEPARTMENT") == "pan"
    assert idcard.doc_type("Union of India DRIVING LICENCE") == "driving_licence"
    assert idcard.doc_type("ELECTION COMMISSION OF INDIA") == "voter_id"
    assert idcard.doc_type("Government of India\n1234 5678 9012") == "aadhaar"
    assert idcard.doc_type("P<INDDOE<<JOHN<<<<<<<<<<<<<") == "passport"
    assert idcard.doc_type("XYZ College Student ID") == "other"


def test_driving_licence_and_validity():
    dl = idcard.number_check("driving_licence", "DRIVING LICENCE TN09 2019 0001234", 0.9)
    assert dl.passed is True
    assert idcard.number_check("driving_licence", "DRIVING LICENCE ZZ09 2019 0001234", 0.9).passed is False
    v = idcard.validity_check("Valid Till 12-05-2021", 0.9, today=date(2026, 10, 26))
    assert v.passed is False and evaluate_rules([v])[0] == ["R7"]
    assert idcard.validity_check("Valid Till 12-05-2031", 0.9, today=date(2026, 10, 26)).passed is True
    split = "Validity (NT)\n12-05-2031\nName X\nAddress Y\nDOB 01-01-1990"   # label and date read as separate lines
    v = idcard.validity_check(split, 0.9, today=date(2026, 10, 26))
    assert v.passed is True and "2031" in v.observed   # the birth date further down is not taken as the expiry
    blurry = "Validity (NT)\nDOB 01-01-1990\nIssue Date 05-06-2015"   # expiry unreadable; birth and issue dates right below
    assert idcard.validity_check(blurry, 0.9, today=date(2026, 10, 26)) is None


def test_claimed_name_on_card():
    assert idcard.name_check("Name: ANNA ERIKSSON\nDOB 01/01/2000", "Anna Eriksson", 0.9).passed is True
    assert idcard.name_check("Name: BO LIND", "Anna Eriksson", 0.9).passed is False
    assert idcard.name_check("anything", "", 0.9) is None


def test_name_on_its_own_ocr_line_is_found():
    card = "GOVERNMENT OF INDIA\nANNA ERIKSSON\nDOB: 01/01/1990\nFEMALE"   # OCR puts each text box on its own line
    assert idcard.name_check(card, "Anna Eriksson", 0.9).passed is True


def test_a_misread_name_line_on_a_clear_card_is_not_someone_elses_card(monkeypatch):
    lines = [("Indian Union Driving Licence", 1.0), ("Name:", 0.98), ("VUAY P G", 0.47), ("DOB 02-08-2006", 0.9)]
    monkeypatch.setattr(idcard, "read_qr", lambda p: None)
    monkeypatch.setattr(idcard, "ocr_lines", lambda p: lines)   # card median 0.94, but the name line itself is unsure
    checks = idcard.analyze_card("card.jpg", claimed={"name": "Vijay P G"})
    name = next(c for c in checks if c.check_id == "DOC.FIELD.NAME_VS_CLAIM")
    assert name.passed is None and evaluate_rules(checks)[0] == []
    lines[2] = ("RAVI KUMAR", 0.95)                               # clearly read, different name: still a mismatch
    name = next(c for c in idcard.analyze_card("card.jpg", claimed={"name": "Vijay P G"})
                if c.check_id == "DOC.FIELD.NAME_VS_CLAIM")
    assert name.passed is False


def test_an_unrelated_smudged_line_does_not_excuse_a_clearly_different_name(monkeypatch):
    lines = [("Indian Union Driving Licence", 1.0), ("Name:", 0.98), ("RAVI KUMAR", 0.95), ("VUAY", 0.3), ("DOB", 0.9)]
    monkeypatch.setattr(idcard, "read_qr", lambda p: None)
    monkeypatch.setattr(idcard, "ocr_lines", lambda p: lines)
    checks = idcard.analyze_card("card.jpg", claimed={"name": "Vijay P G"})
    assert next(c for c in checks if c.check_id == "DOC.FIELD.NAME_VS_CLAIM").passed is False
    assert "R6" in evaluate_rules(checks)[0]


def test_initials_on_the_card_match_the_full_claimed_name():
    assert idcard.name_check("BHARATHRAJ S\nDOB 01/01/1990", "Bharathraj Subramanian", 0.9).passed is True
    assert idcard._name_score("Bharathraj Subramanian", "BHARATHRAJ S") >= 0.8      # also the signed Aadhaar QR name
    assert idcard.name_check("RAVI KUMAR\nDOB 01/01/1990", "Bharathraj Subramanian", 0.9).passed is False


def test_masked_aadhaar_is_recognised():
    assert idcard.doc_type("DOB: 01/01/2000\nMALE\nXXXX XXXX 1234") == "aadhaar"


def test_unreadable_aadhaar_qr_is_noted_but_never_counts(monkeypatch):
    monkeypatch.setattr(idcard, "read_qr", lambda p: None)
    monkeypatch.setattr(idcard, "ocr_lines", lambda p: [("XXXX XXXX 1234", 0.9), ("DOB 01/01/2000", 0.9)])
    checks = idcard.analyze_card("card.jpg")
    note = next(c for c in checks if c.check_id == "DOC.QR.SIGNATURE")
    assert note.passed is None and note.llr_contribution == 0.0 and "close-up" in note.observed
    assert evaluate_rules(checks)[0] == []
