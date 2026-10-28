import time

import numpy as np

from idv import session, store
from idv.explain import build_explanation, validate_explanation
from idv.fusion import fuse
from idv.mrz import check_digit, parse_mrz
from idv.pipeline import run_case
from idv.rules import evaluate_rules
from idv.schema import Check, ExplanationLine

# ICAO 9303 specimen passport (Utopia, Anna Maria Eriksson)
TD3 = ["P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
       "L898902C36UTO7408122F1204159ZE184226B<<<<<10"]


def c(cid, mod, llr, q=1.0, passed=None):
    return Check(check_id=cid, modality=mod, kind="consistency", llr_contribution=llr, quality=q, passed=passed)


def test_check_digit_known_vectors():
    assert check_digit("L898902C3") == 6
    assert check_digit("740812") == 2
    assert check_digit("120415") == 9


def test_td3_specimen_valid_and_tamper_detected():
    assert parse_mrz(TD3).all_valid
    bad = [TD3[0], TD3[1][:13] + "8" + TD3[1][14:]]  # alter DOB digit
    r = parse_mrz(bad)
    assert not r.all_valid and not r.checks["dob"]


def test_rules_only_raise_risk():
    checks = [c("DOC.MRZ.INTEGRITY", "document", -1.5, passed=False), c("META.PROVENANCE.AI", "metadata", 0.0)]
    fired, floor = evaluate_rules(checks)
    assert fired == ["R1"] and floor == 85
    risk, band, _, _ = fuse(checks)
    assert risk >= 85 and band == "reject_recommended"


def test_abstain_with_one_modality():
    risk, band, fired, _ = fuse([c("META.EXIF.COHERENCE", "metadata", 0.0)])
    assert risk is None and band == "insufficient_evidence" and not fired


def test_two_modalities_score_even_if_third_absent():
    risk, band, _, mods = fuse([c("XMODAL.FACE_MATCH", "face+document", -1.0, passed=True), c("VOICE.SPOOF.CLS", "voice", -2.0)])
    assert risk is not None and band == "approve" and set(mods) == {"face", "document", "voice"}   # no video, no MRZ


def test_low_quality_modality_not_counted():
    _, band, _, _ = fuse([c("META.EXIF.COHERENCE", "metadata", 0.0), c("FACE.IMG.GENERATED", "face", 0.0, q=0.2)])
    assert band == "insufficient_evidence"


def test_uncited_explanations_dropped():
    checks = [c("XMODAL.CHALLENGE.DIGITS", "voice+session", 4.0, passed=False)]
    lines = [ExplanationLine(text="ok", cites=["XMODAL.CHALLENGE.DIGITS"]),
             ExplanationLine(text="made up", cites=[]), ExplanationLine(text="ghost", cites=["NOPE"])]
    assert [l.text for l in validate_explanation(lines, checks)] == ["ok"]
    assert all(l.cites for l in build_explanation(checks))


def test_session_expiry_and_tamper():
    ch = session.issue_challenge(now=1000.0)
    assert session.verify_token(ch.token, now=1010.0)["digits"] == ch.digits
    assert session.verify_token(ch.token, now=1031.0) is None
    assert session.verify_token(ch.token[:-2] + "00", now=1010.0) is None


def test_spoken_digits():
    assert session.normalize_spoken_digits("four eight one nine oh 2") == "481902"


def test_pipeline_replay_fires_r3_and_duplicate_fires_r5():
    con = store.connect(":memory:")
    face = np.random.default_rng(0).normal(size=512)
    a = run_case(claimed={"doc_number": "L898902C3"}, mrz_lines=TD3, challenge_digits="481902",
                 transcript="four eight one nine zero two", selfie_embedding=face, doc_embedding=face, con=con)
    assert a.band == "approve" and not a.rules_fired
    b = run_case(claimed={"doc_number": "X1"}, mrz_lines=TD3, challenge_digits="123456",
                 transcript="one one one", selfie_embedding=face, doc_embedding=face, con=con)
    assert "R3" in b.rules_fired and "R5" in b.rules_fired
    assert b.risk >= 80
