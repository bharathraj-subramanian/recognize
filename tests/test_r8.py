from idv.fusion import fuse
from idv.pipeline import run_case
from idv.rules import evaluate_rules, strong_detector_hits
from idv.schema import Check


def art(cid, mod, p, q):
    return Check(check_id=cid, modality=mod, kind="artifact", p_synthetic=p, quality=q, llr_contribution=0.0)


def ok(cid, mod, llr=-1.0):
    return Check(check_id=cid, modality=mod, kind="consistency", passed=True, llr_contribution=llr, quality=1.0)


def test_strong_detector_needs_both_confidence_and_quality():
    assert strong_detector_hits([art("VOICE.SPOOF.CLS", "voice", 0.95, 0.8)])
    assert not strong_detector_hits([art("VOICE.SPOOF.CLS", "voice", 0.85, 0.9)])   # not confident enough
    assert not strong_detector_hits([art("VOICE.SPOOF.CLS", "voice", 0.99, 0.5)])   # poor input quality
    assert not strong_detector_hits([ok("DOC.MRZ.INTEGRITY", "document")])           # consistency checks never count


def test_r8_floors_risk_into_review_not_reject():
    checks = [art("VOICE.SPOOF.CLS", "voice", 0.95, 0.9), ok("DOC.MRZ.INTEGRITY", "document"),
              ok("XMODAL.CHALLENGE.DIGITS", "voice+session"), ok("META.EXIF.COHERENCE", "metadata")]
    fired, floor = evaluate_rules(checks)
    assert fired == ["R8"] and floor == 40
    risk, band, _, _ = fuse(checks)
    assert risk >= 40 and band == "review"          # outvoted by passes before; now at least review


def test_r8_alone_prevents_abstention_but_weak_detector_does_not():
    _, band, fired, _ = fuse([art("FACE.IMG.GENERATED", "face", 0.97, 0.9)])
    assert band == "review" and fired == ["R8"]
    _, band2, fired2, _ = fuse([art("FACE.IMG.GENERATED", "face", 0.6, 0.9)])
    assert band2 == "insufficient_evidence" and not fired2


def test_r8_is_cited_in_the_explanation():
    case = run_case(extra_checks=[Check(check_id="VOICE.SPOOF.CLS", modality="voice", kind="artifact", p_synthetic=0.97,
                                        quality=0.9, llr_contribution=3.5),
                                  ok("DOC.MRZ.INTEGRITY", "document")])
    assert "R8" in case.rules_fired
    line = next(l for l in case.explanation if "VOICE.SPOOF.CLS" in l.cites)
    assert "R8" in line.text
