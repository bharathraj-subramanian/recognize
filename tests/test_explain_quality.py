"""A detector verdict on poor-quality input must be worded as weak evidence (a genuine low-quality photo scored p=0.90)."""
from idv.explain import build_explanation
from idv.schema import Check


def face_check(q: float, p: float = 0.90, llr: float = 2.16) -> Check:
    return Check(check_id="FACE.IMG.GENERATED", modality="face", kind="artifact", p_synthetic=p, quality=q,
                 llr_contribution=llr, model_version="test")


def test_low_quality_detector_sentence_is_hedged_and_still_cited():
    (line,) = build_explanation([face_check(q=0.27)])
    assert "traces of AI generation (p=0.90)" in line.text
    assert "input quality is low (q=0.27)" in line.text and "weak evidence" in line.text
    assert line.cites == ["FACE.IMG.GENERATED"]


def test_good_quality_detector_sentence_is_not_hedged():
    (line,) = build_explanation([face_check(q=0.80)])
    assert line.text.startswith("The face image shows traces of AI generation (p=0.90).")
    assert "quality is low" not in line.text   # (a confident good-quality hit also carries the rule-R8 review note)
