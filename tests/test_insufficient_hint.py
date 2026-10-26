"""An abstaining case tells the user what evidence to add."""
from idv.explain import insufficient_hint
from idv.schema import Check


def meta(source):
    return Check(check_id="META.EXIF.COHERENCE", modality="metadata", kind="consistency", llr_contribution=0.0,
                 quality=1.0, detail={"source": source})


def test_document_only_asks_for_a_selfie():
    hint = insufficient_hint([meta("document")])
    assert "a selfie" in hint and "ID card photo" not in hint and "none that is usable" in hint


def test_selfie_only_asks_for_the_id_card():
    face = Check(check_id="FACE.IMG.GENERATED", modality="face", kind="artifact", p_synthetic=0.3, quality=0.9,
                 llr_contribution=-0.85)
    hint = insufficient_hint([face, meta("selfie")])
    assert "ID card photo" in hint and "a selfie" not in hint and "has face" in hint


def test_low_quality_selfie_asks_for_a_new_one():
    face = Check(check_id="FACE.IMG.GENERATED", modality="face", kind="artifact", p_synthetic=0.37, quality=0.37,
                 llr_contribution=-0.5)
    hint = insufficient_hint([face, meta("selfie"), meta("document")])
    assert "a new selfie" in hint and "quality 0.37" in hint
