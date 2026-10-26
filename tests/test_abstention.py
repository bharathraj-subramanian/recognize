"""A modality that reports nothing (e.g. a photo with no metadata) must not count toward the 'two usable modalities' rule."""
from idv.fusion import fuse
from idv.schema import Check


def chk(cid, modality, llr, q=1.0):
    return Check(check_id=cid, modality=modality, kind="artifact", p_synthetic=0.5, quality=q, llr_contribution=llr,
                 model_version="test")


def test_empty_metadata_does_not_rescue_a_lone_weak_face_score():
    # real case: a webcam photo with no EXIF/provenance: face p=0.62 (llr +0.49, q=0.63) + two metadata checks with llr 0
    checks = [chk("FACE.IMG.GENERATED", "face", 0.49, q=0.63), chk("META.PROVENANCE.AI", "metadata", 0.0),
              chk("META.EXIF.COHERENCE", "metadata", 0.0)]
    risk, band, _, mods = fuse(checks)
    assert band == "insufficient_evidence" and risk is None and mods == ["face"]


def test_metadata_with_real_evidence_still_counts():
    checks = [chk("FACE.IMG.GENERATED", "face", 0.49, q=0.63), chk("META.EXIF.COHERENCE", "metadata", -0.6)]
    risk, band, _, mods = fuse(checks)
    assert mods == ["face", "metadata"] and risk is not None and band != "insufficient_evidence"
