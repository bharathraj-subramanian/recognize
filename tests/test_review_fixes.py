"""Fixes from the external review: no tamper slot in the score, inconclusive AI-image scores, labelled field evaluation,
reviewer login, data deletion, and the case views (consistency graph, timeline, evidence report, identity network)."""
import json
from pathlib import Path

import numpy as np

from idv import auth, report, store
from idv.explain import build_explanation
from idv.fusion import UNSURE_P, detector_evidence, load_fuser
from idv.schema import Case, Check

ROOT = Path(__file__).resolve().parent.parent


def chk(cid, passed=None, llr=0.0, kind="consistency", **kw):
    return Check(check_id=cid, modality=kw.pop("modality", "document"), kind=kind, passed=passed, llr_contribution=llr, **kw)


def test_the_score_has_no_slot_for_the_rejected_tamper_detector():
    from eval.make_synthetic_cases import SLOTS
    assert "DOC.TAMPER.MAP" not in SLOTS
    assert "DOC.TAMPER.MAP" not in json.loads((ROOT / "eval" / "fuser.json").read_text())["slots"]
    assert (ROOT / "eval" / "reports" / "tamper_metrics.txt").read_text().startswith("STATUS: NOT USED")


def test_a_mid_range_or_poor_input_ai_score_is_inconclusive():
    assert detector_evidence(0.43, 0.9) == (0.0, True)               # a re-saved ChatGPT image scored 0.37 to 0.47
    assert detector_evidence(0.95, 0.9)[0] > 0 and not detector_evidence(0.95, 0.9)[1]
    assert detector_evidence(0.05, 0.9)[0] < 0                        # a confident 'real' still reassures
    assert detector_evidence(0.95, 0.2) == (0.0, True)                # degraded input: no verdict
    c = Check(check_id="FACE.IMG.GENERATED", modality="face", kind="artifact", p_synthetic=0.43, quality=0.9,
              llr_contribution=0.0, detail={"inconclusive": True})
    text = " ".join(l.text for l in build_explanation([c]))
    assert "inconclusive" in text and f"{UNSURE_P[0]:.1f} to {UNSURE_P[1]:.1f}" in text


def test_field_evaluation_counts_false_accepts_and_rejects_apart_from_referrals():
    from eval.field_eval import summarize
    res = [{"label": "fraud", "scenario": "impostor", "band": "approve", "checks": {"XMODAL.FACE_MATCH": True}},
           {"label": "fraud", "scenario": "impostor", "band": "reject_recommended", "checks": {"XMODAL.FACE_MATCH": False}},
           {"label": "fraud", "scenario": "replay", "band": "review", "checks": {"XMODAL.CHALLENGE.DIGITS": None}},
           {"label": "genuine", "scenario": "genuine", "band": "approve", "checks": {"XMODAL.FACE_MATCH": True}},
           {"label": "genuine", "scenario": "genuine", "band": "insufficient_evidence", "checks": {}}]
    s = summarize(res)
    assert s["false_accept_rate"] == 1 / 3 and s["fraud_referred_rate"] == 1 / 3 and s["false_reject_rate"] == 0
    assert s["genuine_referred_rate"] == 0.5
    assert s["checks"]["XMODAL.FACE_MATCH"] == {"fraud_failed": 1, "fraud_seen": 2, "genuine_failed": 0, "genuine_seen": 1, "inconclusive": 0}
    assert s["checks"]["XMODAL.CHALLENGE.DIGITS"]["inconclusive"] == 1


def test_field_evaluation_judges_detectors_by_their_evidence_and_ranks_them():
    from eval.field_eval import detector_auc, verdict
    det = lambda p, llr, unsure=False: Check(check_id="FACE.IMG.GENERATED", modality="face", kind="artifact", p_synthetic=p,
                                             llr_contribution=llr, detail={"inconclusive": unsure})
    assert verdict(det(0.95, 2.9)) is False and verdict(det(0.05, -2.9)) is True and verdict(det(0.45, 0.0, True)) is None
    assert verdict(chk("XMODAL.FACE_MATCH", passed=False)) is False
    rows = [{"scenario": s, "detectors": {"FACE.IMG.GENERATED": {"p": p}}}
            for s, p in (("ai_label_stripped", 0.48), ("ai_generated_labelled", 0.40), ("genuine", 0.36), ("impostor", 0.42))]
    a = detector_auc(rows)["FACE.IMG.GENERATED"]
    assert a["auc"] == 0.75 and a["fakes"] == 2 and a["others"] == 2   # 3 of 4 fake-vs-other pairs ranked the right way


def test_challenges_ask_for_any_of_four_directions():
    from idv import session
    seen = {session.issue_challenge().head_direction for _ in range(200)}
    assert seen == {"left", "right", "up", "down"}


def test_a_live_recording_must_answer_a_fresh_challenge():
    import time

    from idv import session
    from idv.uploads import LIVE_WINDOW_S, Upload, UploadError, run_uploaded_case
    old = session.issue_challenge(now=time.time() - LIVE_WINDOW_S - 5)
    for kw in (dict(challenge=old, video=Upload("live.webm", b"x")),                # too late after the challenge
               dict(challenge=None, video=Upload("live.webm", b"x")),               # live without a challenge
               dict(challenge=session.issue_challenge(), video=None, mrz_text="x")):  # live without a clip
        try:
            run_uploaded_case(live_received_at=time.time(), **kw)
            raise AssertionError(f"accepted {kw}")
        except UploadError as e:
            assert "live recording" in str(e)


def test_a_browser_recording_without_a_duration_is_repacked_with_one(tmp_path):
    import shutil
    import subprocess

    import pytest

    from idv.uploads import remux_recording
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    # WebM in live mode, as a browser's MediaRecorder writes it: no duration and no index
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10",
                          "-f", "lavfi", "-i", "sine", "-t", "2", "-c:v", "libvpx", "-c:a", "libopus", "-f", "webm", "-live", "1",
                          "pipe:1"],
                         capture_output=True, check=True).stdout
    probe = lambda p: subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
                                      "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.split()
    (tmp_path / "raw.webm").write_bytes(raw)
    (tmp_path / "fixed.webm").write_bytes(remux_recording(raw))
    assert "N/A" in probe(tmp_path / "raw.webm")
    fixed = probe(tmp_path / "fixed.webm")
    assert {"video", "audio"} <= set(fixed) and 1.5 < float(fixed[-1]) < 2.5   # both tracks kept, duration written


def test_reviewer_passwords_are_salted_hashes_and_checked(tmp_path):
    f = tmp_path / "reviewers.json"
    auth.add_reviewer("asha", "correct horse", f)
    stored = json.loads(f.read_text())["asha"]
    assert "correct horse" not in stored and stored.startswith("pbkdf2_sha256$")
    assert auth.check_login("asha", "correct horse", f) and not auth.check_login("asha", "wrong", f)
    assert not auth.check_login("nobody", "correct horse", f)
    try:
        auth.add_reviewer("bo", "short", f)
        raise AssertionError("a short password was accepted")
    except ValueError:
        pass


def test_deleting_a_case_removes_its_vectors_and_keeps_the_audit_trail():
    con = store.connect(":memory:")
    store.save_case(con, Case(case_id="c_A"))
    store.add_embedding(con, "c_A", "face_arcface", "|ASHA", np.ones(4))
    store.add_decision(con, "c_A", "approve", "confirmed_genuine", "", "asha")
    assert store.delete_cases(con, ["c_A", "c_missing"], actor="retention") == 1
    assert store.get_case(con, "c_A") is None
    assert con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1
    assert con.execute("SELECT action FROM audit ORDER BY id DESC").fetchone()[0] == "data_deleted"


def test_document_assurance_keeps_signature_consistency_and_failure_apart():
    sig_ok = Case(case_id="a", checks=[chk("DOC.QR.SIGNATURE", True, -3.0)])
    consistent = Case(case_id="b", checks=[chk("DOC.ID.NUMBER", True, -0.5)])
    failed = Case(case_id="c", checks=[chk("DOC.QR.SIGNATURE", True, -3.0), chk("DOC.VALIDITY", False, 2.0)])
    assert report.document_assurance(sig_ok)[0] == "verified"
    assert report.document_assurance(consistent)[0] == "consistent"
    assert report.document_assurance(Case(case_id="d"))[0] == "none"
    assert report.document_assurance(Case(case_id="e", checks=[chk("DOC.QR.SIGNATURE", False, 5.0)]))[0] == "failed"
    assert report.document_assurance(failed)[0] == "verified"   # a valid signature is the stronger statement; validity shows separately


def test_consistency_graph_and_report_show_conflicts_and_gaps():
    case = Case(case_id="c_X", risk=99, band="reject_recommended", rules_fired=["R4"], checks=[
        chk("XMODAL.FACE_MATCH", False, 3.0, modality="face+document", observed="0.04"),
        chk("FACE.IMG.GENERATED", None, 0.0, kind="artifact", modality="face", p_synthetic=0.45, detail={"inconclusive": True}),
        chk("XMODAL.CHALLENGE.DIGITS", True, -0.9, modality="voice+session", expected="481902", observed="481902")])
    rows = {r["link"]: r["result"] for r in report.consistency_rows(case)}
    assert rows["Selfie and ID photo"] == report.CONFLICT and rows["Face authenticity"] == report.INCONCLUSIVE
    assert rows["Live challenge"] == report.CONSISTENT and rows["Voice authenticity"] == report.NOT_CHECKED
    dot = report.graph_dot(case)
    assert dot.startswith("graph G {") and report.COLOR[report.CONFLICT] in dot and "voice [" not in dot   # unchecked: not drawn
    assert report.liveness_timeline(case) == [{"requested": "Read six digits aloud: 481902", "observed": "481902", "result": "consistent"}]
    md = report.evidence_report(case, [("reject", "face_mismatch", "", "asha", 0.0)])
    for part in ("# Evidence report: case c_X", "Recommended next action", "| Selfie and ID photo | conflict |",
                 "Visual tampering of the document is not assessed", "## Missing or inconclusive", "**reject** (face_mismatch) by asha"):
        assert part in md


def test_identity_network_links_cases_that_share_a_face_and_flags_different_identities():
    con = store.connect(":memory:")
    v = np.ones(8) / np.sqrt(8)
    store.add_embedding(con, "c_1", "face_arcface", "|ASHA", v)
    store.add_embedding(con, "c_2", "face_arcface", "|BO", v)            # same face, another name
    store.add_embedding(con, "c_3", "face_arcface", "|ASHA", v)          # same face, same person again
    store.add_embedding(con, "c_4", "face_arcface", "|CY", -v)           # a different face
    links = report.case_links(con, {"face_arcface": 0.40})
    pairs = {(l["a"], l["b"]): l["conflict"] for l in links}
    assert pairs == {("c_1", "c_2"): True, ("c_1", "c_3"): False, ("c_2", "c_3"): True}
