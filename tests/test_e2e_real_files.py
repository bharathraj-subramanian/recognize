"""End-to-end: one case through EVERY feature with real files and real models (no precomputed scores).

A selfie shown upside down and a document portrait turned sideways (rotation handling), a head-turn video (frames + audio),
a spoken challenge, an ICAO specimen MRZ, metadata, the quality-weighted fuser, explanations, the database and the duplicate
search. Skipped where models or sample data are missing."""
import shutil
from pathlib import Path

import pytest
from PIL import Image

from idv import models, store
from idv.pipeline import run_case

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "eval_samples"
FACE = next(iter(sorted((SAMPLES / "faces_gan" / "real").glob("*.jpg"))), None)
DIGITS_WAV = SAMPLES / "digits" / "sapi_481902.wav"
VIDEO = SAMPLES / "digits" / "test_video.mp4"
TD3 = ["P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
       "L898902C36UTO7408122F1204159ZE184226B<<<<<10"]   # ICAO 9303 specimen passport


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    if FACE is None or not DIGITS_WAV.exists() or not VIDEO.exists() or models.face_stack() is None:
        pytest.skip("sample data or face models not available")
    d = tmp_path_factory.mktemp("e2e")
    Image.open(FACE).convert("RGB").rotate(180).save(d / "selfie_upside_down.jpg")   # rotation handling inside the pipeline
    Image.open(FACE).convert("RGB").rotate(90, expand=True).save(d / "document_sideways.jpg")
    return d


def full_case(parts, con, doc_number, case_id):
    return run_case(claimed={"doc_number": doc_number}, selfie_path=parts / "selfie_upside_down.jpg",
                    doc_image_path=parts / "document_sideways.jpg", video_path=VIDEO, audio_path=DIGITS_WAV,
                    challenge_digits="481902", challenge_direction="left", mrz_lines=TD3, con=con, case_id=case_id)


def test_every_feature_runs_on_real_files_without_a_worker_error(parts):
    con = store.connect(":memory:")
    case = full_case(parts, con, "L898902C3", "c_E2E00001")
    assert case.worker_errors == {}                                    # no worker crashed or was silently dropped
    ids = {c.check_id for c in case.checks}
    assert {"FACE.IMG.GENERATED", "XMODAL.FACE_MATCH", "DOC.MRZ.INTEGRITY", "XMODAL.CHALLENGE.DIGITS",
            "XMODAL.CHALLENGE.HEAD", "XMODAL.DUPLICATE"} <= ids, ids
    passed = {c.check_id: c.passed for c in case.checks}
    assert passed["XMODAL.FACE_MATCH"] is True                         # upside-down selfie == sideways document portrait
    assert passed["DOC.MRZ.INTEGRITY"] is True
    assert passed["XMODAL.CHALLENGE.DIGITS"] is True                   # Whisper heard 481902
    assert len(case.modalities_used) >= 2
    assert case.explanation and all(line.cites for line in case.explanation)   # every sentence cites a check ID


def test_same_face_under_a_second_identity_fires_the_duplicate_rule(parts):
    con = store.connect(":memory:")
    full_case(parts, con, "L898902C3", "c_E2E00002")
    second = full_case(parts, con, "X0000001", "c_E2E00003")           # same face, different claimed identity
    assert "R5" in second.rules_fired
    assert second.risk is None or second.risk >= 50
