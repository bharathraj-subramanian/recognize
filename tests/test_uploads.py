import io
import tempfile
from pathlib import Path

import pytest
from PIL import Image

from idv import session, store
from idv.uploads import MB, LIMITS, Upload, UploadError, run_uploaded_case, save_upload

TD3 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\nL898902C36UTO7408122F1204159ZE184226B<<<<<10"


def png_bytes(size=(32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 90, 60)).save(buf, "PNG")
    return buf.getvalue()


def test_rejects_wrong_extension_empty_and_oversize(tmp_path):
    with pytest.raises(UploadError, match="unsupported file type"):
        save_upload(tmp_path, "selfie", Upload("x.exe", b"abc"))
    with pytest.raises(UploadError, match="empty"):
        save_upload(tmp_path, "selfie", Upload("x.png", b""))
    big = b"0" * (LIMITS["selfie"][1] + 1)
    with pytest.raises(UploadError, match="limit"):
        save_upload(tmp_path, "selfie", Upload("x.png", big))


def test_rejects_non_image_bytes_with_image_extension(tmp_path):
    with pytest.raises(UploadError, match="not a valid image"):
        save_upload(tmp_path, "document", Upload("x.png", b"this is not an image"))


def test_client_filename_is_never_used_on_disk(tmp_path):
    p = save_upload(tmp_path, "selfie", Upload("../../evil name.PNG", png_bytes()))
    assert p.parent == tmp_path and p.name == "selfie.png"


def test_rejects_garbage_media(tmp_path):
    with pytest.raises(UploadError, match="audio/video"):
        save_upload(tmp_path, "audio", Upload("x.wav", b"RIFFnotreallyawav" * 10))


def test_nothing_uploaded_and_expired_challenge():
    with pytest.raises(UploadError, match="at least one"):
        run_uploaded_case()
    ch = session.issue_challenge(now=1000.0)  # issued long ago => outside the window
    with pytest.raises(UploadError, match="expired"):
        run_uploaded_case(mrz_text=TD3, challenge=ch)


def test_mrz_only_case_scores_and_saves_without_models():
    con = store.connect(":memory:")
    ch = session.issue_challenge()
    case = run_uploaded_case(mrz_text=TD3, name="Anna", doc_number="L898902C3", challenge=ch, con=con)
    assert case.claimed == {"name": "Anna", "doc_number": "L898902C3"}
    assert case.check("DOC.MRZ.INTEGRITY").passed is True
    assert store.get_case(con, case.case_id) is not None
    assert case.check("XMODAL.CHALLENGE.DIGITS") is None   # no audio/video/transcript => digits are not checked


def test_typed_transcript_triggers_the_digit_check():
    ch = session.issue_challenge()
    spoken = " ".join(ch.digits)
    case = run_uploaded_case(mrz_text=TD3, challenge=ch, transcript=spoken)
    assert case.check("XMODAL.CHALLENGE.DIGITS").passed is True
    wrong = run_uploaded_case(mrz_text=TD3, challenge=session.issue_challenge(), transcript="1 2 3")
    assert "R3" in wrong.rules_fired


def test_a_challenge_scores_one_case_only():
    ch = session.issue_challenge()
    first = run_uploaded_case(mrz_text=TD3, challenge=ch, transcript=" ".join(ch.digits))
    with pytest.raises(UploadError, match=f"already used for case {first.case_id}"):
        run_uploaded_case(mrz_text=TD3, challenge=ch, transcript=" ".join(ch.digits))   # same answer replayed for a new case


def test_temp_files_are_deleted_even_on_failure():
    before = set(Path(tempfile.gettempdir()).glob("idv_upload_*"))
    with pytest.raises(UploadError):
        run_uploaded_case(selfie=Upload("a.png", png_bytes()), audio=Upload("b.wav", b"junk"))
    assert set(Path(tempfile.gettempdir()).glob("idv_upload_*")) == before


def test_phone_aac_recording_is_accepted_and_decoded(tmp_path):
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    src = tmp_path / "rec.aac"   # what phone voice recorders save (ADTS AAC)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=3", "-c:a", "aac", str(src)], check=True)
    path = save_upload(tmp_path, "audio", Upload("hvoice.aac", src.read_bytes()))
    from idv.workers.voice import load_audio
    x = load_audio(path)
    assert x is not None and 2.5 < len(x) / 16000 < 3.5


def test_too_little_speech_is_reported_not_silently_dropped(tmp_path):
    import numpy as np
    import soundfile as sf
    from idv.pipeline import run_case
    p = tmp_path / "quiet.wav"
    sf.write(p, np.zeros(16000 * 5, dtype=np.float32), 16000)   # 5 s of silence
    case = run_case(audio_path=str(p))
    assert "s of speech found" in case.worker_errors.get("voice", "")
