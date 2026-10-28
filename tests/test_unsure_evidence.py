"""Evidence the system could not read must never count as fraud: unsure checks get passed=None and fire no hard rule.
Also: the same person under a differently written identity is not a duplicate, and the face match is weighted by the
quality of the face it compared even when the generated-face check could not run."""
import numpy as np

from idv import store
from idv.pipeline import run_case
from idv.rules import evaluate_rules
from idv.workers import face, idcard, voice
from idv.workers.consistency import check_digits, check_head_turn
from idv.workers.document import analyze_document

TD3 = ["P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
       "L898902C36UTO7408122F1204159ZE184226B<<<<<10"]
TAMPERED = [TD3[0], TD3[1][:13] + "8" + TD3[1][14:]]


def _rules(checks):
    return evaluate_rules(checks)[0]


def test_mrz_that_ocr_could_not_shape_is_not_a_forgery():
    checks, _ = analyze_document([TD3[1]], ocr_conf=0.9)          # OCR found one of the two lines
    assert checks[0].passed is None and checks[0].llr_contribution == 0.0
    assert _rules(checks) == []


def test_mrz_check_digit_failure_counts_only_when_ocr_is_sure():
    assert analyze_document(TAMPERED, ocr_conf=0.3)[0][0].passed is None     # unsure read: could be a misread digit
    assert _rules(analyze_document(TAMPERED, ocr_conf=0.3)[0]) == []
    assert analyze_document(TAMPERED, ocr_conf=0.9)[0][0].passed is False    # sure read: still a forgery (R1)
    assert "R1" in _rules(analyze_document(TAMPERED)[0])                     # typed MRZ (confidence 1.0) unchanged


def test_spoken_digits_unsure_only_when_nothing_heard_or_low_confidence():
    assert check_digits("481902", "", 0.0).passed is None                    # silence / ASR heard nothing
    assert check_digits("481902", "one two three four five six", 0.3).passed is None
    assert check_digits("481902", "one two three four five six", 0.9).passed is False   # clearly heard wrong answer: replay
    assert check_digits("481902", "hello my name is anna", 0.9).passed is False          # clear speech, no digits: replay
    assert check_digits("481902", "four eight one nine oh two", 0.3).passed is True
    assert _rules([check_digits("481902", "", 0.0)]) == []


def test_head_turn_with_too_few_face_frames_is_unsure():
    c = check_head_turn("left", face.head_move([0.0, 0.1]))
    assert c.passed is None and c.llr_contribution == 0.0 and _rules([c]) == []
    assert check_head_turn("left", "none").passed is False                   # face seen, no move: still a failure


def test_identity_is_normalised_and_a_number_added_later_is_the_same_person():
    con = store.connect(":memory:")
    v = np.ones(4)
    store.add_embedding(con, "c_A", "face_arcface", store.identity_key({"name": "Anna Eriksson"}), v)
    same = store.identity_key({"name": "  anna   ERIKSSON ", "doc_number": "L898902C3"})
    assert store.find_duplicates(con, "face_arcface", v, same, 0.4) == []
    other = store.identity_key({"name": "Fay Gil", "doc_number": "F9"})
    assert [h[0] for h in store.find_duplicates(con, "face_arcface", v, other, 0.4)] == ["c_A"]


def test_one_face_under_two_document_numbers_is_still_a_duplicate():
    con = store.connect(":memory:")
    v = np.ones(4)
    store.add_embedding(con, "c_A", "face_arcface", store.identity_key({"name": "Anna", "doc_number": "L1"}), v)
    assert len(store.find_duplicates(con, "face_arcface", v, store.identity_key({"name": "Anna", "doc_number": "L2"}), 0.4)) == 1
    assert store.identity_key({}) == "" and store.identity_key({"name": "  "}) == ""


def test_rows_stored_before_identity_key_still_compare():
    assert store.same_identity("Anna Eriksson", store.identity_key({"name": "anna eriksson"}))
    assert store.same_identity("L898902C3", store.identity_key({"doc_number": "l898902c3", "name": "Anna"}))


def _no_other_workers(monkeypatch, emb):
    monkeypatch.setattr(face, "embed", lambda *a: emb)
    monkeypatch.setattr(face, "embed_with_quality", lambda p: (emb, 1.0))
    monkeypatch.setattr(face, "embed_kind", lambda: "face_arcface")
    monkeypatch.setattr(idcard, "analyze_card", lambda *a, **k: [])
    monkeypatch.setattr("idv.pipeline.analyze_metadata", lambda p: [])
    monkeypatch.setattr(voice, "load_audio", lambda p: None)


def test_face_match_uses_the_selfie_face_quality_without_the_generated_face_check(monkeypatch):
    emb = np.ones(8) / np.sqrt(8)
    _no_other_workers(monkeypatch, emb)
    monkeypatch.setattr(face, "analyze_face_image", lambda p: ([], emb, 0.3))   # no FACE.IMG.GENERATED (probe/CLIP missing)
    case = run_case(selfie_path="selfie.jpg", doc_image_path="doc.jpg")
    assert case.check("XMODAL.FACE_MATCH").quality == 0.3                      # was 1.0: full trust in a poor selfie


def test_face_match_from_video_uses_the_best_frame_quality(monkeypatch):
    emb = np.ones(8) / np.sqrt(8)
    _no_other_workers(monkeypatch, emb)
    monkeypatch.setattr(face, "analyze_face_video", lambda p, mirrored=False: ([], 1, face.FaceObs(None, (0, 0, 1, 1), None, 1.0, 1, (1, 1)), 0.2))
    case = run_case(video_path="clip.mp4", doc_image_path="doc.jpg")
    assert case.check("XMODAL.FACE_MATCH").quality == 0.2


# ---- second audit, 2026-10-27
def test_mismatch_on_a_poor_face_is_unsure_and_fires_no_rule():
    from idv.workers.consistency import check_face_match
    a, b = np.r_[1.0, 0.0], np.r_[0.1, 1.0]                                  # cosine ~0.10: below the 0.25 threshold
    poor = check_face_match(a, b, quality=0.3)
    assert poor.passed is None and poor.llr_contribution == 0.0 and _rules([poor]) == []
    assert check_face_match(a, b, quality=0.9).passed is False               # a good selfie that does not match still fails


def test_a_poor_id_portrait_makes_only_a_near_miss_unsure():
    from idv.workers.consistency import check_face_match
    near = np.r_[1.0, 0.0], np.r_[0.21, (1 - 0.21 ** 2) ** 0.5]               # cosine 0.21: one person's selfie vs a small card photo
    far = np.r_[1.0, 0.0], np.r_[0.05, (1 - 0.05 ** 2) ** 0.5]                 # cosine 0.05: a different person
    assert check_face_match(*near, quality=0.9, portrait_quality=0.26).passed is None
    assert _rules([check_face_match(*near, quality=0.9, portrait_quality=0.26)]) == []
    assert check_face_match(*far, quality=0.9, portrait_quality=0.26).passed is False   # a clear mismatch still fires R4
    assert check_face_match(*near, quality=0.9, portrait_quality=0.9).passed is False   # a clear portrait: a near miss fails


def test_a_correct_answer_with_extra_words_or_another_script_passes():
    assert check_digits("481902", "I am going to read four eight one nine oh two", 0.9).passed is True
    assert check_digits("481902", "४८१९०२", 0.9).passed is True   # Devanagari digits
    assert check_digits("481902", "one two three four five six", 0.9).passed is False


def test_mrz_read_from_a_photo_goes_to_review_but_a_typed_one_rejects():
    c = analyze_document(TAMPERED, ocr_conf=0.95, from_ocr=True)[0]
    assert c[0].passed is False and "type the MRZ" in c[0].observed
    assert "R9" in _rules(c) and "R1" not in _rules(c)                         # review (40): may be one misread character
    assert analyze_document(TAMPERED, ocr_conf=0.3, from_ocr=True)[0][0].passed is None   # unsure read: no rule
    assert "R1" in _rules(analyze_document(TAMPERED)[0])


def test_mrz_checks_store_no_personal_fields():
    checks, _ = analyze_document(TD3)
    assert all("fields" not in c.detail for c in checks)
    assert "L898902C3" not in "".join(c.model_dump_json() for c in checks)   # no document number in what is saved


def test_identity_ignores_spaces_dashes_dots_and_word_order():
    key = store.identity_key
    assert store.same_identity(key({"doc_number": "1234 5678 9012"}), key({"doc_number": "123456789012"}))
    assert store.same_identity(key({"doc_number": "MH-12-2011-0012345"}), key({"doc_number": "MH1220110012345"}))
    assert store.same_identity(key({"name": "S. Bharathraj"}), key({"name": "Bharathraj S"}))
    assert not store.same_identity(key({"doc_number": "L1"}), key({"doc_number": "L2"}))
    assert store.same_identity(key({"doc_number": "L1"}), key({"name": "Anna"}))   # nothing comparable: not a second identity


def test_rows_stored_before_identity_key_match_either_field():
    new = store.identity_key({"name": "Anna Eriksson", "doc_number": "L898902C3"})
    assert store.same_identity("Anna Eriksson", new) and store.same_identity("L898902C3", new)
    assert store.same_identity("L898902C3", store.identity_key({"name": "Anna Eriksson"}))   # number vs name: incomparable
    assert not store.same_identity("Fay Gil", new) and not store.same_identity("F9", new)


def test_audio_without_speech_stores_no_voice(monkeypatch):
    con = store.connect(":memory:")
    monkeypatch.setattr(voice, "load_audio", lambda p: np.zeros(voice.SR * 5, np.float32))
    monkeypatch.setattr(voice, "analyze_voice", lambda p, x=None: [])        # under 2 s of speech: no voice check
    monkeypatch.setattr(voice, "speech_segments", lambda x: [])
    monkeypatch.setattr(voice, "speaker_embedding", lambda p, x=None: np.ones(4))
    run_case(audio_path="silent.wav", claimed={"name": "Anna"}, con=con)
    assert con.execute("SELECT COUNT(*) FROM embeddings WHERE kind='voice'").fetchone()[0] == 0
