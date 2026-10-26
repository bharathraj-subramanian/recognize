"""Re-submitting the same person without a claimed identity must not fire the synthetic-identity rule (R5)."""
from idv import store
from idv.pipeline import run_case


def test_same_face_twice_without_a_claimed_identity_is_not_a_duplicate(tmp_path):
    con = store.connect(tmp_path / "t.db")
    emb = [1.0, 0.0, 0.0]
    run_case(selfie_embedding=emb, doc_embedding=emb, con=con)
    second = run_case(selfie_embedding=emb, doc_embedding=emb, con=con)
    assert "R5" not in second.rules_fired
    assert not any(c.check_id == "XMODAL.DUPLICATE" for c in second.checks)
    assert con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 0


def test_same_face_under_two_claimed_identities_still_fires(tmp_path):
    con = store.connect(tmp_path / "t.db")
    emb = [1.0, 0.0, 0.0]
    run_case(claimed={"doc_number": "A1"}, selfie_embedding=emb, doc_embedding=emb, con=con)
    second = run_case(claimed={"doc_number": "B2"}, selfie_embedding=emb, doc_embedding=emb, con=con)
    assert "R5" in second.rules_fired
