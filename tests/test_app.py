"""Page-level tests with Streamlit's AppTest (headless, no browser). File-upload widgets are not driven here; the upload
logic is covered by tests/test_uploads.py with plain pytest."""
import pytest
from streamlit.testing.v1 import AppTest

from idv import store

TD3 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\nL898902C36UTO7408122F1204159ZE184226B<<<<<10"


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "t.db")
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception
    return at


def go(at, page):
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception
    return at


def test_all_pages_render_on_an_empty_db(app):
    for page in ("New case", "Audit log", "Queue"):
        go(app, page)
    assert app.info  # "No cases yet" hint on the queue


def test_score_button_is_disabled_until_there_is_evidence(app):
    go(app, "New case")
    assert app.button(key="score").disabled
    assert any("Add evidence" in w.value for w in app.warning)
    app.text_area(key="in_mrz").set_value(TD3).run()
    assert not app.button(key="score").disabled


def test_mrz_case_is_scored_saved_and_shown(app):
    go(app, "New case")
    app.button(key="issue").click().run()
    assert app.session_state["challenge"] is not None
    app.text_area(key="in_mrz").set_value(TD3).run()      # no form: each edit reruns, which enables the button
    app.text_input(key="in_name").set_value("Anna").run()
    app.text_input(key="in_docno").set_value("L898902C3").run()
    spoken = " ".join(app.session_state["challenge"].digits)
    app.text_input(key="in_transcript").set_value(spoken).run()
    app.button(key="score").click().run()
    assert not app.exception and not app.error
    case_id = app.session_state["last_case"]
    case = store.get_case(store.connect(), case_id)
    assert case.check("DOC.MRZ.INTEGRITY").passed is True
    assert case.check("XMODAL.CHALLENGE.DIGITS").passed is True
    assert app.metric  # the case detail rendered


def test_decision_requires_verdict_and_reason(app):
    go(app, "New case")
    app.text_area(key="in_mrz").set_value(TD3).run()
    app.button(key="score").click().run()
    cid = app.session_state["last_case"]
    submit = f"FormSubmitter:decision_{cid}-Submit decision"
    app.button(key=submit).click().run()
    assert any("Choose a verdict" in e.value for e in app.error)
    app.get_by_key(f"verdict_{cid}").set_value("reject")
    app.button(key=submit).click().run()
    assert any("reason_code is mandatory" in e.value for e in app.error)
    app.get_by_key(f"verdict_{cid}").set_value("reject")
    app.get_by_key(f"reason_{cid}").select("document_forged")
    app.button(key=submit).click().run()
    assert app.success
    rows = store.connect().execute("SELECT verdict, reason_code FROM decisions WHERE case_id=?", (cid,)).fetchall()
    assert rows == [("reject", "document_forged")]
