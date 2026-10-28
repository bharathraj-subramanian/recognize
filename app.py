"""Reviewer dashboard (Streamlit, the PDF 6.8 fallback). Run: streamlit run app.py"""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

import streamlit as st

from idv import auth, models, report, session, store
from idv.explain import insufficient_hint
from idv.uploads import (CHALLENGE_WINDOW_S, LIMITS, LIVE_WINDOW_S, MB, Upload, UploadError, remux_recording,
                         run_uploaded_case)
from idv.validation import MediaReport, summarize, validate_media
from live_recorder import live_recorder

st.set_page_config(page_title="Identity Verification Review", layout="wide")
con = store.connect()

# Reviewer login: required as soon as one account exists (python -m scripts.add_reviewer <name>).
REVIEWERS = auth.load_reviewers()
if REVIEWERS and not st.session_state.get("reviewer"):
    st.title("Sign in")
    with st.form("login"):
        user = st.text_input("Reviewer")
        pw = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", icon=":material/login:"):
            fails, last = st.session_state.get("login_fails", 0), st.session_state.get("login_last", 0.0)
            if fails >= 5 and time.time() - last < 60:   # slow down guessing
                st.error("Too many failed attempts. Wait a minute and try again.")
            elif auth.check_login(user, pw):
                st.session_state.update(reviewer=user.strip(), login_fails=0)
                store.audit(con, user.strip(), "login")
                st.rerun()
            else:
                st.session_state.update(login_fails=fails + 1, login_last=time.time())
                store.audit(con, user.strip() or "?", "login_failed")
                st.error("Wrong name or password.")
    st.stop()

BAND_COLOR = {"approve": "green", "review": "orange", "reject_recommended": "red", "insufficient_evidence": "gray"}
REASONS = ["confirmed_synthetic", "confirmed_genuine", "document_forged", "face_mismatch", "replay_attack",
           "duplicate_identity", "poor_capture_quality", "policy_decision", "other"]

STATUS_ICON = {"ok": ":green[:material/check_circle:]", "warn": ":orange[:material/warning:]", "fail": ":red[:material/error:]"}
STATUS_WORD = {"ok": "ready", "warn": "usable, with warnings", "fail": "rejected"}


@st.cache_data(show_spinner=False, max_entries=16, ttl=3600)
def cached_report(kind: str, name: str, data: bytes) -> MediaReport:
    """Validation is keyed by the file's content, so reruns triggered by other widgets do not repeat the analysis.
    The report holds findings only, never the media itself."""
    return validate_media(kind, Upload(name, data))


LIVE = {"selfie": ("Camera", st.camera_input), "audio": ("Record", st.audio_input)}   # Streamlit's own capture widgets


def media_panel(kind: str, label: str, key: str, help_text: str):
    """File uploader (or live camera / microphone) + preview + validation findings. Returns (file or None, report or None).
    A captured file is a .jpg or .wav, which the upload path validates like any other file."""
    types = [e.lstrip(".") for e in LIMITS[kind][0]]
    live = LIVE.get(kind)
    if live and st.segmented_control(label, ["Upload", live[0]], default="Upload", key=f"{key}_src") == live[0]:
        f = live[1](label, key=f"{key}_live", help=help_text, label_visibility="collapsed")
    else:
        f = st.file_uploader(label, type=types, key=key, help=help_text, label_visibility="collapsed" if live else "visible")
    if f is None:
        return None, None
    data = f.getvalue()
    with st.spinner(f"Checking {label.lower()}..."):
        rep = cached_report(kind, f.name, data)
    with st.container(border=True):
        st.markdown(f"{STATUS_ICON[rep.status]} **{label}: {STATUS_WORD[rep.status]}**")
        if not rep.blocked:
            if kind in ("selfie", "document"):
                st.image(data, width=220, alt=f"Preview of the uploaded {label.lower()}")
            elif kind == "video":
                st.video(data, alt="Preview of the uploaded selfie video")
            else:
                st.audio(data, alt="Preview of the uploaded voice recording")
        for fd in rep.findings:
            line = f"{STATUS_ICON[fd.status]} **{fd.label}:** {fd.value}"
            if fd.advice:
                line += f"  \n&nbsp;&nbsp;&nbsp;&nbsp;{fd.advice}"
            st.markdown(line)
    return f, rep


page = st.sidebar.radio("View", ["Queue", "New case", "Attack lab", "Identity network", "Audit log"])
if st.session_state.get("reviewer"):
    st.sidebar.caption(f"Signed in as **{st.session_state['reviewer']}**")
    if st.sidebar.button("Sign out", icon=":material/logout:", key="logout"):
        store.audit(con, st.session_state.pop("reviewer"), "logout")
        st.rerun()
else:
    st.sidebar.warning("No reviewer accounts: anyone who can open this page can use it. "
                       "Add one with `python -m scripts.add_reviewer <name>`.", icon=":material/lock_open:")
st.sidebar.caption("Face and voice detectors are real but weak; see PROGRESS.md for measured performance. "
                   "Demo cases from eval.seed_demo use simulated detector outputs.")


def warm_models() -> dict[str, str]:
    """Load every model (each is cached once loaded, in idv.models). Returns {model: 'ok' | problem}. Not st-cached: a click
    must retry what failed, and models.forget_failures() lets a failed download be tried again."""
    from idv.workers import face
    models.forget_failures()
    loaders = {"face detector + embeddings": models.face_stack, "CLIP ViT-L/14 (face probe)": models.clip_vision,
               "face match (ArcFace)": models.arcface, "document OCR": models.ocr,
               "voice spoof classifier": lambda: models.hf_classifier("voice_cls"), "speech recognition": models.whisper,
               "speaker embedding": models.speaker_model}
    status = {}
    for name, fn in loaders.items():
        try:
            status[name] = "ok" if fn() is not None else "unavailable"
        except Exception as e:      # out of memory: reported here, retried on the next click or case
            status[name] = f"not loaded ({type(e).__name__}: {str(e)[:60]})"
    status["face probe head"] = "ok" if face.load_probe() else "missing (train with colab/train_faces.py on Colab)"
    return status


with st.sidebar.expander("Model status"):
    if st.button("Load models now", icon=":material/memory:", key="warm"):
        with st.spinner("Loading models (the first run downloads weights)..."):
            st.session_state["model_status"] = dict(warm_models())
    for name, state in st.session_state.get("model_status", {}).items():
        st.write(f":material/{'check_circle' if state == 'ok' else 'error'}: {name}: {state}")
    if models.errors:
        st.caption("Load errors: " + "; ".join(f"{k}: {v[:80]}" for k, v in models.errors.items()))


def badge(band: str) -> str:
    return f":{BAND_COLOR.get(band, 'gray')}[{band.replace('_', ' ')}]"


def case_detail(case_id: str) -> None:
    case = store.get_case(con, case_id)
    if case is None:
        st.error("Case not found")
        return
    h1, h2, h3 = st.columns([1, 2, 3])
    h1.metric("Risk", "n/a" if case.risk is None else case.risk)
    h2.markdown(f"**Band** {badge(case.band)}  \n**Modalities** {', '.join(case.modalities_used) or 'none'}  \n"
                f"**Rules fired** {', '.join(case.rules_fired) or 'none'}")
    h3.caption(f"Case {case.case_id} · timings {case.timings_ms} ms")
    if case.risk is not None:
        st.progress(min(case.risk, 100) / 100)

    st.subheader("Why")
    if case.band == "insufficient_evidence":
        st.info(insufficient_hint(case.checks), icon=":material/info:")
    for c in case.checks:   # unreadable Aadhaar QR: not evidence either way, but the reviewer should know how to get the proof
        if c.check_id == "DOC.QR.SIGNATURE" and c.passed is None:
            st.info(c.observed, icon=":material/qr_code_2:")
    if not case.explanation:
        st.info("No check produced enough evidence to explain.")
    for line in case.explanation:
        st.markdown(f"- {line.text}  `{', '.join(line.cites)}`")

    st.subheader("Does the evidence agree?")
    g, t = st.columns([3, 2])
    g.graphviz_chart(report.graph_dot(case), width="stretch")
    t.dataframe([{"link": r["link"], "result": r["result"]} for r in report.consistency_rows(case)], hide_index=True,
                width="stretch", alt="Each link between pieces of evidence and whether it agrees")
    level, text = report.document_assurance(case)
    {"verified": st.success, "consistent": st.info, "failed": st.error, "none": st.caption}[level](
        text + " Visual tampering of the document is not assessed: no detector for it was reliable enough.")
    timeline = report.liveness_timeline(case)
    if timeline:
        st.caption(f"Challenge: requested and observed ({'recorded live in the dashboard' if case.capture == 'live' else 'uploaded'})")
        st.dataframe(timeline, hide_index=True, width="stretch", alt="What the live challenge asked for and what was observed")

    st.subheader("Evidence")
    rows = [{"check": c.check_id, "kind": c.kind, "modality": c.modality,
             "p_synthetic": None if c.p_synthetic is None else round(c.p_synthetic, 2),
             "quality": round(c.quality, 2), "LLR": round(c.llr_contribution, 2),
             "passed": c.passed, "expected": c.expected, "observed": c.observed, "model": c.model_version}
            for c in sorted(case.checks, key=lambda c: -abs(c.llr_contribution))]
    st.dataframe(rows, width="stretch", hide_index=True, alt="Evidence checks for this case, ranked by influence")
    if case.worker_errors:
        st.warning("Some analysis steps failed, so those modalities are missing from this score: "
                   + "; ".join(f"{k} ({v})" for k, v in case.worker_errors.items()), icon=":material/warning:")
    for c in case.checks:
        if c.spans:
            st.caption(f"{c.check_id} flagged spans: " + ", ".join(f"{s.start_s:.1f}-{s.end_s:.1f}s ({s.score:.2f})" for s in c.spans))
        dups = c.detail.get("hits")
        if dups:
            st.warning(f"{c.check_id}: linked cases " + ", ".join(f"{d['case_id']} ({d['sim']:.2f}, {d['identity']})" for d in dups))
    with st.expander("Raw JSON"):
        st.code(case.model_dump_json(indent=2), language="json")
    decisions = con.execute("SELECT verdict, reason_code, note, reviewer, at FROM decisions WHERE case_id=? ORDER BY id",
                            (case_id,)).fetchall()
    st.download_button("Download evidence report", report.evidence_report(case, decisions), file_name=f"{case.case_id}_report.md",
                       mime="text/markdown", icon=":material/download:", key=f"report_{case_id}")

    st.subheader("Decision")
    with st.form(f"decision_{case_id}"):
        # No preselected verdict: a default of "approve" would bias a fraud reviewer toward clicking through.
        verdict = st.segmented_control("Verdict", ["approve", "reject", "escalate"], default=None, key=f"verdict_{case_id}")
        reason = st.selectbox("Reason code (required)", [""] + REASONS, key=f"reason_{case_id}")
        note = st.text_area("Note", key=f"note_{case_id}")
        reviewer = st.session_state.get("reviewer") or st.text_input("Reviewer", value="reviewer", key=f"reviewer_{case_id}")
        if st.form_submit_button("Submit decision", icon=":material/gavel:"):
            try:
                if verdict is None:
                    raise ValueError("Choose a verdict.")
                store.add_decision(con, case_id, verdict, reason, note, reviewer)
                st.success("Decision recorded and written to the audit log.", icon=":material/check_circle:")
            except ValueError as e:
                st.error(str(e), icon=":material/error:")
    prior = con.execute("SELECT verdict, reason_code, reviewer, at FROM decisions WHERE case_id=? ORDER BY id DESC",
                        (case_id,)).fetchall()
    if prior:
        st.caption("Previous decisions")
        st.dataframe([{"verdict": v, "reason": r, "reviewer": w} for v, r, w, _ in prior], hide_index=True,
                     alt="Previous reviewer decisions for this case")


if page == "Queue":
    st.title("Case queue")
    f1, f2 = st.columns(2)
    band = f1.selectbox("Band", ["all", "approve", "review", "reject_recommended", "insufficient_evidence"])
    cases = store.list_cases(con, None if band == "all" else band)
    if not cases:
        st.info("No cases yet. Run `python -m eval.seed_demo` or use New case.")
    else:
        st.dataframe([{"case": c.case_id, "risk": c.risk, "band": c.band, "rules": ", ".join(c.rules_fired),
                       "top reason": c.explanation[0].text if c.explanation else ""} for c in cases],
                     width="stretch", hide_index=True, alt="Case queue sorted by risk")
        chosen = st.selectbox("Open case", [c.case_id for c in cases])
        case_detail(chosen)

elif page == "New case":
    st.title("New case")
    st.caption("Upload evidence for one person. Everything is optional, but at least two usable modalities are needed for "
               "a score. Uploaded files are validated, scored and then deleted; only checks and embeddings are kept. "
               "Uploads earn less trust than live capture.")

    st.session_state.setdefault("challenge", None)
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    if c1.button("Issue challenge", icon=":material/casino:", key="issue"):
        st.session_state["challenge"] = session.issue_challenge()
    if st.session_state["challenge"] and c1.button("Close challenge", icon=":material/close:", key="close_challenge"):
        # drop the challenge and any live take for it; the recorder unmounts, so the camera is released
        st.session_state.get("live_clips", {}).pop(st.session_state["challenge"].session_id, None)
        st.session_state["challenge"] = None
    ch = st.session_state["challenge"]
    live = None   # (clip, server time it arrived) from the live recorder, for this challenge
    if ch:
        c2.info(f"Ask the person to read **{ch.digits}** aloud, then look **{ch.head_direction}**. Record it live below "
                f"within {LIVE_WINDOW_S / 60:.0f} minutes (counts as live capture), or upload a selfie video within "
                f"{CHALLENGE_WINDOW_S / 60:.0f} minutes (earns less trust).", icon=":material/record_voice_over:")
        with st.expander("Record the answer live", expanded=True, icon=":material/videocam:"):
            clip = live_recorder(ch.digits, ch.head_direction, key=f"live_{ch.session_id}")
            clips = st.session_state.setdefault("live_clips", {})
            if clip and clips.get(ch.session_id, (None, None, None))[2] != clip:   # a new take: stamp when the server got it
                clips[ch.session_id] = (remux_recording(clip), time.time(), clip)    # (scored clip, received at, raw take)
            live = clips.get(ch.session_id)
            if live:
                st.video(live[0])
                for fd in cached_report("video", "live.webm", live[0]).findings:   # same findings an upload shows
                    st.markdown(f"{STATUS_ICON[fd.status]} **{fd.label}:** {fd.value}" + (f"  \n{fd.advice}" if fd.advice else ""))
    else:
        c2.caption("Optional: issue a challenge to check that audio or video answers a fresh random request (defeats replays).")

    left, right = st.columns(2)
    with left:
        selfie, r_selfie = media_panel("selfie", "Selfie photo", "up_selfie", f"Up to {LIMITS['selfie'][1] // MB} MB")
        document, r_doc = media_panel("document", "ID document photo", "up_doc",
                                      "Used for the portrait match and metadata checks")
        mrz = st.text_area("MRZ lines", height=90, key="in_mrz",
                           help="Paste the 2 (passport) or 3 (ID card) machine-readable lines; check digits are validated")
    with right:
        video, r_video = media_panel("video", "Selfie video", "up_video",
                                     f"Up to {LIMITS['video'][1] // MB} MB and {LIMITS['video'][2]:.0f} s. "
                                     "Scored per frame; its audio is used for the voice checks.")
        audio, r_audio = media_panel("audio", "Voice recording", "up_audio",
                                     f"Up to {LIMITS['audio'][1] // MB} MB and {LIMITS['audio'][2]:.0f} s. "
                                     "Needs at least 2 s of speech.")
        name = st.text_input("Claimed name", key="in_name")
        doc_number = st.text_input("Claimed document number", key="in_docno",
                                   help="Tells a repeat applicant apart from a different person in duplicate search")
    transcript = st.text_input("Spoken digits override (optional)", key="in_transcript",
                               help="Leave empty to transcribe the audio automatically")
    mirrored = st.checkbox("Video is a mirrored selfie preview", key="in_mirror",
                           help="Flips left and right for the head-turn check")

    reports = {k: r for k, r in (("selfie", r_selfie), ("document", r_doc), ("video", r_video), ("audio", r_audio)) if r}
    if live:   # the live clip replaces an uploaded video and is validated the same way
        reports["video"] = cached_report("video", "live.webm", live[0])
    mods, msg, level = summarize(reports, bool(mrz.strip()))
    {"ok": st.success, "warn": st.warning, "fail": st.error}[level](
        msg, title="Evidence check", icon={"ok": ":material/check_circle:", "warn": ":material/warning:", "fail": ":material/error:"}[level])
    nothing = not reports and not mrz.strip()
    submitted = st.button("Score case", type="primary", icon=":material/fact_check:", key="score",
                          disabled=(level == "fail" or nothing),
                          help="Disabled until there is evidence and no file is rejected")

    if submitted:
        def to_upload(f):
            return Upload(f.name, f.getvalue()) if f is not None else None

        try:
            with st.status("Scoring evidence...", expanded=True) as status:
                status.write("Validating uploads, then running checks (the first run loads models and can take a minute)")
                case = run_uploaded_case(selfie=to_upload(selfie), document=to_upload(document),
                                         video=Upload("live.webm", live[0]) if live else to_upload(video),
                                         audio=to_upload(audio), mrz_text=mrz, name=name, doc_number=doc_number,
                                         challenge=ch, transcript=transcript, mirrored_video=mirrored and not live, con=con,
                                         live_received_at=live[1] if live else None)
                status.update(label=f"Scored {case.case_id}", state="complete", expanded=False)
            st.session_state["last_case"] = case.case_id
        except UploadError as e:
            st.error(str(e), icon=":material/error:")
        except Exception as e:  # never show a stack trace to a reviewer
            st.error(f"Scoring failed unexpectedly ({type(e).__name__}). Nothing was saved.", icon=":material/error:")
    if st.session_state.get("last_case"):
        case_detail(st.session_state["last_case"])

elif page == "Attack lab":
    st.title("Attack lab")
    st.caption("Real files from the team, each labelled genuine or fraud, run through the same upload path as New case "
               "(`python -m eval.field_eval <manifest>`). The results are measured, not estimated; the set is small, so read "
               "them as counts. People are anonymised and no file is stored here.")
    path = Path("eval/reports/field_results.json")
    if not path.exists():
        st.info("No results yet. Run `python -m eval.field_eval <manifest.csv>` (see eval/field_cases.example.csv).")
    else:
        res = json.loads(path.read_text(encoding="utf-8"))
        s, cases = res["summary"], res["cases"]
        pct = lambda v: "n/a" if v is None else f"{100 * v:.0f}%"
        m = st.columns(4)
        m[0].metric("Fraud approved (false accept)", pct(s["false_accept_rate"]), help=f"of {s['n']['fraud']} fraud cases")
        m[1].metric("Fraud sent to a person", pct(s["fraud_referred_rate"]))
        m[2].metric("Genuine rejected (false reject)", pct(s["false_reject_rate"]), help=f"of {s['n']['genuine']} genuine cases")
        m[3].metric("Genuine sent to a person", pct(s["genuine_referred_rate"]))
        LIMIT = {"ai_generated_labelled": "Caught by the file's own label; a copy without it falls to the next row.",
                 "ai_label_stripped": "No label left: the pixel detector is the only AI check, and it is weak on degraded copies.",
                 "ai_generated_stripped": "Same as a stripped label: only the pixel detector and the face match remain.",
                 "ai_edited_photo": "An edit of a real photo keeps the real face, so the face match can pass.",
                 "impostor": "Caught by the face match when the selfie is clear; a look-alike may pass.",
                 "synthetic_voice": "Voice detector accuracy drops on recordings unlike its training data.",
                 "replay": "Caught only when speech recognition is confident the digits are wrong.",
                 "genuine": "A poor photo or a misread card sends a genuine person to review, not to rejection."}
        scen = st.selectbox("Scenario", ["all"] + sorted({c["scenario"] for c in cases}))
        rows = []
        for c in cases:
            if scen != "all" and c["scenario"] != scen:
                continue
            det = "; ".join(f"{k.split('.')[-1].lower()} p {v['p']:.2f}{' (inconclusive)' if v['inconclusive'] else ''}"
                            for k, v in c["detectors"].items())
            rows.append({"case": c["id"], "truth": c["label"], "scenario": c["scenario"], "outcome": c["band"].replace("_", " "),
                         "risk": c["risk"], "rules": ", ".join(c["rules"]), "detectors": det, "seconds": round(c["ms"] / 1000, 1),
                         "known limit": LIMIT.get(c["scenario"], "")})
        st.dataframe(rows, hide_index=True, width="stretch", alt="Each labelled attack case and what the system decided")
        st.caption("Each check on its own")
        st.dataframe([{"check": k, "caught on fraud": f"{v['fraud_failed']}/{v['fraud_seen']}",
                       "false alarms on genuine": f"{v['genuine_failed']}/{v['genuine_seen']}", "inconclusive": v["inconclusive"]}
                      for k, v in s["checks"].items()], hide_index=True, width="stretch", alt="Per-check results on the labelled set")
        st.warning("Not covered by this set: face-swapped video, a replayed video, deepfake video, and an edited document image "
                   "(no reliable document-tampering detector exists in this system).", icon=":material/info:")

elif page == "Identity network":
    st.title("Identity network")
    st.caption("Cases whose stored face or voice vectors are as similar as the duplicate threshold. Red links join different "
               "claimed identities. A link is a lead for a reviewer, not proof that two applications are one person. Only "
               "cases with a claimed name or number keep vectors, so only they appear here.")
    from idv.workers.consistency import FACE_THRESHOLDS, VOICE_DUPLICATE_THRESHOLD
    links = report.case_links(con, {k: v[1] for k, v in FACE_THRESHOLDS.items()} | {"voice": VOICE_DUPLICATE_THRESHOLD})
    if not links:
        st.info("No two stored cases share a face or voice above the duplicate threshold.")
    else:
        bands = {c.case_id: c.band for c in store.list_cases(con)}
        dot = ['graph N {', 'graph [bgcolor="transparent"]', 'node [shape=box, style="rounded", fontname="Helvetica", fontsize=10]',
               'edge [fontname="Helvetica", fontsize=9, penwidth=2]']
        for cid in sorted({x for l in links for x in (l["a"], l["b"])}):
            dot.append(f'"{cid}" [label="{cid}\\n{bands.get(cid, "deleted").replace("_", " ")}"]')
        for l in links:
            color = "#a3261d" if l["conflict"] else "#9aa1a9"
            kind = l["kind"].replace("face_arcface", "face")
            dot.append(f'"{l["a"]}" -- "{l["b"]}" [label="{kind} {l["sim"]:.2f}", color="{color}", fontcolor="{color}"]')
        st.graphviz_chart("\n".join(dot + ["}"]), width="stretch")
        st.dataframe([{"case": l["a"], "linked case": l["b"], "by": l["kind"], "similarity": round(l["sim"], 2),
                       "different identity": l["conflict"]} for l in links], hide_index=True, width="stretch",
                     alt="Pairs of cases that share a face or voice")

else:
    st.title("Audit log")
    rows = con.execute("SELECT at, actor, action, case_id, detail FROM audit ORDER BY id DESC LIMIT 500").fetchall()
    st.dataframe([{"at": datetime.datetime.fromtimestamp(a).isoformat(timespec="seconds"),
                   "actor": b, "action": c, "case": d, "detail": e} for a, b, c, d, e in rows],
                 width="stretch", hide_index=True, alt="Audit log of scoring and reviewer actions")
