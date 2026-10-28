"""run_case: collect checks from workers, apply rules + fusion, build explanation, persist.

Model-backed workers (face/voice) are optional: pass their Check objects in `extra_checks`
(or let `workers.face`/`workers.voice` produce them once implemented). A missing model
simply means that modality is absent, which fusion handles."""
from __future__ import annotations

import time
import uuid

from . import models, store
from .explain import build_explanation
from .fusion import fuse
from .schema import Case, Check
from .workers.consistency import FACE_THRESHOLDS, VOICE_DUPLICATE_THRESHOLD as VOICE_DUP_THRESHOLD
from .workers.consistency import check_digits, check_duplicate, check_face_match, check_head_turn
from .workers.document import analyze_document
from .workers import face, idcard, voice
from .workers.metadata import analyze_metadata


def run_case(*, claimed: dict | None = None, mrz_lines: list[str] | None = None,
             challenge_digits: str | None = None, transcript: str | None = None,
             doc_embedding=None, selfie_embedding=None, voice_embedding=None,
             selfie_path=None, doc_image_path=None, video_path=None, audio_path=None,
             challenge_direction: str | None = None, mirrored_video: bool = False,
             extra_checks: list[Check] | None = None, con=None, case_id: str | None = None,
             capture: str = "upload") -> Case:
    """Raw-file arguments (selfie_path, doc_image_path, video_path, audio_path) run the real face/voice
    workers. Precomputed arguments (transcript, *_embedding, extra_checks) still work and take precedence."""
    t0 = time.perf_counter()
    claimed = claimed or {}
    case_id = case_id or "c_" + uuid.uuid4().hex[:8].upper()
    checks: list[Check] = list(extra_checks or [])
    timings: dict[str, int] = {}

    def timed(name, fn):
        s = time.perf_counter()
        out = fn()
        timings[name] = int((time.perf_counter() - s) * 1000)
        return out

    errors: dict[str, str] = {}

    def guarded(name, fn):
        """Run a worker; a failure makes that modality absent (recorded on the case) instead of crashing."""
        try:
            return timed(name, fn)
        except Exception as e:
            # A memory spike: free the GPU cache and retry; if the GPU fails again, move this process to the CPU and retry.
            # A RAM shortage gets the one retry only: the CPU path loads full-size weights and would need more RAM.
            for recover, applies in ((models.free_gpu_cache, models.is_memory_error), (models.use_cpu, models.is_gpu_error)):
                if not applies(e):
                    break
                recover()
                try:
                    return timed(name, fn)
                except Exception as e2:
                    e = e2
            errors[name] = f"{type(e).__name__}: {e}"[:300]
            return None

    audio_src = audio_path or video_path
    selfie_q = None   # quality of the face the selfie embedding was taken from
    if selfie_path:
        r = guarded("face_image", lambda: face.analyze_face_image(selfie_path))
        if r:
            checks += r[0]
            if selfie_embedding is None:
                selfie_embedding, selfie_q = r[1], r[2]
    if video_path:
        r = guarded("face_video", lambda: face.analyze_face_video(video_path, mirrored=mirrored_video))
        if r:
            vchecks, turn, best, best_q = r
            checks += vchecks
            if challenge_direction:
                checks.append(check_head_turn(challenge_direction, turn))
            if selfie_embedding is None and best is not None:
                selfie_embedding = guarded("face_embed", lambda: face.embed(best.image, best))
                selfie_q = best_q
    doc_q = 1.0   # quality of the ID portrait; 1.0 for an embedding passed in by the caller
    if doc_image_path and doc_embedding is None:
        doc_embedding, doc_q = guarded("doc_portrait", lambda: face.embed_with_quality(doc_image_path)) or (None, 0.0)
    if audio_src:
        x = guarded("audio_load", lambda: voice.load_audio(audio_src))
        if x is not None:
            vchk = guarded("voice", lambda: voice.analyze_voice(audio_src, x=x)) or []
            if not vchk and "voice" not in errors:   # skipped on purpose: say why instead of silently dropping it
                speech = sum(e - s for s, e in voice.speech_segments(x))
                errors["voice"] = (f"only {speech:.1f} s of speech found in {len(x) / voice.SR:.0f} s of audio (at least "
                                   f"{voice.MIN_SPEECH_S:.0f} s needed); record closer to the microphone, louder or longer")
            checks += vchk
            if challenge_digits is not None and transcript is None:
                asr = guarded("asr", lambda: voice.transcribe(audio_src, x=x))
                if asr:
                    heard, asr_conf = asr
                    checks.append(check_digits(challenge_digits, heard, asr_conf))
                    transcript = heard
                    challenge_digits = None  # already checked
            if voice_embedding is None and vchk:   # only real speech: x-vectors of two silent clips match (cosine 0.99)
                voice_embedding = guarded("speaker", lambda: voice.speaker_embedding(audio_src, x=x))

    # Metadata for every supplied image (a generated document photo matters as much as the selfie). Per check ID keep the
    # most suspicious result and record which image it came from.
    sources = [(role, p) for role, p in (("selfie", selfie_path), ("document", doc_image_path)) if p]
    if sources:
        merged: dict[str, Check] = {}
        for role, path in sources:
            for c in guarded(f"metadata_{role}", lambda path=path: analyze_metadata(path)) or []:
                c.detail["source"] = role
                if c.check_id not in merged or c.llr_contribution > merged[c.check_id].llr_contribution:
                    merged[c.check_id] = c
        checks += list(merged.values())

    if mrz_lines:
        doc_checks, _ = timed("document", lambda: analyze_document(mrz_lines))
        checks += doc_checks

    if challenge_digits is not None and transcript is not None:
        checks.append(check_digits(challenge_digits, transcript))

    if doc_embedding is not None and selfie_embedding is not None:
        # A match is only as trustworthy as the selfie: a small or blurry face (e.g. a downloaded or generated picture) must
        # not count as strong evidence just because it resembles the ID photo. The quality comes from the face itself, not
        # from the generated-face check, which is missing when CLIP or the probe could not run.
        if selfie_q is None:   # embedding passed in by the caller: use its own detector check, if it sent one
            selfie_q = next((c.quality for c in checks if c.check_id == "FACE.IMG.GENERATED"), 1.0)
        checks.append(check_face_match(doc_embedding, selfie_embedding, quality=selfie_q, kind=face.embed_kind(),
                                       portrait_quality=doc_q))

    if doc_image_path:   # Aadhaar Secure QR signature, ID-number rules, printed name, validity, passport MRZ read from the image
        card = guarded("document_card", lambda: idcard.analyze_card(doc_image_path, selfie_embedding, claimed)) or []
        checks += [c for c in card if not (mrz_lines and c.check_id.startswith("DOC.MRZ"))]   # typed MRZ takes precedence

    # Without a claimed name or document number there is no identity to compare: a repeat upload of the same person would
    # look like "same face, different identity" (R5). So no duplicate check and nothing remembered for such a case.
    identity = store.identity_key(claimed)
    if con is not None and identity and (selfie_embedding is not None or voice_embedding is not None):
        hits = []
        if selfie_embedding is not None:
            kind = face.embed_kind()
            hits += store.find_duplicates(con, kind, selfie_embedding, identity, FACE_THRESHOLDS[kind][1], exclude_case=case_id)
        if voice_embedding is not None:
            hits += store.find_duplicates(con, "voice", voice_embedding, identity, VOICE_DUP_THRESHOLD, exclude_case=case_id)
        checks.append(check_duplicate(sorted(hits, key=lambda h: -h[1])))

    risk, band, fired, mods = fuse(checks)
    case = Case(case_id=case_id, risk=risk, band=band, modalities_used=mods, checks=checks, capture=capture,
                rules_fired=fired, explanation=build_explanation(checks), claimed=claimed, worker_errors=errors,
                timings_ms={**timings, "total": int((time.perf_counter() - t0) * 1000)})
    if con is not None:
        store.save_case(con, case)
        if identity and selfie_embedding is not None:
            store.add_embedding(con, case_id, face.embed_kind(), identity, selfie_embedding)
        if identity and voice_embedding is not None:
            store.add_embedding(con, case_id, "voice", identity, voice_embedding)
    return case
