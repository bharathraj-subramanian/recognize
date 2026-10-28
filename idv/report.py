"""Views of a scored case for the reviewer, built only from its check records: the consistency graph (which pieces of
evidence agree and which conflict), the challenge timeline, a downloadable evidence report, and links between cases
that share a face or voice. Nothing here scores anything."""
from __future__ import annotations

import datetime
from typing import Optional

import numpy as np

from .schema import Case, Check

CONSISTENT, CONFLICT, INCONCLUSIVE, NOT_CHECKED = "consistent", "conflict", "inconclusive", "not checked"
COLOR = {CONSISTENT: "#2d6a3a", CONFLICT: "#a3261d", INCONCLUSIVE: "#8a5800", NOT_CHECKED: "#9aa1a9"}


def _status(c: Optional[Check]) -> str:
    if c is None:
        return NOT_CHECKED
    if c.detail.get("inconclusive") or c.passed is None and c.kind != "artifact":
        return INCONCLUSIVE
    if c.kind == "artifact":   # detectors: positive LLR is evidence of a fake
        return CONFLICT if c.llr_contribution > 0 else CONSISTENT if c.llr_contribution < 0 else INCONCLUSIVE
    return CONSISTENT if c.passed else CONFLICT


def _first(case: Case, *ids: str) -> Optional[Check]:
    """The most telling of several checks for one link: a conflict first, then a verdict, then an inconclusive one."""
    found = [c for c in (case.check(i) for i in ids) if c is not None]
    order = {CONFLICT: 0, CONSISTENT: 1, INCONCLUSIVE: 2}
    return min(found, key=lambda c: order.get(_status(c), 3), default=None)


def document_assurance(case: Case) -> tuple[str, str]:
    """Three different kinds of assurance that must never be read as one another."""
    sig = case.check("DOC.QR.SIGNATURE")
    if sig is not None and sig.passed is True:
        return "verified", "Cryptographically verified: the Aadhaar QR carries a valid UIDAI signature."
    if sig is not None and sig.passed is False:
        return "failed", "Signature invalid: the Aadhaar QR data was altered or forged."
    doc = [c for c in case.checks if c.check_id in ("DOC.MRZ.INTEGRITY", "DOC.MRZ.EXPIRY", "DOC.ID.NUMBER", "DOC.VALIDITY")]
    if any(c.passed is False for c in doc):
        return "failed", "Consistency checks failed: " + ", ".join(c.check_id for c in doc if c.passed is False) + "."
    if any(c.passed for c in doc):
        return "consistent", "Consistency checks passed (number format, check digits, validity). This is not proof the card is genuine."
    return "none", "No document check could be made."


def consistency_rows(case: Case) -> list[dict]:
    links = [
        ("Selfie and ID photo", _first(case, "XMODAL.FACE_MATCH")),
        ("Selfie and photo signed in the Aadhaar QR", _first(case, "DOC.QR.PHOTO_MATCH")),
        ("Claimed name and document", _first(case, "DOC.QR.FIELDS", "DOC.FIELD.NAME_VS_CLAIM")),
        ("Document integrity", _first(case, "DOC.QR.SIGNATURE", "DOC.MRZ.INTEGRITY", "DOC.ID.NUMBER")),
        ("Document validity", _first(case, "DOC.VALIDITY", "DOC.MRZ.EXPIRY")),
        ("Face authenticity", _first(case, "META.PROVENANCE.AI", "FACE.IMG.GENERATED", "FACE.VIDEO.TEMPORAL")),
        ("Voice authenticity", _first(case, "VOICE.SPOOF.CLS")),
        ("Live challenge", _first(case, "XMODAL.CHALLENGE.DIGITS", "XMODAL.CHALLENGE.HEAD")),
        ("Earlier applications", _first(case, "XMODAL.DUPLICATE")),
    ]
    return [{"link": name, "result": _status(c), "check": c.check_id if c else "", "observed": (c.observed or "") if c else ""}
            for name, c in links]


def graph_dot(case: Case) -> str:
    """Graphviz DOT: the claimed person in the middle, each piece of evidence around it, edges coloured by agreement."""
    rows = {r["link"]: r for r in consistency_rows(case)}
    worst = lambda *ls: min((rows[l]["result"] for l in ls), key=[CONFLICT, INCONCLUSIVE, CONSISTENT, NOT_CHECKED].index)
    # a piece's own result (is the face real, is the card intact) colours its box; links between pieces are the edges
    own = {"selfie": ("Selfie / video", worst("Face authenticity")), "id": ("ID document", worst("Document integrity", "Document validity")),
           "voice": ("Voice", worst("Voice authenticity")), "person": ("Claimed identity", NOT_CHECKED),
           "qr": ("Aadhaar QR photo", NOT_CHECKED), "live": ("Live challenge", NOT_CHECKED), "records": ("Earlier cases", NOT_CHECKED)}
    edges = [("selfie", "id", "Selfie and ID photo"), ("selfie", "qr", "Selfie and photo signed in the Aadhaar QR"),
             ("person", "id", "Claimed name and document"), ("live", "person", "Live challenge"),
             ("records", "person", "Earlier applications")]
    used = {n for a, b, l in edges if rows[l]["result"] != NOT_CHECKED for n in (a, b)}
    used |= {"person"} | {n for n in ("selfie", "id", "voice") if own[n][1] != NOT_CHECKED}
    out = ['graph G {', 'graph [bgcolor="transparent", pad=0.2, nodesep=0.5]',
           'node [shape=box, style="rounded", fontname="Helvetica", fontsize=11, penwidth=2]',
           'edge [fontname="Helvetica", fontsize=9, penwidth=2]']
    for n, (label, r) in own.items():
        if n in used:
            tail = f"\\n{r}" if r != NOT_CHECKED else ""
            out.append(f'{n} [label="{label}{tail}", color="{COLOR[r] if tail else "#5a626c"}"]')
    for a, b, label in edges:
        r = rows[label]["result"]
        if r == NOT_CHECKED:
            continue
        style = "dashed" if r == INCONCLUSIVE else "solid"
        out.append(f'{a} -- {b} [label="{label}\\n{r}", color="{COLOR[r]}", fontcolor="{COLOR[r]}", style={style}]')
    return "\n".join(out + ["}"])


def liveness_timeline(case: Case) -> list[dict]:
    rows = []
    for cid, what in (("XMODAL.CHALLENGE.DIGITS", "Read six digits aloud"), ("XMODAL.CHALLENGE.HEAD", "Look")):
        c = case.check(cid)
        if c is not None:
            rows.append({"requested": f"{what}: {c.expected}", "observed": c.observed or "", "result": _status(c)})
    return rows


def next_action(case: Case) -> str:
    if case.band == "insufficient_evidence":
        return "Collect more evidence (see the missing items) before deciding."
    if case.band == "reject_recommended":
        return "Check the conflicting evidence below; reject if it is confirmed, with a reason code."
    if case.band == "review":
        return "Look at each conflict or inconclusive result; ask for a live capture if the evidence was uploaded."
    return "Approve unless something below contradicts it; a person still makes the decision."


def evidence_report(case: Case, decisions: list[tuple] = ()) -> str:
    """Markdown report of one case: score, results, quality, reasons, missing or inconclusive evidence, next step, decisions."""
    from .explain import insufficient_hint
    when = datetime.datetime.fromtimestamp(case.created_at or 0).isoformat(timespec="seconds")
    _, assurance = document_assurance(case)
    md = [f"# Evidence report: case {case.case_id}", "",
          f"Scored {when}. Risk **{'n/a' if case.risk is None else case.risk}**, band **{case.band.replace('_', ' ')}**, "
          f"rules fired: {', '.join(case.rules_fired) or 'none'}. Evidence used: {', '.join(case.modalities_used) or 'none'}.", "",
          "Recommended next action: " + next_action(case), "", "## Why", ""]
    md += [f"- {l.text} (`{', '.join(l.cites)}`)" for l in case.explanation] or ["- No check produced enough evidence to explain."]
    md += ["", "## Consistency between the pieces of evidence", "", "| Link | Result | Observed |", "|---|---|---|"]
    md += [f"| {r['link']} | {r['result']} | {r['observed'].replace('|', '/')} |" for r in consistency_rows(case)]
    md += ["", f"Document assurance: {assurance} Visual tampering of the document is not assessed.", "",
           "## Every check", "", "| Check | Result | Quality | LLR | Observed |", "|---|---|---|---|---|"]
    for c in sorted(case.checks, key=lambda c: -abs(c.llr_contribution)):
        res = _status(c) if c.kind == "artifact" else {True: "passed", False: "failed", None: "could not tell"}[c.passed]
        p = f" (p {c.p_synthetic:.2f})" if c.p_synthetic is not None else ""
        md.append(f"| {c.check_id} | {res}{p} | {c.quality:.2f} | {c.llr_contribution:+.2f} | {(c.observed or '').replace('|', '/')} |")
    missing = [r["link"] for r in consistency_rows(case) if r["result"] in (NOT_CHECKED, INCONCLUSIVE)]
    md += ["", "## Missing or inconclusive", "", ("- " + "\n- ".join(missing)) if missing else "- Nothing."]
    if case.band == "insufficient_evidence":
        md += ["", insufficient_hint(case.checks)]
    if case.worker_errors:
        md += ["", "Steps that failed: " + "; ".join(f"{k} ({v})" for k, v in case.worker_errors.items())]
    md += ["", "## Reviewer decisions", ""]
    md += [f"- {datetime.datetime.fromtimestamp(at).isoformat(timespec='seconds')}: **{v}** ({r}) by {w}" + (f": {n}" if n else "")
           for v, r, n, w, at in decisions] or ["- None yet."]
    md += ["", "Detector scores are evidence, not proof. Uploaded files were deleted after scoring."]
    return "\n".join(md) + "\n"


def case_links(con, thresholds: dict[str, float]) -> list[dict]:
    """Pairs of stored cases whose face or voice vectors are at least as similar as the duplicate threshold of that kind.
    A link is a lead for a reviewer, not proof that two applications are the same person."""
    from .store import same_identity
    rows = con.execute("SELECT case_id, kind, identity, vec FROM embeddings").fetchall()
    links = []
    for i, (ca, ka, ia, va) in enumerate(rows):
        for cb, kb, ib, vb in rows[i + 1:]:
            if ka != kb or ca == cb or ka not in thresholds:
                continue
            sim = float(np.frombuffer(va, np.float32) @ np.frombuffer(vb, np.float32))
            if sim >= thresholds[ka]:
                links.append({"a": ca, "b": cb, "kind": ka, "sim": sim, "conflict": not same_identity(ia, ib)})
    return links
