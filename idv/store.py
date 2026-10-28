"""SQLite store: cases, reviewer decisions, audit log, and embeddings for duplicate search
(numpy cosine; replaces Postgres/pgvector in the 48-hour cut)."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from pathlib import Path

import numpy as np

from .schema import Case

DB_PATH = Path(os.environ.get("IDV_DB", Path(__file__).resolve().parent.parent / "data" / "idv.db"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases(case_id TEXT PRIMARY KEY, risk INTEGER, band TEXT, created_at REAL, body TEXT);
CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT, verdict TEXT,
  reason_code TEXT, note TEXT, reviewer TEXT, at REAL);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL, actor TEXT, action TEXT,
  case_id TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS embeddings(id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT, kind TEXT,
  identity TEXT, vec BLOB);
"""


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    p = Path(path or DB_PATH)
    if str(p) != ":memory:":
        p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p))
    con.executescript(_SCHEMA)
    return con


def audit(con, actor: str, action: str, case_id: str = "", detail: str = "") -> None:
    con.execute("INSERT INTO audit(at,actor,action,case_id,detail) VALUES(?,?,?,?,?)",
                (time.time(), actor, action, case_id, detail))
    con.commit()


def save_case(con, case: Case) -> None:
    case.created_at = case.created_at or time.time()
    con.execute("INSERT OR REPLACE INTO cases VALUES(?,?,?,?,?)",
                (case.case_id, case.risk, case.band, case.created_at, case.model_dump_json()))
    con.commit()
    models = sorted({c.model_version for c in case.checks})
    audit(con, "system", "case_scored", case.case_id, json.dumps({"models": models}))


def get_case(con, case_id: str) -> Case | None:
    row = con.execute("SELECT body FROM cases WHERE case_id=?", (case_id,)).fetchone()
    return Case.model_validate_json(row[0]) if row else None


def list_cases(con, band: str | None = None) -> list[Case]:
    if band:
        rows = con.execute("SELECT body FROM cases WHERE band=?", (band,)).fetchall()
    else:
        rows = con.execute("SELECT body FROM cases").fetchall()
    cases = [Case.model_validate_json(r[0]) for r in rows]
    return sorted(cases, key=lambda c: (c.risk is None, -(c.risk or 0)))


def add_decision(con, case_id: str, verdict: str, reason_code: str, note: str, reviewer: str) -> None:
    if not reason_code:
        raise ValueError("reason_code is mandatory")
    con.execute("INSERT INTO decisions(case_id,verdict,reason_code,note,reviewer,at) VALUES(?,?,?,?,?,?)",
                (case_id, verdict, reason_code, note, reviewer, time.time()))
    con.commit()
    audit(con, reviewer, f"decision:{verdict}", case_id, reason_code)


def delete_cases(con, case_ids: list[str], actor: str) -> int:
    """Delete case records and their embeddings; decisions and the audit log stay (no biometrics in them). Returns the count."""
    ids = sorted(set(case_ids))
    for cid in ids:
        con.execute("DELETE FROM embeddings WHERE case_id=?", (cid,))
    n = sum(con.execute("DELETE FROM cases WHERE case_id=?", (cid,)).rowcount for cid in ids)
    con.commit()
    if n:
        audit(con, actor, "data_deleted", "", json.dumps({"cases": ids}))
    return n


def add_embedding(con, case_id: str, kind: str, identity: str, vec) -> None:
    v = np.asarray(vec, dtype=np.float32)
    v = v / (np.linalg.norm(v) or 1.0)
    con.execute("INSERT INTO embeddings(case_id,kind,identity,vec) VALUES(?,?,?,?)",
                (case_id, kind, identity, v.tobytes()))
    con.commit()


def _num(s) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())   # '1234 5678 9012' == '123456789012', 'MH-12-...' == 'MH12...'


def _name(s) -> str:
    return " ".join(sorted(re.sub(r"[^A-Z]", " ", str(s or "").upper()).split()))   # 'S. Bharathraj' == 'Bharathraj S'


def identity_key(claimed: dict) -> str:
    """'NUMBER|NAME' normalised, or '' when neither is claimed (then nothing is compared or stored)."""
    num, name = _num(claimed.get("doc_number")), _name(claimed.get("name"))
    return f"{num}|{name}" if num or name else ""


def same_identity(a: str, b: str) -> bool:
    """Different identity only when a field claimed on both sides differs: the number when both cases have one, otherwise
    the name. So the same person adding their number later is the same identity, one face under two document numbers is
    not, and nothing comparable (only a number on one side, only a name on the other) is no evidence of a second identity."""
    if "|" not in b:
        a, b = b, a
    if "|" not in b:                     # both stored before identity_key
        return _num(a) == _num(b)
    n, m = b.split("|", 1)
    nb, mb = _num(n), _name(m)
    if "|" not in a:                     # stored before identity_key: a bare number (it has digits) or a bare name
        return (not nb or _num(a) == nb) if any(ch.isdigit() for ch in a) else (not mb or _name(a) == mb)
    n, m = a.split("|", 1)
    na, ma = _num(n), _name(m)
    if na and nb:
        return na == nb
    return not (ma and mb) or ma == mb


def find_duplicates(con, kind: str, vec, identity: str, threshold: float, exclude_case: str = ""):
    """Return [(case_id, similarity, other_identity)] above threshold linked to a *different* identity."""
    v = np.asarray(vec, dtype=np.float32)
    v = v / (np.linalg.norm(v) or 1.0)
    hits = []
    for case_id, ident, blob in con.execute(
            "SELECT case_id, identity, vec FROM embeddings WHERE kind=?", (kind,)):
        if case_id == exclude_case or same_identity(ident, identity):
            continue
        sim = float(v @ np.frombuffer(blob, dtype=np.float32))
        if sim >= threshold:
            hits.append((case_id, sim, ident))
    return sorted(hits, key=lambda h: -h[1])
