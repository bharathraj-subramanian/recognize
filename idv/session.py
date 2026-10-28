"""Challenge sessions: server-issued nonce (6 digits + head direction) bound by
HMAC and a 30 s expiry (PDF 6.5 Phase 2)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from dataclasses import dataclass

EXPIRY_S = 30
DIRECTIONS = ("left", "right", "up", "down")
_KEY = os.environ.get("IDV_SECRET", "dev-only-secret-change-me").encode()

_ONES = {"zero": 0, "oh": 0, "o": 0, "one": 1, "two": 2, "to": 2, "too": 2, "three": 3,
         "four": 4, "for": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "ate": 8,
         "nine": 9}


@dataclass(frozen=True)
class Challenge:
    session_id: str
    digits: str
    head_direction: str  # one of DIRECTIONS, the person's own left / right
    issued_at: float
    token: str


def _sign(payload: dict) -> str:
    body = base64.urlsafe_b64encode(json.dumps(payload, sort_keys=True).encode()).decode()
    mac = hmac.new(_KEY, body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{mac}"


def issue_challenge(now: float | None = None) -> Challenge:
    now = time.time() if now is None else now
    digits = "".join(str(secrets.randbelow(10)) for _ in range(6))
    direction = secrets.choice(DIRECTIONS)
    sid = secrets.token_hex(8)
    payload = {"sid": sid, "digits": digits, "dir": direction, "iat": now}
    return Challenge(sid, digits, direction, now, _sign(payload))


def verify_token(token: str, now: float | None = None, max_age: float = EXPIRY_S):
    """Return the payload dict if the token is authentic and fresh, else None."""
    now = time.time() if now is None else now
    try:
        body, mac = token.rsplit(".", 1)
        good = hmac.new(_KEY, body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(mac, good):
            return None
        payload = json.loads(base64.urlsafe_b64decode(body.encode()))
    except Exception:
        return None
    if now - payload["iat"] > max_age or now < payload["iat"] - 1:
        return None
    return payload


def normalize_spoken_digits(text: str) -> str:
    """'four eight one 9 oh two' -> '481902'. Digits (any script, e.g. Devanagari) and English number words only."""
    out = []
    for tok in re.findall(r"[a-z]+|\d", text.lower()):
        if tok.isdigit():
            out.append(str(int(tok)))   # '४' (Devanagari four) -> '4'
        elif tok in _ONES:
            out.append(str(_ONES[tok]))
    return "".join(out)
