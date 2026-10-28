"""Reviewer accounts for the dashboard: salted PBKDF2-SHA256 hashes in a local JSON file (never in git).
Add one with:  python -m scripts.add_reviewer <name>"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path

REVIEWERS_PATH = Path(os.environ.get("IDV_REVIEWERS", Path(__file__).resolve().parent.parent / "data" / "reviewers.json"))
ITERATIONS = 600_000   # OWASP 2023 guidance for PBKDF2-SHA256


def hash_password(password: str, salt: bytes | None = None, iterations: int = ITERATIONS) -> str:
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt, digest = stored.split("$")
    except ValueError:
        return False
    if algo != "pbkdf2_sha256":
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(iters))
    return hmac.compare_digest(dk.hex(), digest)


def load_reviewers(path: Path = REVIEWERS_PATH) -> dict[str, str]:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


def add_reviewer(name: str, password: str, path: Path = REVIEWERS_PATH) -> None:
    if not name.strip() or len(password) < 8:
        raise ValueError("A reviewer needs a name and a password of at least 8 characters.")
    users = load_reviewers(path)
    users[name.strip()] = hash_password(password)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(users, indent=1), encoding="utf-8")


def check_login(name: str, password: str, path: Path = REVIEWERS_PATH) -> bool:
    stored = load_reviewers(path).get(name.strip())
    # an unknown name still pays for one hash, so response time does not reveal which names exist
    return verify_password(password, stored or hash_password("x", b"0" * 16)) and stored is not None
