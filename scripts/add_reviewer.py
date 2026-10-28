"""Add or reset a dashboard reviewer account. Once any account exists, the dashboard asks for a login.
    python -m scripts.add_reviewer <name>        (the password is asked for and never echoed)"""
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from idv.auth import REVIEWERS_PATH, add_reviewer  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m scripts.add_reviewer <name>")
    pw = getpass.getpass("Password (8+ characters): ")
    if pw != getpass.getpass("Again: "):
        sys.exit("The passwords differ.")
    add_reviewer(sys.argv[1], pw)
    print(f"Saved reviewer '{sys.argv[1]}' in {REVIEWERS_PATH}")
