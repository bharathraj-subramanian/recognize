"""Pack the project's CODE (no data, no venv, no media) into dist/colab_bundle.zip so it can be sent to a Colab runtime.
Run: python scripts/make_colab_bundle.py   -> prints the zip size and sha256 (checked again on Colab after transfer).
Only source, tests and small model-parameter JSONs are included; nothing under data/ ever leaves the machine this way."""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIRS = ["idv", "eval", "colab", "tests", "scripts"]
INCLUDE_FILES = ["app.py", "requirements.txt", "requirements-colab.txt", "README.md", "PROGRESS.md"]
INCLUDE_SUFFIXES = {".py", ".json", ".txt", ".md", ".toml"}
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", "data", ".venv", "dist", "reports"}
MAX_FILE_BYTES = 2 * 1024 * 1024   # a model-parameter JSON over 2 MB would mean something unexpected got in


def files() -> list[Path]:
    out = [ROOT / f for f in INCLUDE_FILES if (ROOT / f).exists()]
    for d in INCLUDE_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            rel = p.relative_to(ROOT)
            if p.is_file() and p.suffix in INCLUDE_SUFFIXES and not (set(rel.parts) & EXCLUDE_PARTS):
                if p.stat().st_size > MAX_FILE_BYTES:
                    raise SystemExit(f"refusing to bundle unexpectedly large file: {rel}")
                out.append(p)
    return out


def main() -> Path:
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    zpath = dist / "colab_bundle.zip"
    fs = files()
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in fs:
            z.write(p, p.relative_to(ROOT).as_posix())
    digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
    print(f"{zpath} | {len(fs)} files | {zpath.stat().st_size / 1024:.0f} KB | sha256 {digest}")
    return zpath


if __name__ == "__main__":
    main()
