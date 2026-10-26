"""Prepare a fresh Colab GPU runtime for this project. Run from the unpacked bundle root (/content/recognize):
    python colab/bootstrap.py
1. installs only what Colab lacks (never torch: Colab's CUDA build must stay), 2. checks the GPU and the hardware layer,
3. runs the fast test suites, so a broken setup fails before any GPU time is spent."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sh(*cmd: str) -> int:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def main() -> int:
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    if sh(*pip, "-r", "requirements-colab.txt") or sh(*pip, "--no-deps", "facenet-pytorch"):
        print("BOOTSTRAP FAILED: pip install", flush=True)
        return 1
    sys.path.insert(0, str(ROOT))
    import torch

    from idv import models
    hw = models.hardware()
    print("hardware:", hw, "| torch", torch.__version__, flush=True)
    print("batch sizes:", {t: models.batch_size(t) for t in ("clip", "voice_windows", "speaker")}, flush=True)
    if hw["device"] != "cuda":
        print("WARNING: no GPU. Runtime -> Change runtime type -> T4 GPU, then rerun.", flush=True)
    rc = sh(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "tests/test_core.py", "tests/test_r8.py", "tests/test_models_hw.py", "tests/test_colab_voice_ft.py")
    print("BOOTSTRAP OK" if rc == 0 else "BOOTSTRAP FAILED: tests", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
