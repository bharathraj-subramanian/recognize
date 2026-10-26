"""One command for the whole project: python -m scripts.pipeline <step> [<step> ...]

Steps (run in the order given; the first failure stops the run and the exit code is non-zero):
  check    compile every module, then run the full test suite
  smoke    load the dashboard headless and seed the six demo scenarios into a throwaway database (your data/idv.db is not touched)
  demo     seed the six demo scenarios into the real database (data/idv.db)
  app      start the dashboard on localhost only (http://localhost:8501)
  bundle   pack the code for Colab (dist/colab_bundle.zip) and print its checksum
  all      check + smoke
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
DASHBOARD_SMOKE = (
    "from streamlit.testing.v1 import AppTest;"
    "at = AppTest.from_file('app.py', default_timeout=120).run();"
    "assert not at.exception and not at.error, (at.exception, at.error);"
    "print('dashboard loads: no exceptions, no errors')"
)


def run(*cmd: str, env: dict | None = None) -> int:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})}).returncode


def check() -> int:
    return run(PY, "-m", "compileall", "-q", "idv", "eval", "colab", "scripts", "tests", "app.py") or \
        run(PY, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider")


def smoke() -> int:
    with tempfile.TemporaryDirectory() as td:   # a throwaway database: the seed would otherwise add cases to data/idv.db
        return run(PY, "-c", DASHBOARD_SMOKE) or run(PY, "-m", "eval.seed_demo", env={"IDV_DB": str(Path(td) / "smoke.db")})


STEPS = {
    "check": check,
    "smoke": smoke,
    "demo": lambda: run(PY, "-m", "eval.seed_demo"),
    "app": lambda: run(PY, "-m", "streamlit", "run", "app.py", "--server.address", "localhost"),   # never exposed beyond this machine
    "bundle": lambda: run(PY, "scripts/make_colab_bundle.py"),
    "all": lambda: check() or smoke(),
}


def main(argv: list[str]) -> int:
    if not argv or any(a not in STEPS for a in argv):
        print(__doc__)
        return 2 if argv else 0
    for step in argv:
        print(f"\n=== {step} ===", flush=True)
        rc = STEPS[step]()
        if rc:
            print(f"\nFAILED at step '{step}' (exit code {rc})")
            return rc
    print("\nOK: " + " + ".join(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
