"""Background GPU jobs on Colab. A long job runs as its own process writing a log, so a notebook-cell or tool timeout can
never kill it; a short status cell polls it. From a notebook cell in the bundle root:
    from colab import jobs
    jobs.start("bench", "python -m eval.benchmark_models")
    jobs.status("bench")          # running? + last lines of the log
Logs live in logs/<name>.log; the pid in logs/<name>.pid."""
from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"

JOBS = {  # named jobs, so a status cell does not need to remember command lines
    "bootstrap": "python colab/bootstrap.py",
    "bench": "python -m eval.benchmark_models",
    "fetch_eval": "python -m eval.fetch_samples",
    "fetch_ood": "python -m eval.fetch_samples --ood",
    "fetch_probe": "python -m eval.fetch_samples --probe",
    "eval_detectors": "python -m eval.eval_detectors",
    "train_probe": "python -m eval.train_face_probe",
    "voice_prep": "python colab/prep_data.py",
    "voice_eval_base": "python colab/eval_voice.py --model base",
    "voice_train": "python colab/train_voice.py",
    "voice_eval_ft": "python colab/eval_voice.py --model ft",
}


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def running(name: str) -> bool:
    pid_file = LOGS / f"{name}.pid"
    return pid_file.exists() and _pid_alive(int(pid_file.read_text() or 0))


def start(name: str, cmd: str | None = None) -> str:
    """Start a job in the background (refuses to start the same job twice)."""
    LOGS.mkdir(exist_ok=True)
    if running(name):
        return f"{name} is already running"
    cmd = cmd or JOBS[name]
    log = open(LOGS / f"{name}.log", "w")
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    p = subprocess.Popen(shlex.split(cmd), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env,
                         start_new_session=True)
    (LOGS / f"{name}.pid").write_text(str(p.pid))
    return f"started {name} (pid {p.pid}): {cmd}"


def status(name: str, lines: int = 25) -> str:
    log = LOGS / f"{name}.log"
    tail = log.read_text(errors="replace").splitlines()[-lines:] if log.exists() else ["(no log yet)"]
    return f"[{name}: {'RUNNING' if running(name) else 'finished'}]\n" + "\n".join(tail)


def stop(name: str) -> str:
    pid_file = LOGS / f"{name}.pid"
    if not running(name):
        return f"{name} is not running"
    os.killpg(int(pid_file.read_text()), 15)
    return f"stopped {name}"
