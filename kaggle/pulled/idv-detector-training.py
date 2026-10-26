"""Kaggle driver: trains the face, voice and image-forgery detector heads on public datasets and leaves only small result files as output.
Scripts come from the private dataset 'idv-scripts'; a failing stage is logged and the next one still runs."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

W = Path("/kaggle/working")
ROOT = W / "recognize"
(ROOT / "colab").mkdir(parents=True, exist_ok=True)
(ROOT / "logs").mkdir(exist_ok=True)
found = list(Path("/kaggle/input").rglob("feat_faces.py"))      # the mount path differs between Kaggle image versions
if not found:
    print("scripts not found; /kaggle/input contains:", [str(p) for p in Path("/kaggle/input").rglob("*")][:40], flush=True)
    raise SystemExit(1)
for f in found[0].parent.glob("*.py"):
    shutil.copy(f, ROOT / "colab" / f.name)
if not os.path.exists("/content"):
    os.symlink(str(W), "/content")          # the scripts keep features in /content/feats and results in /content/out


def step(name, *cmd):
    t = time.time()
    with open(ROOT / "logs" / f"{name}.log", "w") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
    print(f"{name}: exit {rc} in {time.time() - t:.0f}s", flush=True)
    return rc


FACES = ["celebahq", "ffhq", "wiki", "imdb", "stylegan1", "stylegan2", "sd_text2img", "faceswap", "inpainting", "dalle2"]
py = sys.executable
step("pip", py, "-m", "pip", "install", "-q", "facenet-pytorch", "--no-deps")
step("feat_faces", py, "-u", "colab/feat_faces.py", *FACES)
step("train_faces", py, "-u", "colab/train_faces.py")
step("feat_voice", py, "-u", "colab/feat_voice.py")
step("train_voice", py, "-u", "colab/train_voice_multi.py")
step("tamper", py, "-u", "colab/tamper.py")
shutil.rmtree(W / "feats", ignore_errors=True)   # keep the output small: only the heads, metrics and logs travel back
for p in sorted((W / "out").glob("*")):
    print("result:", p.name, p.stat().st_size, "bytes")
