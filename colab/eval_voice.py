"""Evaluate a voice spoof classifier on held-out sets under channel degradations (Colab GPU or local).
    python colab/eval_voice.py --model base        # the current production model (Gustking XLS-R)
    python colab/eval_voice.py --model ft          # models/voice_ft/best from colab/train_voice.py
    python colab/eval_voice.py --compare           # table: base vs ft, per set and condition
Sets: asv_test (ASVspoof speakers never trained on), itw (In-the-Wild) and gary (never trained on).
Every clip is rendered ONCE per condition into a cache, so both models score byte-identical audio."""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import voice_ft as v  # noqa: E402

DATA = ROOT / "data" / "voice_ft"
CACHE = DATA / "eval_cache"
REPORTS = ROOT / "eval" / "reports"
BASE_MODEL = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
FT_MODEL = ROOT / "models" / "voice_ft" / "best"


def pick_balanced(y: np.ndarray, idx: np.ndarray, per_class: int, seed: int = 0) -> np.ndarray:
    rng = random.Random(seed)
    out = []
    for c in (0, 1):
        pool = [int(i) for i in idx if y[i] == c]
        rng.shuffle(pool)
        out += pool[:per_class]
    return np.array(sorted(out))


def eval_indices(name: str, y: np.ndarray, groups: list, per_class: int) -> np.ndarray:
    if name == "asv_test":
        _, _, test = v.speaker_split(groups, seed=0)   # same split as training: these speakers are never trained on
        return pick_balanced(y, test, per_class)
    return pick_balanced(y, np.arange(len(y)), per_class)


def usable_conditions(conds: list[str]) -> list[str]:
    """Drop conditions whose codec this ffmpeg build cannot round-trip (reported, never silently)."""
    ok = v.available_codecs()
    keep = []
    for c in conds:
        spec = v.EVAL_CONDITIONS[c]
        if spec is None or spec[0] == "noise" or ok.get(spec[0], False):
            keep.append(c)
        else:
            print(f"skip condition {c}: codec {spec[0]} unavailable in this ffmpeg", flush=True)
    return keep


def build_cache(per_class: int, conds: list[str]) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, file in (("asv_test", "asv"), ("itw", "itw"), ("gary", "gary")):
        src = DATA / f"{file}.npz"
        if not src.exists():
            print(f"skip {name}: {src} missing (run colab/prep_data.py)", flush=True)
            continue
        clips, y, groups = v.load_set(src)
        idx = eval_indices(name, y, groups, per_class)
        base = [v.loop_pad(clips[i][: v.CROP]) for i in idx]      # first 4 s of trimmed speech, loop-padded
        np.save(CACHE / f"{name}_y.npy", y[idx])
        for cond in conds:
            out = CACHE / f"{name}_{cond}.npy"
            if out.exists():
                continue
            with ThreadPoolExecutor(8) as ex:                      # ffmpeg subprocesses: threads are enough
                X = list(ex.map(lambda a: v.to_int16(v.degrade(a[1], cond, seed=a[0])), enumerate(base)))
            np.save(out, np.stack(X))
            print(f"cached {name}/{cond}: {len(X)} clips", flush=True)


def load_model(which: str):
    import torch
    from transformers import AutoModelForAudioClassification
    path = BASE_MODEL if which == "base" else str(FT_MODEL if which == "ft" else which)
    m = AutoModelForAudioClassification.from_pretrained(path).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return m, v.fake_label_index(m.config.id2label), path


def evaluate(which: str, conds: list[str]) -> dict:
    from idv import models
    model, fake_idx, path = load_model(which)
    dev = "cuda" if next(model.parameters()).is_cuda else "cpu"
    res = {"model": path, "hardware": models.hardware(), "results": {}}
    for yf in sorted(CACHE.glob("*_y.npy")):
        name = yf.name[:-6]
        y = np.load(yf)
        for cond in conds:
            f = CACHE / f"{name}_{cond}.npy"
            if not f.exists():
                continue
            X = v.from_int16(np.load(f))
            p = v.predict(model, X, device=dev, batch=models.batch_size("voice_windows"), fake_index=fake_idx)
            auc, eer = v.auc_eer(y, p)
            res["results"][f"{name}/{cond}"] = {"auc": round(auc, 4), "eer": round(eer, 4), "n": int(len(y)),
                                                "mean_p_real": round(float(p[y == 0].mean()), 3),
                                                "mean_p_fake": round(float(p[y == 1].mean()), 3)}
            print(f"{which:4s} {name:9s} {cond:10s} AUC={auc:.3f} EER={eer:.3f}", flush=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"voice_eval_{which if which in ('base', 'ft') else 'custom'}.json").write_text(json.dumps(res, indent=2))
    return res


def compare() -> None:
    try:
        b = json.loads((REPORTS / "voice_eval_base.json").read_text())["results"]
        f = json.loads((REPORTS / "voice_eval_ft.json").read_text())["results"]
    except FileNotFoundError as e:
        print("need both base and ft results:", e)
        return
    print(f"{'set/condition':24s} {'base AUC':>9s} {'ft AUC':>8s} {'delta':>7s}   {'base EER':>8s} {'ft EER':>7s}")
    for k in b:
        if k in f:
            d = f[k]["auc"] - b[k]["auc"]
            print(f"{k:24s} {b[k]['auc']:9.3f} {f[k]['auc']:8.3f} {d:+7.3f}   {b[k]['eer']:8.3f} {f[k]['eer']:7.3f}")
    for s in sorted({k.split('/')[0] for k in b}):
        keys = [k for k in b if k.startswith(s + "/") and k in f]
        if keys:
            print(f"{s}: worst-condition AUC base {min(b[k]['auc'] for k in keys):.3f} -> ft {min(f[k]['auc'] for k in keys):.3f}")


def main() -> None:
    global DATA, CACHE, REPORTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base", help="base | ft | path to a model directory")
    ap.add_argument("--per-class", type=int, default=400)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--data-dir", default=str(DATA), help="folder with asv/itw/gary .npz (tests use a synthetic one)")
    ap.add_argument("--reports", default=str(REPORTS))
    a = ap.parse_args()
    DATA, REPORTS = Path(a.data_dir), Path(a.reports)
    CACHE = DATA / "eval_cache"
    if a.compare:
        compare()
        return
    conds = usable_conditions(list(v.EVAL_CONDITIONS))
    build_cache(a.per_class, conds)
    evaluate(a.model, conds)


if __name__ == "__main__":
    main()
