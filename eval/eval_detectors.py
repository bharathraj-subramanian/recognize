"""Measure the real detectors on the labelled samples from eval.fetch_samples and (optionally) fit Platt calibration.
Run: python -m eval.eval_detectors [--calibrate] [--face-model ID] [--voice-model ID]
Reports ROC-AUC and EER per sample set. With --calibrate, fits Platt scaling on a stratified HALF of each modality's
samples, reports metrics on the OTHER half, and writes eval/calibration.json. Numbers come from small public samples:
indicative, not a benchmark (PDF 6.6 asks for held-out generators and in-the-wild sets)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

SAMPLES = ROOT / "data" / "eval_samples"


def auc_eer(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import roc_auc_score, roc_curve
    auc = roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    i = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return float(auc), float((fpr[i] + 1 - tpr[i]) / 2)


def platt(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression
    z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))).reshape(-1, 1)
    lr = LogisticRegression(C=10.0).fit(z, y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def apply_platt(p: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    return 1 / (1 + np.exp(-(a * z + b)))


def ece(p, y, bins=10) -> float:
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def score_faces(sets: list[str]):
    from idv.workers import face
    out = {}
    for s in sets:
        ys, ps, miss = [], [], 0
        for label, y in (("real", 0), ("fake", 1)):
            for f in sorted((SAMPLES / s / label).glob("*")):
                r = face.classify_generated(f)
                if r is None:
                    miss += 1
                    continue
                ys.append(y); ps.append(r[0])
        out[s] = (np.array(ys), np.array(ps), miss)
    return out


def score_voice(sets: list[str]):
    from idv.workers import voice
    voice.MIN_SPEECH_S = 0.5  # evaluation only: ASVspoof clips are short; the 2 s production gate would drop half of them
    out = {}
    for s in sets:
        ys, ps, miss = [], [], 0
        for label, y in (("real", 0), ("fake", 1)):
            for f in sorted((SAMPLES / s / label).glob("*")):
                r = voice.analyze_voice(f, want_spans=False)
                if r is None or not r:
                    miss += 1
                    continue
                ys.append(y); ps.append(r[0].p_synthetic)
        out[s] = (np.array(ys), np.array(ps), miss)
    return out


def report(name: str, data, calibrate: bool, key: str, model: str, cal_store: dict) -> None:
    for s, (y, p, miss) in data.items():
        if len(set(y)) < 2:
            print(f"{name}/{s}: not enough data (missing={miss})"); continue
        auc, eer = auc_eer(y, p)
        print(f"{name}/{s:16s} n={len(y):3d} missing={miss:2d} AUC={auc:.3f} EER={eer:.3f} "
              f"mean p(real)={p[y == 0].mean():.2f} mean p(fake)={p[y == 1].mean():.2f}")
    if calibrate:
        use = {k: v for k, v in data.items() if k.endswith("_ood")} or data  # calibrate on out-of-domain data when we have it
        print(f"{name}: calibrating on {list(use)}")
        ys = np.concatenate([d[0] for d in use.values()]); ps = np.concatenate([d[1] for d in use.values()])
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(ys)); half = len(ys) // 2
        fit, held = idx[:half], idx[half:]
        a, b = platt(ps[fit], ys[fit])
        pc = apply_platt(ps[held], a, b)
        auc, eer = auc_eer(ys[held], pc)
        print(f"{name} Platt a={a:.2f} b={b:.2f}: held-out half n={len(held)} AUC={auc:.3f} EER={eer:.3f} "
              f"ECE raw={ece(ps[held], ys[held]):.3f} -> calibrated={ece(pc, ys[held]):.3f}")
        a, b = platt(ps, ys)  # final parameters use all samples
        cal_store[key] = {"model": model, "a": a, "b": b, "n": int(len(ys)),
                          "note": "Platt on small public samples; prior 0.5; not a real-world calibration"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--face-model"); ap.add_argument("--voice-model")
    ap.add_argument("--only", choices=["face", "voice"])
    a = ap.parse_args()
    if a.face_model: os.environ["IDV_FACE_CLS"] = a.face_model
    if a.voice_model: os.environ["IDV_VOICE_CLS"] = a.voice_model
    from idv import models
    cal_path = models.CALIBRATION_PATH
    cal = json.loads(cal_path.read_text()) if cal_path.exists() else {}
    if a.calibrate:  # evaluate RAW scores when fitting
        models.CALIBRATION_PATH = ROOT / "eval" / "_nonexistent.json"
    if a.only != "voice":
        print("face: CLIP probe (in-sample generators; see eval/reports/face_probe_metrics.txt for leave-one-generator-out)")
        report("face", score_faces(["faces_gan", "faces_diffusion"]), False, "face_probe", "clip+probe", cal)
    if a.only != "face":
        print("voice model:", models.model_id("voice_cls"))
        report("voice", score_voice(["audio", "audio_ood"]), a.calibrate, "voice_cls", models.model_id("voice_cls"), cal)
    if models.errors:
        print("MODEL ERRORS:", models.errors)
    if a.calibrate:
        models.CALIBRATION_PATH = cal_path
        cal_path.write_text(json.dumps(cal, indent=2))
        print("wrote", cal_path)


if __name__ == "__main__":
    main()
