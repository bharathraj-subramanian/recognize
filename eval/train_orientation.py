"""Train the face-orientation head (0/90/180/270) and measure rotation robustness of face.detect().
Run: python -m eval.train_orientation        (features cached in data/orientation_features.npz; ~30 min on a laptop GPU)

Train: data/face_probe faces (eval.fetch_samples --probe), each rotated by 2 random angles; MTCNN candidates at the 4 quarter
turns (exactly what detect() sees at run time) are cropped and labelled with their true residual quarter turn.
Test: data/eval_samples/faces_gan + faces_diffusion (disjoint images), full detect() at fixed angles.
A case is correct when the chosen rotation undoes the input rotation within TOL degrees, relative to the rotation detect()
picks for the upright original. Writes eval/orientation_head.json and eval/reports/orientation_metrics.txt."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from idv import models  # noqa: E402
from idv.workers import face  # noqa: E402

CACHE = ROOT / "data" / "orientation_features.npz"
ANGLES = (0, 20, -30, 45, -60, 90, 135, 180, -150, 270)
TOL = 20.0


def wrap(a: float) -> float:
    return (a + 180) % 360 - 180


def build_features(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    if CACHE.exists():
        z = np.load(CACHE)
        return z["X"], z["y"]
    mtcnn, _ = models.face_stack()
    rng = random.Random(seed)
    files = sorted((ROOT / "data" / "face_probe").glob("*/*/*"))
    crops, labels = [], []
    for k, f in enumerate(files):
        im = Image.open(f).convert("RGB")
        for _ in range(2):
            a = rng.uniform(0, 360)
            src = im.rotate(a, resample=Image.BICUBIC, expand=True)
            for rot in (0, 90, 180, 270):
                img = src if rot == 0 else src.rotate(rot, expand=True)
                r = face._largest(mtcnn, img)
                if r:
                    crops.append(face.square_crop(img, r[0]))
                    labels.append(int(((a + rot + 45) % 360) // 90))   # residual quarter turn: 0 = upright
        if k % 250 == 0:
            print(f"  {k}/{len(files)} images, {len(crops)} crops", flush=True)
    X = np.concatenate([face.clip_features(crops[i:i + 512]) for i in range(0, len(crops), 512)])
    y = np.array(labels)
    np.savez(CACHE, X=X, y=y)
    return X, y


def train(X: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xtr, Xva, ytr, yva = train_test_split((X - mu) / sd, y, test_size=0.15, random_state=0, stratify=y)
    lr = LogisticRegression(C=0.5, max_iter=3000).fit(Xtr, ytr)
    print(f"crop-level accuracy on held-out crops: {lr.score(Xva, yva):.4f} (n={len(yva)}) | class counts {np.bincount(y)}", flush=True)
    lr = LogisticRegression(C=0.5, max_iter=3000).fit((X - mu) / sd, y)
    return {"version": "1", "model": models.model_id("clip"), "classes": ["0", "90", "180", "270"],
            "mean": mu.tolist(), "std": sd.tolist(), "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist()}


def evaluate() -> dict:
    files = sorted((ROOT / "data" / "eval_samples").glob("faces_*/*/*"))
    ok = {a: 0 for a in ANGLES}
    n = {a: 0 for a in ANGLES}
    no_face = 0
    for f in files:
        im = Image.open(f).convert("RGB")
        o0 = face.detect(im)
        if o0 is None:
            no_face += 1
            continue
        for a in ANGLES:
            o = face.detect(im.rotate(a, resample=Image.BICUBIC, expand=True))
            n[a] += 1
            ok[a] += int(o is not None and abs(wrap(a + o.rotation - o0.rotation)) <= TOL and abs(wrap(o0.rotation)) <= 45)
    acc = {a: ok[a] / max(n[a], 1) for a in ANGLES}
    return {"images": len(files), "no_face_upright": no_face, "n_per_angle": n[0], "accuracy": acc,
            "overall": sum(ok.values()) / max(sum(n.values()), 1)}


def main() -> None:
    X, y = build_features()
    head = train(X, y)
    models.ORIENTATION_PATH.write_text(json.dumps(head), encoding="utf-8")
    face._orient = None   # reload the new head
    res = evaluate()
    lines = [f"angle {a:>5}: {res['accuracy'][a]:.3f}" for a in ANGLES]
    report = (f"held-out faces: {res['images']} (no face even upright: {res['no_face_upright']}), {res['n_per_angle']} per angle\n"
              + "\n".join(lines) + f"\noverall: {res['overall']:.4f} (tolerance {TOL} deg)\n")
    print(report, flush=True)
    out = ROOT / "eval" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "orientation_metrics.txt").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
