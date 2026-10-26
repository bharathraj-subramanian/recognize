"""Train the face probe: frozen CLIP ViT-L/14 features + logistic-regression head (the PDF's UnivFD-style recipe).

Data: data/face_probe/<generator>/<real|fake>/ from `python -m eval.fetch_samples --probe`.
Protocol (PDF 6.6 "hold out at least one generator"): leave-one-FAKE-generator-out. For each fake generator g we train on the
other generators plus 70% of each real source and test on g (all of it) vs the held-out 30% of the real source that
generator is paired with. AUC/EER per held-out generator are the honest numbers. Platt calibration is fitted on those
held-out predictions so the probabilities describe unseen-generator behaviour. The shipped head is then trained on everything.

Known confound (stated, not solved): each fake generator is paired with one real source (stylegan<->ffhq,
diffusion fakes<->wiki), so a probe can partly learn "which dataset" rather than "is generated".
Run: python -m eval.train_face_probe"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from idv import models  # noqa: E402
from idv.workers import face  # noqa: E402

DATA = ROOT / "data" / "face_probe"
CACHE = ROOT / "data" / "face_probe_features.npz"
PAIRS = {"stylegan": "ffhq", "text2img": "wiki", "inpainting": "wiki", "insight": "wiki"}  # fake generator -> real source


def extract() -> dict:
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return {k: z[k] for k in z.files}
    feats, label, src, name, nodet = [], [], [], [], 0
    for sdir in sorted(p for p in DATA.iterdir() if p.is_dir()):
        for ldir in sorted(p for p in sdir.iterdir() if p.is_dir()):
            files = sorted(ldir.glob("*"))
            print(f"extracting {sdir.name}/{ldir.name}: {len(files)}", flush=True)
            for i in range(0, len(files), 16):
                crops = []
                for f in files[i:i + 16]:
                    img = Image.open(f).convert("RGB")
                    obs = face.detect(img)
                    if obs is None:
                        nodet += 1  # keep the image: the worker falls back to no crop only if no face is found
                        crops.append(img)
                    else:
                        crops.append(face.face_crop(img, obs))
                x = face.clip_features(crops)
                feats.append(x)
            n = len(files)
            label += [1 if ldir.name == "fake" else 0] * n
            src += [sdir.name] * n
            name += [str(f) for f in files]
    out = {"X": np.concatenate(feats), "y": np.array(label), "src": np.array(src), "name": np.array(name),
           "nodet": np.array(nodet)}
    np.savez(CACHE, **out)
    return out


def fit(X, y, C=0.5):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-6
    lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit((X - mu) / sd, y)
    return mu, sd, lr


def auc_eer(y, p):
    from sklearn.metrics import roc_auc_score, roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    i = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return roc_auc_score(y, p), (fpr[i] + 1 - tpr[i]) / 2


def main() -> None:
    d = extract()
    X, y, src = d["X"], d["y"], d["src"]
    print(f"features {X.shape}, faces not detected (used uncropped): {int(d['nodet'])}")
    rng = np.random.default_rng(0)
    real_test = np.zeros(len(y), bool)
    for rs in ("ffhq", "wiki"):  # hold out 30% of each real source for testing
        idx = np.where((src == rs) & (y == 0))[0]
        real_test[rng.choice(idx, int(0.3 * len(idx)), replace=False)] = True

    held_z, held_y, rows = [], [], []
    for g, rsrc in PAIRS.items():
        train = (~real_test) & (src != g)
        test = ((src == g) & (y == 1)) | (real_test & (src == rsrc))
        mu, sd, lr = fit(X[train], y[train])
        z = lr.decision_function((X[test] - mu) / sd)
        auc, eer = auc_eer(y[test], z)
        rows.append((g, int(test.sum()), auc, eer))
        held_z.append(z); held_y.append(y[test])
        print(f"held-out generator {g:11s} vs {rsrc:5s} real: n={test.sum():4d} AUC={auc:.3f} EER={eer:.3f}", flush=True)

    # Platt on pooled held-out decisions => probabilities for unseen generators
    from sklearn.linear_model import LogisticRegression
    hz, hy = np.concatenate(held_z), np.concatenate(held_y)
    pl = LogisticRegression(C=10.0).fit(hz.reshape(-1, 1), hy)
    a, b = float(pl.coef_[0][0]), float(pl.intercept_[0])
    pc = 1 / (1 + np.exp(-(a * hz + b)))
    ece = float(sum(abs(pc[(pc * 10).astype(int).clip(0, 9) == k].mean() - hy[(pc * 10).astype(int).clip(0, 9) == k].mean())
                    * ((pc * 10).astype(int).clip(0, 9) == k).mean() for k in range(10)
                    if ((pc * 10).astype(int).clip(0, 9) == k).any()))
    print(f"pooled held-out: AUC={auc_eer(hy, hz)[0]:.3f} Platt a={a:.2f} b={b:.2f} ECE={ece:.3f}")

    mu, sd, lr = fit(X[~real_test], y[~real_test])  # shipped head: all generators, real_test still held out for the check below
    zt = lr.decision_function((X[real_test] - mu) / sd)
    print(f"shipped head: real held-out mean decision {zt.mean():.2f}; FPR@0.5 after Platt "
          f"{(1 / (1 + np.exp(-(a * zt + b))) > 0.5).mean():.3f}")
    probe = {"version": "1", "model": models.model_id("clip"), "mean": mu.tolist(), "std": sd.tolist(),
             "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "platt_a": a, "platt_b": b,
             "n_train": int((~real_test).sum()),
             "heldout_generator_auc": {g: round(float(auc), 3) for g, _, auc, _ in rows},
             "note": "Trained on public GAN/diffusion faces; metrics are leave-one-generator-out on small samples with a "
                     "real-source confound. Not a benchmark. Retrain on your own data mix before relying on it."}
    models.FACE_PROBE_PATH.write_text(json.dumps(probe), encoding="utf-8")
    reports = ROOT / "eval" / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "face_probe_metrics.txt").write_text("\n".join(
        f"held-out {g}: n={n} AUC={auc:.3f} EER={eer:.3f}" for g, n, auc, eer in rows) +
        f"\npooled AUC={auc_eer(hy, hz)[0]:.3f} ECE(after Platt)={ece:.3f}\n", encoding="utf-8")
    print("saved", models.FACE_PROBE_PATH)


if __name__ == "__main__":
    main()
