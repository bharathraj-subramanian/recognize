"""Retrain the face probe so low-quality REAL photos are not mistaken for AI-generated ones.

Problem (measured on a real phone/messenger photo): the probe was trained on clean 256-1024 px photos, so heavy JPEG
compression, downscaling and noise push real photos toward "generated" (p=0.90 on a genuine low-quality photo).
Fix: every training photo, real AND fake alike, also gets a degraded copy (downscale, heavy JPEG, sometimes blur or
sensor noise), so degradation carries no label signal; the head is trained on clean + degraded features together.
Protocol is eval/train_face_probe.py's (leave-one-fake-generator-out, 30% of each real source held out); it reports the OLD
clean-only head and the NEW head on both clean and degraded test copies. Degraded features are cached per folder, so a
crash can resume.   Run: python -m eval.train_face_probe_robust
Known confound (unchanged): each fake generator is paired with one real source."""
from __future__ import annotations

import io
import json
import random
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

from eval import train_face_probe as base  # noqa: E402
from idv import models  # noqa: E402
from idv.workers import face  # noqa: E402

DEG = ROOT / "data" / "face_probe_degraded"


def degrade(img: Image.Image, rng: random.Random) -> Image.Image:
    """Messenger/phone-style damage, identical recipe for real and fake: downscale, optional blur and noise, heavy JPEG."""
    w, h = img.size
    f = rng.uniform(0.25, 0.7)
    img = img.resize((max(int(w * f), 96), max(int(h * f), 96)), rng.choice([Image.BILINEAR, Image.BICUBIC]))
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.5)))
    if rng.random() < 0.3:
        a = np.asarray(img).astype(np.float32)
        a += np.random.default_rng(rng.randint(0, 2 ** 31)).normal(0, rng.uniform(2, 8), a.shape)
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(15, 70))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def degraded_features(names: np.ndarray) -> np.ndarray:
    """CLIP features of one degraded copy per image, in the same order as the clean cache. Cached per folder."""
    DEG.mkdir(parents=True, exist_ok=True)
    out = []
    folders = sorted({str(Path(n).parent) for n in names}, key=lambda p: min(i for i, n in enumerate(names) if str(Path(n).parent) == p))
    for folder in folders:
        idx = [i for i, n in enumerate(names) if str(Path(n).parent) == folder]
        cache = DEG / (Path(folder).parent.name + "_" + Path(folder).name + ".npz")
        if cache.exists():
            out.append(np.load(cache)["X"])
            continue
        feats = []
        for s in range(0, len(idx), 16):
            crops = []
            for i in idx[s:s + 16]:
                rng = random.Random(zlib.crc32(names[i].encode()))
                img = degrade(Image.open(names[i]).convert("RGB"), rng)
                obs = face.detect(img)
                crops.append(img if obs is None else face.face_crop(img, obs))
            feats.append(face.clip_features(crops))
        X = np.concatenate(feats)
        np.savez(cache, X=X)
        out.append(X)
        print(f"degraded {cache.name}: {len(idx)}", flush=True)
    return np.concatenate(out)


def platt(z, y):
    from sklearn.linear_model import LogisticRegression
    pl = LogisticRegression(C=10.0).fit(z.reshape(-1, 1), y)
    return float(pl.coef_[0][0]), float(pl.intercept_[0])


def main() -> None:
    d = base.extract()
    X, y, src, names = d["X"], d["y"], d["src"], d["name"]
    Xd = degraded_features(names)
    assert Xd.shape == X.shape, (Xd.shape, X.shape)
    rng = np.random.default_rng(0)
    real_test = np.zeros(len(y), bool)
    for rs in ("ffhq", "wiki"):   # same 30% real hold-out as the original protocol
        idx = np.where((src == rs) & (y == 0))[0]
        real_test[rng.choice(idx, int(0.3 * len(idx)), replace=False)] = True

    lines, held = [], {"old": [], "new": []}
    for g, rsrc in base.PAIRS.items():
        train = (~real_test) & (src != g)
        test = ((src == g) & (y == 1)) | (real_test & (src == rsrc))
        old = base.fit(X[train], y[train])
        new = base.fit(np.concatenate([X[train], Xd[train]]), np.concatenate([y[train], y[train]]))
        row = f"held-out {g:11s} vs {rsrc:5s}:"
        for tag, (mu, sd, lr) in (("old", old), ("new", new)):
            zc = lr.decision_function((X[test] - mu) / sd)
            zd = lr.decision_function((Xd[test] - mu) / sd)
            held[tag].append((zc, zd, y[test]))
            row += f" | {tag} AUC clean {base.auc_eer(y[test], zc)[0]:.3f} degraded {base.auc_eer(y[test], zd)[0]:.3f}"
        print(row, flush=True)
        lines.append(row)

    summary = {}
    for tag in ("old", "new"):
        zc = np.concatenate([a for a, _, _ in held[tag]]); zd = np.concatenate([b for _, b, _ in held[tag]])
        yy = np.concatenate([c for _, _, c in held[tag]])
        a, b = platt(np.concatenate([zc, zd]) if tag == "new" else zc, np.concatenate([yy, yy]) if tag == "new" else yy)
        p = lambda z: 1 / (1 + np.exp(-(a * z + b)))
        real = yy == 0
        summary[tag] = (a, b)
        row = (f"{tag}: pooled AUC clean {base.auc_eer(yy, zc)[0]:.3f} degraded {base.auc_eer(yy, zd)[0]:.3f} | "
               f"real photos flagged at p>0.5: clean {(p(zc[real]) > .5).mean():.3f} degraded {(p(zd[real]) > .5).mean():.3f} | "
               f"fakes caught at p>0.5: clean {(p(zc[~real]) > .5).mean():.3f} degraded {(p(zd[~real]) > .5).mean():.3f}")
        print(row, flush=True)
        lines.append(row)

    mu, sd, lr = base.fit(np.concatenate([X[~real_test], Xd[~real_test]]), np.concatenate([y[~real_test]] * 2))
    a, b = summary["new"]
    old_probe = json.loads(models.FACE_PROBE_PATH.read_text(encoding="utf-8"))
    probe = {"version": "2", "model": models.model_id("clip"), "mean": mu.tolist(), "std": sd.tolist(),
             "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "platt_a": a, "platt_b": b,
             "n_train": int(2 * (~real_test).sum()),
             "heldout_generator_auc": old_probe.get("heldout_generator_auc", {}),
             "note": "v2: trained on clean + degraded (downscale/JPEG/blur/noise) copies of every photo, real and fake. "
                     "Leave-one-generator-out metrics in eval/reports/face_probe_robust_metrics.txt; real-source confound remains."}
    # Written NEXT TO the shipped probe, never over it: this experiment measured worse leave-one-generator-out AUC (see PROGRESS.md).
    target = models.FACE_PROBE_PATH.with_name("face_probe_robust_experiment.json")
    target.write_text(json.dumps(probe), encoding="utf-8")
    out = ROOT / "eval" / "reports" / "face_probe_robust_metrics.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", target, "- the shipped", models.FACE_PROBE_PATH.name, "is unchanged", flush=True)


if __name__ == "__main__":
    main()
