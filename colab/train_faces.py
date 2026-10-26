"""Train and honestly evaluate the real-vs-generated face head on the features from colab/feat_faces.py.   Colab: python colab/train_faces.py

Head: standardise -> L2 logistic regression (GPU LBFGS) on the CLS tokens of the chosen CLIP layers. Training uses clean AND degraded
copies of every image; every source gets equal total weight, and real/fake classes are balanced, so a big source cannot dominate.
Protocol (nothing is tuned on a test set):
  * SEALED pair: a ChatGPT source (GPT-image-2 if extracted, else GPT-4o text-to-image) + real 'imdb' are never used for
    training or for choosing settings while measuring. Headline number: does it catch ChatGPT faces it never saw?
  * DEV folds: each fold holds out one whole fake source and one whole real source; the other dev sources train. The setting
    (layers, C) with the best mean dev AUC is chosen from a small fixed grid.
  * Report AUC and accuracy at the fixed 0.5 cut-off on clean and degraded copies. The shipped head is then fitted on everything.
Writes /content/out/face_probe_v2.json (selected layer columns only) and /content/out/face_metrics.txt."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

FEATS = Path("/content/feats/faces")
OUT = Path("/content/out")
OUT.mkdir(parents=True, exist_ok=True)
LAYERS = (8, 12, 16, 20, 24)
DIM = 1024
REAL = ["celebahq", "ffhq", "wiki", "imdb", "gpt4o_edit_src"]
FAKE = ["stylegan1", "stylegan2", "stylegan2zoo", "sd_text2img", "faceswap", "inpainting", "dalle2", "gpt4o_edit", "gpt4o_t2i", "gptimage2"]
# Sealed = ChatGPT's newest model when its (gated) set was extracted: trained on GPT-4o, tested on GPT-image-2 it never saw.
SEALED_FAKE = "gptimage2" if (FEATS / "gptimage2.npz").exists() else "gpt4o_t2i"
SEALED_REAL = "imdb"
DEV_FAKE = [f for f in FAKE if f != SEALED_FAKE]
DEV_REAL = [r for r in REAL if r != SEALED_REAL]
GRID = [((24,), 0.01), ((16,), 0.01), ((12,), 0.01), ((8,), 0.01), ((16, 20), 0.01), ((12, 16, 20), 0.01), ((8, 12, 16, 20, 24), 0.01),
        ((12, 16, 20), 0.001), ((8, 12, 16, 20, 24), 0.001)]


def load():
    d = {}
    for p in sorted(FEATS.glob("*.npz")):
        z = np.load(p)
        d[p.stem] = (z["X"][z["ok"]], z["Xd"][z["okd"]], int(z["y"][0]))   # only rows where a face was found (like the product)
    return d


def cols(layers):
    return np.concatenate([np.arange(LAYERS.index(l) * DIM, (LAYERS.index(l) + 1) * DIM) for l in layers])


def stack(d, names, layers, which=("clean", "deg")):
    c = cols(layers)
    X, y, w = [], [], []
    for n in names:
        for v in which:
            a = d[n][0 if v == "clean" else 1][:, c].astype(np.float32)
            X.append(a); y.append(np.full(len(a), d[n][2])); w.append(np.full(len(a), 1.0 / len(a)))
    X, y, w = np.concatenate(X), np.concatenate(y), np.concatenate(w)
    for k in (0, 1):                     # equal total weight per class
        w[y == k] *= 0.5 / w[y == k].sum()
    return X, y, w * len(y)


def fit(X, y, w, C):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xt = torch.from_numpy(X).to(dev); yt = torch.from_numpy(y).float().to(dev); wt = torch.from_numpy(w).float().to(dev)
    mu = (Xt * wt[:, None]).sum(0) / wt.sum()
    sd = (((Xt - mu) ** 2 * wt[:, None]).sum(0) / wt.sum()).sqrt() + 1e-6
    Xs = (Xt - mu) / sd
    W = torch.zeros(X.shape[1], device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    lam = 1.0 / (C * len(y))
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=250, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = Xs @ W + b
        loss = (wt * torch.nn.functional.softplus(-(2 * yt - 1) * z)).mean() + lam * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return mu.cpu().numpy(), sd.cpu().numpy(), W.detach().cpu().numpy(), float(b.item())


def score(model, X):
    mu, sd, W, b = model
    return ((X - mu) / sd) @ W + b


def metrics(model, d, fake, real, layers):
    from sklearn.metrics import roc_auc_score
    c = cols(layers)
    out = {}
    for v, k in (("clean", 0), ("deg", 1)):
        zf, zr = score(model, d[fake][k][:, c].astype(np.float32)), score(model, d[real][k][:, c].astype(np.float32))
        y = np.r_[np.ones(len(zf)), np.zeros(len(zr))]
        z = np.r_[zf, zr]
        out[v] = (roc_auc_score(y, z), ((zf > 0).mean() + (zr <= 0).mean()) / 2, (zf > 0).mean(), (zr > 0).mean())   # auc, bal-acc, fake caught, real flagged
    return out


def main():
    d = load()
    missing = [n for n in REAL + FAKE if n not in d]
    print("sources:", {n: len(d[n][0]) for n in d}, "| missing:", missing, flush=True)
    use_real = [n for n in DEV_REAL if n in d]
    use_fake = [n for n in DEV_FAKE if n in d]
    lines = []
    results = {}
    for layers, C in GRID:
        aucs = []
        for i, f in enumerate(use_fake):
            r = use_real[i % len(use_real)]
            train = [n for n in use_real + use_fake if n not in (f, r)]
            X, y, w = stack(d, train, layers)
            m = fit(X, y, w, C)
            res = metrics(m, d, f, r, layers)
            aucs.append((res["clean"][0], res["deg"][0]))
        mc, md = np.mean([a for a, _ in aucs]), np.mean([b for _, b in aucs])
        results[(layers, C)] = (mc + md) / 2
        line = f"dev folds layers={layers} C={C}: mean AUC clean {mc:.3f} degraded {md:.3f}"
        print(line, flush=True); lines.append(line)
    (layers, C) = max(results, key=results.get)
    line = f"SELECTED layers={layers} C={C} (mean dev AUC {results[(layers, C)]:.3f})"
    print(line, flush=True); lines.append(line)

    # per-fold detail for the selected setting + the last-layer-only baseline
    for tag, (ls, cc) in (("selected", (layers, C)), ("baseline last layer", ((24,), 0.01))):
        for i, f in enumerate(use_fake):
            r = use_real[i % len(use_real)]
            X, y, w = stack(d, [n for n in use_real + use_fake if n not in (f, r)], ls)
            res = metrics(fit(X, y, w, cc), d, f, r, ls)
            line = (f"  [{tag}] hold out fake={f:12s} real={r:8s}: clean AUC {res['clean'][0]:.3f} acc {res['clean'][1]:.3f} "
                    f"(fakes caught {res['clean'][2]:.2f}, reals flagged {res['clean'][3]:.2f}) | degraded AUC {res['deg'][0]:.3f} acc {res['deg'][1]:.3f}")
            print(line, flush=True); lines.append(line)

    # sealed test: trained on all DEV sources only
    if SEALED_FAKE in d and SEALED_REAL in d:
        for tag, (ls, cc) in (("selected", (layers, C)), ("baseline last layer", ((24,), 0.01))):
            X, y, w = stack(d, use_real + use_fake, ls)
            res = metrics(fit(X, y, w, cc), d, SEALED_FAKE, SEALED_REAL, ls)
            line = (f"SEALED [{tag}] fake={SEALED_FAKE} vs real={SEALED_REAL}: clean AUC {res['clean'][0]:.3f} acc {res['clean'][1]:.3f} "
                    f"(fakes caught {res['clean'][2]:.2f}, reals flagged {res['clean'][3]:.2f}) | degraded AUC {res['deg'][0]:.3f} acc {res['deg'][1]:.3f} "
                    f"(fakes caught {res['deg'][2]:.2f}, reals flagged {res['deg'][3]:.2f})")
            print(line, flush=True); lines.append(line)

    # shipped head: all sources; Platt calibration from the pooled dev-fold decisions of the selected setting
    from sklearn.linear_model import LogisticRegression
    zs, ys = [], []
    c = cols(layers)
    for i, f in enumerate(use_fake):
        r = use_real[i % len(use_real)]
        X, y, w = stack(d, [n for n in use_real + use_fake if n not in (f, r)], layers)
        m = fit(X, y, w, C)
        for k in (0, 1):
            zf, zr = score(m, d[f][k][:, c].astype(np.float32)), score(m, d[r][k][:, c].astype(np.float32))
            zs += [zf, zr]; ys += [np.ones(len(zf)), np.zeros(len(zr))]
    zs, ys = np.concatenate(zs), np.concatenate(ys)
    pl = LogisticRegression(C=10.0).fit(zs.reshape(-1, 1), ys)
    a, b = float(pl.coef_[0][0]), float(pl.intercept_[0])
    all_names = [n for n in REAL + FAKE if n in d]
    X, y, w = stack(d, all_names, layers)
    mu, sd, W, bias = fit(X, y, w, C)
    r5 = lambda v_: [float("%.5g" % t) for t in v_]
    probe = {"version": "2", "clip": "openai/clip-vit-large-patch14", "layers": list(layers), "crop_cap": 160, "C": C,
             "mean": r5(mu), "std": r5(sd), "coef": r5(W), "intercept": float("%.6g" % bias), "platt_a": float("%.5g" % a), "platt_b": float("%.5g" % b),
             "sources": all_names, "note": "multi-layer CLIP CLS head trained on clean+degraded copies of 11 public face sources"}
    (OUT / "face_probe_v2.json").write_text(json.dumps(probe, separators=(",", ":")))
    (OUT / "face_metrics.txt").write_text("\n".join(lines) + "\n")
    print("saved head:", len(json.dumps(probe)), "bytes | dims", len(W), flush=True)


if __name__ == "__main__":
    main()
