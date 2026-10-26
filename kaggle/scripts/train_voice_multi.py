"""Train and honestly evaluate the voice head on the features from colab/feat_voice.py.   Colab: python colab/train_voice_multi.py

Leave-one-DATASET-out: each fold trains on the other datasets (clean + noisy + codec-degraded crops, every source and class weighted
equally) and is tested on the held-out dataset's 8 fixed conditions (clean, AAC, MP3, Opus 12 kbps, mu-law, 10 dB noise, and two codecs never
trained on). Accuracy uses the fixed 0.5 cut-off (nothing is tuned on a test set). 'asv5' (ASVspoof5, modern attacks) is SEALED: never used
to train or to choose settings while it is measured. The setting with the best mean dev accuracy is chosen from a small fixed grid, then the
shipped head is fitted on every dataset. Also reports the ORIGINAL model (its own fake-minus-real logit) on the same audio.
Writes /content/out/voice_probe_v2.json and /content/out/voice_metrics.txt."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FEATS = Path("/content/feats/voice")
OUT = Path("/content/out")
OUT.mkdir(parents=True, exist_ok=True)
LAYERS = (3, 6, 9, 12)
DIM = 1024
MARGIN = 4 * DIM
SEALED = "asv5"
GRID = [((6,), 0.1), ((3,), 0.1), ((9,), 0.1), ((12,), 0.1), ((6,), 0.01), ((6, 12), 0.01), ((3, 6, 9, 12), 0.01), ((3, 6, 9, 12), 0.001)]


def load():
    d = {}
    for p in sorted(FEATS.glob("*.npz")):
        z = np.load(p, allow_pickle=True)
        d[p.stem] = dict(Xtr=z["Xtr"], ytr=z["ytr"], Xev=z["Xev"], yev=z["yev"], conds=list(z["conds"]))
    return d


def cols(layers):
    return np.r_[np.concatenate([np.arange(LAYERS.index(l) * DIM, (LAYERS.index(l) + 1) * DIM) for l in layers]), MARGIN]


def stack(d, names, layers):
    c = cols(layers)
    X, y, w = [], [], []
    for n in names:
        a = d[n]["Xtr"]                                     # (n, 3, D)
        a = a.reshape(-1, a.shape[-1])[:, c].astype(np.float32)
        lab = np.repeat(d[n]["ytr"], 3)
        X.append(a); y.append(lab); w.append(np.full(len(a), 1.0 / len(a)))
    X, y, w = np.concatenate(X), np.concatenate(y), np.concatenate(w)
    for k in (0, 1):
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


def evaluate(model, d, name, layers):
    """{condition: (probe acc, probe auc, base acc)} on the held-out source's eval renders."""
    from sklearn.metrics import roc_auc_score
    mu, sd, W, b = model
    c = cols(layers)
    out = {}
    Xev, yev = d[name]["Xev"], d[name]["yev"]
    for k, cond in enumerate(d[name]["conds"]):
        F = Xev[:, k, :].astype(np.float32)
        z = ((F[:, c] - mu) / sd) @ W + b
        base = F[:, MARGIN]
        auc = roc_auc_score(yev, z) if len(set(yev.tolist())) > 1 else float("nan")
        out[cond] = (float(((z > 0) == yev).mean()), float(auc), float(((base > 0) == yev).mean()))
    return out


def main():
    d = load()
    print("sources:", {n: (len(d[n]["ytr"]), len(d[n]["yev"])) for n in d}, flush=True)
    dev = [n for n in d if n != SEALED]
    lines, score = [], {}
    for layers, C in GRID:
        accs = []
        for held in dev:
            X, y, w = stack(d, [n for n in dev if n != held], layers)
            res = evaluate(fit(X, y, w, C), d, held, layers)
            accs += [a for a, _, _ in res.values()]
        score[(layers, C)] = float(np.mean(accs))
        line = f"dev (leave-one-dataset-out) layers={layers} C={C}: mean accuracy over {len(dev)} datasets x 8 conditions = {score[(layers, C)]:.3f}"
        print(line, flush=True); lines.append(line)
    layers, C = max(score, key=score.get)
    line = f"SELECTED layers={layers} C={C}"
    print(line, flush=True); lines.append(line)

    hdr = f"{'held-out dataset':16s} {'condition':18s} {'probe acc':>9s} {'probe AUC':>9s} {'original acc':>12s}"
    lines.append(hdr); print(hdr, flush=True)
    for held in dev + ([SEALED] if SEALED in d else []):
        names = [n for n in dev if n != held]
        X, y, w = stack(d, names, layers)
        res = evaluate(fit(X, y, w, C), d, held, layers)
        tag = held + (" (SEALED)" if held == SEALED else "")
        for cond, (a, u, ba) in res.items():
            line = f"{tag:16s} {cond:18s} {a:9.3f} {u:9.3f} {ba:12.3f}"
            print(line, flush=True); lines.append(line)
        line = f"{tag:16s} {'MEAN / WORST':18s} {np.mean([r[0] for r in res.values()]):9.3f} (worst {min(r[0] for r in res.values()):.3f}) | original mean {np.mean([r[2] for r in res.values()]):.3f}"
        print(line, flush=True); lines.append(line)

    X, y, w = stack(d, list(d), layers)
    mu, sd, W, bias = fit(X, y, w, C)
    r5 = lambda v_: [float("%.5g" % t) for t in v_]
    probe = {"version": "2", "model": "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", "layers": list(layers), "C": C,
             "mean": r5(mu), "std": r5(sd), "coef": r5(W), "intercept": float("%.6g" % bias), "sources": list(d),
             "note": "hidden-state head trained on clean+noisy+codec crops of 7 public datasets (leave-one-dataset-out evaluated)"}
    (OUT / "voice_probe_v2.json").write_text(json.dumps(probe, separators=(",", ":")))
    (OUT / "voice_metrics.txt").write_text("\n".join(lines) + "\n")
    print("saved head:", len(json.dumps(probe)), "bytes | dims", len(W), flush=True)


if __name__ == "__main__":
    main()
