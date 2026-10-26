"""Voice probe: frozen XLS-R voice model (Gustking) hidden states + logistic regression, trained on clean, noisy and
codec-degraded copies of training clips. Fits a 4 GB laptop GPU (inference only, no backprop through the 300M model).
Run: python colab/voice_probe.py     -> eval/voice_probe.json, eval/reports/voice_probe_metrics.txt

Data: data/voice_ft/{asv,itw,gary}.npz (colab/prep_data.py). Every set is split BEFORE training:
  asv and itw by speaker (speaker_split seed 0: train / val / test), gary by clip (each clip is its own group).
Test = each set's test split under the 8 eval conditions (byte-identical renders for the base model and the probe).
Honest scope: In-the-Wild and garystafford TRAIN splits are used for training here, so their test numbers are in-domain
(new speakers / new clips), not out-of-domain. The held-out codecs (g722, adpcm_ms) are never used in training."""
from __future__ import annotations

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import voice_ft as v  # noqa: E402

DATA = ROOT / "data" / "voice_ft"
BASE_MODEL = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
LAYERS = (3, 6, 9, 12, 15, 18, 21, 24)
CAPS = {"asv": (1500, 150, 300), "itw": (1500, 150, 300), "gary": (650, 140, 140)}   # per class: train, val, test
OUT_JSON = ROOT / "eval" / "voice_probe.json"
REPORT = ROOT / "eval" / "reports" / "voice_probe_metrics.txt"


def balanced(y, idx, per_class, rng):
    out = []
    for c in (0, 1):
        pool = [int(i) for i in idx if y[i] == c]
        rng.shuffle(pool)
        out += pool[:per_class]
    return out


def splits():
    """{set: (clips, y, train_idx, val_idx, test_idx)} with speaker/clip-disjoint splits."""
    out = {}
    for name in ("asv", "itw", "gary"):
        clips, y, g = v.load_set(DATA / f"{name}.npz")
        tr, va, te = v.speaker_split(g, seed=0)
        rng = random.Random(0)
        ctr, cva, cte = CAPS[name]
        out[name] = (clips, y, balanced(y, tr, ctr, rng), balanced(y, va, cva, rng), balanced(y, te, cte, rng))
        print(f"{name}: train {len(out[name][2])} val {len(out[name][3])} test {len(out[name][4])} "
              f"(speakers/groups train {len({g[i] for i in tr})}, test {len({g[i] for i in te})})", flush=True)
    return out


class Extractor:
    def __init__(self):
        import torch
        from transformers import AutoModelForAudioClassification
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForAudioClassification.from_pretrained(BASE_MODEL).to(self.dev).eval()
        if self.dev == "cuda":
            self.model = self.model.half()
        self.fake = v.fake_label_index(self.model.config.id2label)

    def __call__(self, X: list[np.ndarray], bs: int = 16) -> np.ndarray:
        """(n, 1024*len(LAYERS)+1): mean-pooled hidden states of LAYERS + the base model's fake-minus-real logit."""
        torch = self.torch
        out = []
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(np.stack([v.normalize(v.loop_pad(x)) for x in X[i:i + bs]])).to(self.dev)
            if self.dev == "cuda":
                xb = xb.half()
            with torch.no_grad():
                o = self.model(input_values=xb, output_hidden_states=True)
            lg = o.logits.float()
            margin = (lg[:, self.fake] - lg[:, 1 - self.fake]).unsqueeze(1)
            pooled = [o.hidden_states[l].float().mean(1) for l in LAYERS]
            out.append(torch.cat(pooled + [margin], 1).cpu().numpy().astype(np.float32))
        return np.concatenate(out)


def train_variants(clip, seed):
    """Clean, noisy (white noise 0-20 dB SNR) and codec/gain/noise-augmented 4 s crops of one training clip."""
    rng = random.Random(seed)
    x = v.random_crop(clip, rng)
    noisy = v.add_noise(x, rng.uniform(0, 20), rng)
    try:
        aug = v.augment(x, rng)
    except Exception:
        aug = noisy
    return [x, noisy, aug]


def build_train(sets, ext, split_pos: int, variants: bool, chunk: int = 400):
    """Features for one split of every set. Clips are rendered `chunk` at a time (ffmpeg on the CPU pool) while the GPU
    scores the previous chunk, so memory stays flat: rendering a whole set first needed ~9 GB and stalled Colab."""
    X_parts, y_parts, src = [], [], []
    pool, pre = ThreadPoolExecutor(8), ThreadPoolExecutor(1)

    def render(clips, idx):
        if variants:
            r = list(pool.map(lambda i: train_variants(clips[i], 1000003 * split_pos + i), idx))
        else:
            r = [[v.loop_pad(clips[i][: v.CROP]), v.add_noise(v.loop_pad(clips[i][: v.CROP]), 10, random.Random(i))]
                 for i in idx]
        return [z for row in r for z in row], len(r[0])

    for name, data in sets.items():
        clips, y, idx = data[0], data[1], data[split_pos]
        t = time.time()
        parts = [idx[i:i + chunk] for i in range(0, len(idx), chunk)]
        nxt = pre.submit(render, clips, parts[0])
        for k, part in enumerate(parts):
            flat, per = nxt.result()
            if k + 1 < len(parts):
                nxt = pre.submit(render, clips, parts[k + 1])
            X_parts.append(ext(flat))
            y_parts.append(np.array([int(y[i]) for i in part for _ in range(per)]))
            src += [name] * len(flat)
            print(f"  {name}: {min((k + 1) * chunk, len(idx))}/{len(idx)} clips ({time.time() - t:.0f}s)", flush=True)
    return np.concatenate(X_parts), np.concatenate(y_parts), np.array(src)


def fit(X, y, C):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-6
    lr = LogisticRegression(C=C, max_iter=4000).fit((X - mu) / sd, y)
    return mu, sd, lr


def cols(sel: str) -> np.ndarray:
    n = 1024
    if sel == "all":
        return np.arange(n * len(LAYERS) + 1)
    if sel == "logit":
        return np.array([n * len(LAYERS)])
    k = LAYERS.index(int(sel[1:]))
    return np.r_[np.arange(k * n, (k + 1) * n), n * len(LAYERS)]


def main() -> None:
    from sklearn.metrics import roc_auc_score
    t0 = time.time()
    sets = splits()
    ext = Extractor()
    cache = DATA / "probe_feats.npz"   # features take ~25 min: cached so a crash in the fit cannot cost them again
    if cache.exists():
        z = np.load(cache)
        Xtr, ytr, Xva, yva, sva = z["Xtr"], z["ytr"], z["Xva"], z["yva"], z["sva"]
        print("loaded cached features", flush=True)
    else:
        print("extracting training features", flush=True)
        Xtr, ytr, _ = build_train(sets, ext, 2, variants=True)
        print("extracting validation features (clean + 10 dB noise)", flush=True)
        Xva, yva, sva = build_train(sets, ext, 3, variants=False)
        np.savez(cache, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, sva=sva)
    for clips, _, _, _, te in sets.values():   # only test clips are needed from here on: frees ~4 GB (the fit was OOM-killed)
        keep = set(te)
        for i in range(len(clips)):
            if i not in keep:
                clips[i] = None

    best = None
    for sel in [f"L{l}" for l in LAYERS]:   # one layer at a time: "all" (8193 dims) needed >10 GB in the fit and was OOM-killed
        for C in (0.01, 0.1, 1.0):
            c = cols(sel)
            mu, sd, lr = fit(Xtr[:, c], ytr, C)
            p = lr.predict_proba((Xva[:, c] - mu) / sd)[:, 1]
            worst = min(roc_auc_score(yva[sva == s], p[sva == s]) for s in sets)
            print(f"  val {sel:4s} C={C:<5} worst-set AUC {worst:.4f}", flush=True)
            if best is None or worst > best[0]:
                best = (worst, sel, C)
    _, sel, C = best
    print(f"selected {sel} C={C} (val worst-set AUC {best[0]:.4f}); refitting on train+val", flush=True)
    c = cols(sel)
    mu, sd, lr = fit(np.concatenate([Xtr, Xva])[:, c], np.concatenate([ytr, yva]), C)
    probe = {"version": "1", "model": BASE_MODEL, "layers": list(LAYERS), "columns": c.tolist(), "selection": sel, "C": C,
             "mean": mu.tolist(), "std": sd.tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
             "note": "Trained on ASVspoof2019-LA + In-the-Wild + garystafford TRAIN splits with clean/noise/codec copies."}
    OUT_JSON.write_text(json.dumps(probe), encoding="utf-8")

    print("rendering test conditions", flush=True)
    lines, worst = [], {"probe_acc": 1.0, "probe_auc": 1.0}
    hdr = f"{'set/condition':26s} {'base AUC':>8s} {'base acc':>8s} | {'probe AUC':>9s} {'probe acc':>9s}"
    lines.append(hdr)
    for name, (clips, y, _, _, te) in sets.items():
        base = [v.loop_pad(clips[i][: v.CROP]) for i in te]
        yt = np.array([int(y[i]) for i in te])
        for cond in v.EVAL_CONDITIONS:
            with ThreadPoolExecutor(8) as ex:
                X = list(ex.map(lambda a: v.degrade(a[1], cond, seed=a[0]), enumerate(base)))
            F = ext(X)
            p_base = 1 / (1 + np.exp(-F[:, -1]))
            p_probe = lr.predict_proba((F[:, c] - mu) / sd)[:, 1]
            b_auc, p_auc = roc_auc_score(yt, p_base), roc_auc_score(yt, p_probe)
            b_acc, p_acc = float(((p_base >= 0.5) == yt).mean()), float(((p_probe >= 0.5) == yt).mean())
            worst["probe_acc"], worst["probe_auc"] = min(worst["probe_acc"], p_acc), min(worst["probe_auc"], p_auc)
            line = f"{name + '/' + cond:26s} {b_auc:8.3f} {b_acc:8.3f} | {p_auc:9.3f} {p_acc:9.3f}"
            lines.append(line)
            print(line, flush=True)
    summary = (f"\nworst probe accuracy {worst['probe_acc']:.3f} | worst probe AUC {worst['probe_auc']:.3f} "
               f"| goal (>= 0.95 everywhere): {'MET' if worst['probe_acc'] >= 0.95 else 'NOT met'}"
               f"\nselected features: {sel}, C={C}; test sizes per set: "
               + ", ".join(f"{k} {len(d[4])}" for k, d in sets.items()) + f"; total {(time.time() - t0) / 60:.0f} min\n")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + summary, encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
