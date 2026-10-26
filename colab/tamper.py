"""Image manipulation (AI inpainting / local edit) detector: features + honest evaluation, public data only.   Colab: python colab/tamper.py

Data: KhangTruong/Tampered-Images-Combined-Dataset (cc-by-sa-4.0; real vs AI-edited images from CocoGlide, OpenSDID SD1.5 / SDXL / Flux.1,
SAGI-D, TGIF2 Flux). Features per image: CLS tokens of frozen CLIP ViT-L/14 layers (whole image squashed to 224, so no region is cropped away)
+ classic forensic cues (error-level-analysis and noise-residual statistics on an 8x8 grid, plus max/median/spread of each map: an edited
region shows up as cells that disagree with the rest).
Protocol: leave-one-SOURCE-out on CocoGlide / SD1.5 / SDXL / SAGI-D; the two Flux sets are SEALED together (an unseen generator, never used
to choose anything). Final out-of-domain check: sifta-document-forgery-dataset (real vs forged DOCUMENTS), never trained on.
Fixed 0.5 cut-off; nothing is tuned on a test set. Writes /content/out/tamper_probe.json (only if it is worth shipping) and tamper_metrics.txt."""
from __future__ import annotations

import io
import json
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

FEATS = Path("/content/feats/tamper")
OUT = Path("/content/out")
FEATS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
CLIP_ID = "openai/clip-vit-large-patch14"
LAYERS = (12, 16, 20, 24)
DIM = 1024
PER = 900                       # images per (source, label)
SEALED = ["OpenSDID_Flux.1", "TGIF2_flux1dev"]
GRID_N = 8


def forensic(img: Image.Image) -> np.ndarray:
    """ELA + noise-residual grid statistics on a <=512 px centre region (native pixels, no resampling)."""
    w, h = img.size
    s = min(512, w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).convert("RGB")
    b = io.BytesIO(); img.save(b, "JPEG", quality=90)
    re = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    ela = np.abs(np.asarray(img, np.float32) - np.asarray(re, np.float32)).mean(2)
    g = img.convert("L")
    noise = np.abs(np.asarray(g, np.float32) - np.asarray(g.filter(ImageFilter.MedianFilter(3)), np.float32))
    f = []
    for m in (ela, noise):
        k = s // GRID_N
        cells = m[: k * GRID_N, : k * GRID_N].reshape(GRID_N, k, GRID_N, k).mean((1, 3)).ravel()
        f += list(cells) + [cells.max(), np.percentile(cells, 90), np.median(cells), cells.std() / (cells.mean() + 1e-6)]
    return np.array(f, np.float32)


class Extractor:
    def __init__(self):
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModel
        self.torch, self.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.clip = CLIPVisionModel.from_pretrained(CLIP_ID).to(self.dev).half().eval()
        self.proc = CLIPImageProcessor.from_pretrained(CLIP_ID)

    def clip_feats(self, imgs, bs=48):
        torch, res = self.torch, []
        for i in range(0, len(imgs), bs):
            sq = [im.convert("RGB").resize((224, 224), Image.BICUBIC) for im in imgs[i:i + bs]]
            px = self.proc(images=sq, return_tensors="pt", do_resize=False, do_center_crop=False)["pixel_values"].to(self.dev).half()
            with torch.no_grad():
                hs = self.clip(pixel_values=px, output_hidden_states=True).hidden_states
            res.append(torch.cat([hs[l][:, 0, :] for l in LAYERS], 1).float().cpu().numpy().astype(np.float16))
        return np.concatenate(res)

    def __call__(self, imgs):
        return self.clip_feats(imgs), np.stack([forensic(im) for im in imgs])


def extract_tamper(ext):
    from datasets import load_dataset
    ds = load_dataset("KhangTruong/Tampered-Images-Combined-Dataset", split="cross_test", streaming=True).select_columns(["image", "label", "dataset"])
    ds = ds.shuffle(seed=0, buffer_size=3000)
    count, bufs = {}, {}
    t = time.time()

    def flush(key):
        imgs, _ = bufs[key]
        if not imgs:
            return
        Xc, Xf = ext(imgs)
        old = FEATS / f"{key[0]}__{key[1]}.npz"
        if old.exists():
            z = np.load(old); Xc, Xf = np.concatenate([z["Xc"], Xc]), np.concatenate([z["Xf"], Xf])
        np.savez(old, Xc=Xc, Xf=Xf)
        bufs[key] = ([], 0)

    for ex in ds:
        key = (ex["dataset"], int(ex["label"]))
        if count.get(key, 0) >= PER:
            continue
        count[key] = count.get(key, 0) + 1
        bufs.setdefault(key, ([], 0))[0].append(ex["image"])
        if len(bufs[key][0]) >= 96:
            flush(key)
    for key in list(bufs):
        flush(key)
    print(f"tamper features: {dict(count)} in {time.time() - t:.0f}s", flush=True)


def extract_docs(ext):
    from datasets import load_dataset
    imgs, y = [], []
    for split in ("train", "validation", "test"):
        for ex in load_dataset("zodumair/sifta-document-forgery-dataset", split=split):
            imgs.append(ex["image"]); y.append(int(ex["label"] == 1 or ex["label_name"] == "forged"))
    Xc, Xf = ext(imgs)
    np.savez(FEATS / "docs.npz", Xc=Xc, Xf=Xf, y=np.array(y))
    print(f"document set: {len(y)} images, {sum(y)} forged", flush=True)


# ------------------------------------------------------------------------------------------ training / evaluation
def cols_clip(layers):
    return np.concatenate([np.arange(LAYERS.index(l) * DIM, (LAYERS.index(l) + 1) * DIM) for l in layers]) if layers else np.array([], int)


def build(names, layers, use_for):
    X, y, w = [], [], []
    for n in names:
        for lab in (0, 1):
            p = FEATS / f"{n}__{lab}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            a = np.concatenate([z["Xc"][:, cols_clip(layers)].astype(np.float32), z["Xf"]], 1) if use_for else z["Xc"][:, cols_clip(layers)].astype(np.float32)
            X.append(a); y.append(np.full(len(a), lab)); w.append(np.full(len(a), 1.0 / len(a)))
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
        loss = (wt * torch.nn.functional.softplus(-(2 * yt - 1) * (Xs @ W + b))).mean() + lam * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return mu.cpu().numpy(), sd.cpu().numpy(), W.detach().cpu().numpy(), float(b.item())


def test(model, names, layers, use_for):
    from sklearn.metrics import roc_auc_score
    X, y, _ = build(names, layers, use_for)
    mu, sd, W, b = model
    z = ((X - mu) / sd) @ W + b
    return roc_auc_score(y, z), float(((z > 0) == y).mean()), float((z[y == 1] > 0).mean()), float((z[y == 0] > 0).mean())


GRID = [((24,), True, 0.01), ((16, 20), True, 0.01), ((12, 16, 20, 24), True, 0.01), ((), True, 0.1), ((16, 20), False, 0.01), ((12, 16, 20, 24), True, 0.001)]


def main():
    ext = Extractor()
    if not any(FEATS.glob("*__*.npz")):
        extract_tamper(ext)
    if not (FEATS / "docs.npz").exists():
        extract_docs(ext)
    names = sorted({p.name.split("__")[0] for p in FEATS.glob("*__*.npz")})
    dev = [n for n in names if n not in SEALED]
    print("sources:", names, "| dev:", dev, "| sealed:", SEALED, flush=True)
    lines, score = [], {}
    for layers, use_for, C in GRID:
        accs, aucs = [], []
        for held in dev:
            tr = [n for n in dev if n != held]
            m = fit(*build(tr, layers, use_for), C)
            auc, acc, _, _ = test(m, [held], layers, use_for)
            aucs.append(auc); accs.append(acc)
        score[(layers, use_for, C)] = float(np.mean(aucs))
        line = f"dev leave-one-source-out clip_layers={layers} forensic={use_for} C={C}: mean AUC {np.mean(aucs):.3f} mean acc {np.mean(accs):.3f}"
        print(line, flush=True); lines.append(line)
    layers, use_for, C = max(score, key=score.get)
    line = f"SELECTED clip_layers={layers} forensic={use_for} C={C}"
    print(line, flush=True); lines.append(line)
    for held in dev:
        auc, acc, tpr, fpr = test(fit(*build([n for n in dev if n != held], layers, use_for), C), [held], layers, use_for)
        line = f"  held-out {held:18s}: AUC {auc:.3f} acc {acc:.3f} (edits caught {tpr:.2f}, real flagged {fpr:.2f})"
        print(line, flush=True); lines.append(line)
    m = fit(*build(dev, layers, use_for), C)
    auc, acc, tpr, fpr = test(m, SEALED, layers, use_for)
    line = f"SEALED {SEALED}: AUC {auc:.3f} acc {acc:.3f} (edits caught {tpr:.2f}, real flagged {fpr:.2f})"
    print(line, flush=True); lines.append(line)

    m = fit(*build(names, layers, use_for), C)       # shipped head
    z = np.load(FEATS / "docs.npz")
    Xd = np.concatenate([z["Xc"][:, cols_clip(layers)].astype(np.float32), z["Xf"]], 1) if use_for else z["Xc"][:, cols_clip(layers)].astype(np.float32)
    from sklearn.metrics import roc_auc_score
    zz = ((Xd - m[0]) / m[1]) @ m[2] + m[3]
    line = (f"DOCUMENT forgery set (never trained on, n={len(z['y'])}): AUC {roc_auc_score(z['y'], zz):.3f} acc {((zz > 0) == z['y']).mean():.3f} "
            f"(forged caught {(zz[z['y'] == 1] > 0).mean():.2f}, real flagged {(zz[z['y'] == 0] > 0).mean():.2f})")
    print(line, flush=True); lines.append(line)
    r5 = lambda v_: [float("%.5g" % t) for t in v_]
    probe = {"version": "1", "clip": CLIP_ID, "clip_layers": list(layers), "forensic": bool(use_for), "C": C, "mean": r5(m[0]), "std": r5(m[1]),
             "coef": r5(m[2]), "intercept": float("%.6g" % m[3]), "sources": names}
    (OUT / "tamper_probe.json").write_text(json.dumps(probe, separators=(",", ":")))
    (OUT / "tamper_metrics.txt").write_text("\n".join(lines) + "\n")
    print("saved", len(json.dumps(probe)), "bytes", flush=True)


if __name__ == "__main__":
    main()
