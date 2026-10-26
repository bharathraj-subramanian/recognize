"""Fine-tune the voice spoof classifier with codec/noise augmentation on a GPU (Colab T4).
    python colab/train_voice.py --max-steps 30 --epochs 1      # smoke test: crashes surface in a minute
    python colab/train_voice.py                                # full run (stops cleanly at --max-minutes)
Data: data/voice_ft/asv.npz from colab/prep_data.py, split BY SPEAKER (seed 0): train / val / test. The test speakers,
In-the-Wild and garystafford are never used here; colab/eval_voice.py measures them afterwards.
Output: models/voice_ft/best (fp16 safetensors + feature-extractor config) and models/voice_ft/history.json."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import voice_ft as v  # noqa: E402

BASE_MODEL = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
VAL_CONDS = ["clean", "aac64", "opus12", "mulaw8k", "noise10dB"]   # noise: the base model's measured weak spot


class TrainSet:
    """Random 4 s crop + random channel degradation per item; the epoch number reseeds augmentation each epoch."""

    def __init__(self, clips, labels, codecs, seed=0):
        self.clips, self.labels, self.codecs, self.seed, self.epoch = clips, labels, codecs, seed, 0

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        import torch
        rng = random.Random((self.seed * 1_000_003 + self.epoch) * 10_000_019 + i)
        x = v.random_crop(self.clips[i], rng)
        try:
            x = v.augment(x, rng, usable=self.codecs)
        except Exception:      # a codec hiccup must not kill training; this item stays clean
            pass
        return torch.from_numpy(v.normalize(v.loop_pad(x))), int(self.labels[i])


def val_cache(clips, y, idx, conds, codecs_ok):
    base = [v.loop_pad(clips[i][: v.CROP]) for i in idx]
    out = {}
    for c in conds:
        spec = v.EVAL_CONDITIONS[c]
        if spec and spec[0] != "noise" and not codecs_ok.get(spec[0]):
            continue
        with ThreadPoolExecutor(8) as ex:
            out[c] = np.stack(list(ex.map(lambda a: v.degrade(a[1], c, seed=a[0]), enumerate(base))))
    return out, y[idx]


def validate(model, cache, yv, fake_idx, bs, dev="cuda"):
    aucs = {c: v.auc_eer(yv, v.predict(model, X, device=dev, batch=bs, fake_index=fake_idx))[0] for c, X in cache.items()}
    model.train()
    return aucs, float(np.mean(list(aucs.values())))


def save(model, fe, out_dir: Path):
    import torch
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, state_dict={k: t.half() if t.is_floating_point() else t
                                               for k, t in model.state_dict().items()}, safe_serialization=True)
    fe.save_pretrained(out_dir)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke test)")
    ap.add_argument("--max-minutes", type=float, default=100.0, help="stop cleanly and keep the best checkpoint")
    ap.add_argument("--val-per-class", type=int, default=300)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=str(ROOT / "data" / "voice_ft" / "asv.npz"))
    ap.add_argument("--out", default=str(ROOT / "models" / "voice_ft"))
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, get_cosine_schedule_with_warmup

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out_dir = Path(a.out)
    clips, y, groups = v.load_set(a.data)
    dev = "cuda" if torch.cuda.is_available() else "cpu"   # CPU only for smoke tests
    tr, va, te = v.speaker_split(groups, seed=0)
    print(f"speakers: train {len({groups[i] for i in tr})} val {len({groups[i] for i in va})} "
          f"test {len({groups[i] for i in te})} (test never used here) | train clips {len(tr)}", flush=True)
    codecs_ok = v.available_codecs()
    train_codecs = [c for c in v.TRAIN_CODECS if codecs_ok.get(c)]
    print("training codecs:", train_codecs, "| held out from training:", v.HELD_OUT_CODECS, flush=True)

    rng = random.Random(a.seed)
    vidx = [int(i) for c in (0, 1) for i in rng.sample([int(j) for j in va if y[j] == c],
                                                          min(a.val_per_class, int(sum(y[va] == c))))]
    vcache, yv = val_cache(clips, y, vidx, VAL_CONDS, codecs_ok)

    model = AutoModelForAudioClassification.from_pretrained(a.base).to(dev)
    try:
        fe = AutoFeatureExtractor.from_pretrained(a.base)
    except Exception:          # tiny test checkpoints may ship no preprocessor config
        from transformers import Wav2Vec2FeatureExtractor
        fe = Wav2Vec2FeatureExtractor(do_normalize=True)
    fake_idx = v.fake_label_index(model.config.id2label)
    real_idx = 1 - fake_idx
    model.freeze_feature_encoder()
    model.gradient_checkpointing_enable()
    model.train()

    ds = TrainSet([clips[i] for i in tr], y[tr], train_codecs, a.seed)
    steps_per_epoch = len(ds) // a.bs
    total = steps_per_epoch * a.epochs if not a.max_steps else min(a.max_steps, steps_per_epoch * a.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total)), total)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    bs_eval = 32

    aucs, mean0 = validate(model, vcache, yv, fake_idx, bs_eval, dev)
    history = {"args": vars(a), "val_conditions": list(vcache), "epochs": [{"epoch": 0, "val_auc": aucs, "mean": mean0}]}
    print(f"epoch 0 (base model) val AUC {aucs} mean {mean0:.4f}", flush=True)
    best, step, t0, stop = -1.0, 0, time.time(), False   # keep the best fine-tuned epoch; the held-out comparison decides
    for ep in range(1, a.epochs + 1):
        ds.epoch = ep
        dl = DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                        generator=torch.Generator().manual_seed(a.seed + ep))
        run_loss, seen, t_ep = 0.0, 0, time.time()
        for xb, yb in dl:
            xb = xb.to(dev, non_blocking=True)
            target = torch.where(yb == 1, fake_idx, real_idx).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                logits = model(input_values=xb).logits
            loss = F.cross_entropy(logits.float(), target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            step += 1; run_loss += loss.item() * len(yb); seen += len(yb)
            if step % 20 == 0:
                el = time.time() - t0
                print(f"step {step}/{total} loss {run_loss / seen:.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{seen / (time.time() - t_ep):.1f} clips/s | {el / 60:.1f} min, ETA {el / step * (total - step) / 60:.1f} min",
                      flush=True)
            if step >= total or (time.time() - t0) / 60 > a.max_minutes:
                stop = True
                break
        aucs, mean = validate(model, vcache, yv, fake_idx, bs_eval, dev)
        history["epochs"].append({"epoch": ep, "steps": step, "train_loss": run_loss / max(seen, 1),
                                  "val_auc": aucs, "mean": mean})
        print(f"epoch {ep} val AUC {aucs} mean {mean:.4f} (best so far {best:.4f})", flush=True)
        if mean > best:
            best = mean
            save(model, fe, out_dir / "best")
            history["best_epoch"] = ep
            print(f"saved new best -> {out_dir / 'best'}", flush=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        if stop:
            break
    if "best_epoch" not in history:
        print("no epoch completed: no checkpoint saved", flush=True)
    print(f"TRAINING DONE in {(time.time() - t0) / 60:.1f} min | best val mean AUC {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
