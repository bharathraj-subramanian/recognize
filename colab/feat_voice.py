"""Voice features from SEVEN public datasets, so the probe can be tested on a dataset it never saw. Colab: python colab/feat_voice.py [source ...]

Sources (all labelled bona fide / spoof, public): asv19 (ASVspoof2019 LA), asv21 (ASVspoof2021 DF: codec-compressed attacks),
asv5 (ASVspoof5: modern attacks), itw (In-the-Wild), gary (garystafford), dhruv (Dhruv0100), brspeech (BRSpeech-DF, Portuguese).
Per source: up to PER_CLASS clips per class spread over several shards; split by speaker (clip when unknown) into a TRAIN pool and
a small EVAL pool. Frozen XLS-R classifier (Gustking): mean-pooled hidden states of LAYERS + the base model's fake-minus-real logit.
  train pool: 3 crops per clip (clean / white noise 0-20 dB / random codec+gain+noise)  -> features for the head
  eval pool : the 8 fixed conditions of colab/voice_ft.py (clean, aac, mp3, opus12, mulaw, noise10dB, + g722 / adpcm_ms never trained on)
One resumable .npz per source in /content/feats/voice. Needs colab/voice_ft.py next to it."""
from __future__ import annotations

import io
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

OUT = Path("/content/feats/voice")
OUT.mkdir(parents=True, exist_ok=True)
BASE_MODEL = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
LAYERS = (3, 6, 9, 12)
PER_CLASS, N_EVAL, MAX_S, SHARDS = 900, 100, 8, 4

SOURCES = {   # name -> (repo, speaker key in the 'notes' json or None)
    "asv19": ("SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA", "speaker_id"),
    "asv21": ("SpeechAntiSpoofingBenchmarks/ASVspoof2021_DF", "speaker_id"),
    "asv5": ("SpeechAntiSpoofingBenchmarks/ASVspoof5", "speaker_id"),
    "itw": ("SpeechAntiSpoofingBenchmarks/InTheWild", "speaker"),
    "gary": ("garystafford/deepfake-audio-detection", None),
    "dhruv": ("Dhruv0100/deepfake-audio-detection", None),
    "brspeech": ("AKCIT-Deepfake/BRSpeech-DF", None),
}


def decode(b: bytes):
    import soundfile as sf
    try:
        x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    except Exception:
        return None
    x = v.trim_silence(v.resample_to_16k(x.mean(axis=1), sr))
    return x[: MAX_S * v.SR] if len(x) >= v.SR // 2 else None


def shard_list(repo):
    from huggingface_hub import HfApi
    fs = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet") and "labels" not in f)
    default = [f for f in fs if "default" in f or "/" not in f or f.startswith("data/")]
    fs = default or fs
    step = max(1, len(fs) // SHARDS)
    return fs[::step][:SHARDS]


def label_of(r):
    lab = r["label"]
    if isinstance(lab, str):
        return 0 if lab.lower() in ("bonafide", "real", "genuine") else 1
    return int(lab)


def collect(name):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    repo, spk = SOURCES[name]
    shards = shard_list(repo)
    want = PER_CLASS + N_EVAL
    per_shard = max(want // len(shards), 1)
    count, clips, labels, groups = {0: 0, 1: 0}, [], [], []
    rng = random.Random(0)
    for sh in shards:
        in_shard = {0: 0, 1: 0}
        pf = pq.ParquetFile(hf_hub_download(repo, sh, repo_type="dataset"))
        for batch in pf.iter_batches(batch_size=64):
            for r in batch.to_pylist():
                y = label_of(r)
                if count[y] >= want or in_shard[y] >= per_shard or rng.random() > 0.5:
                    continue
                x = decode(r["audio"]["bytes"])
                if x is None:
                    continue
                g = f"{name}{len(clips)}"
                if spk:
                    try:
                        g = str(json.loads(r["notes"])[spk])
                    except Exception:
                        pass
                clips.append(x); labels.append(y); groups.append(g)
                count[y] += 1; in_shard[y] += 1
            if all(in_shard[c] >= per_shard for c in (0, 1)):
                break
        print(f"  {name} {sh.split('/')[-1]}: {count}", flush=True)
    return clips, np.array(labels), groups


class Extractor:
    def __init__(self):
        import torch
        from transformers import AutoModelForAudioClassification
        self.torch, self.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForAudioClassification.from_pretrained(BASE_MODEL).to(self.dev).half().eval()
        self.fake = v.fake_label_index(self.model.config.id2label)

    def __call__(self, X, bs=16):
        torch, out = self.torch, []
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(np.stack([v.normalize(v.loop_pad(x)) for x in X[i:i + bs]])).to(self.dev).half()
            with torch.no_grad():
                o = self.model(input_values=xb, output_hidden_states=True)
            lg = o.logits.float()
            margin = (lg[:, self.fake] - lg[:, 1 - self.fake]).unsqueeze(1)
            out.append(torch.cat([o.hidden_states[l].float().mean(1) for l in LAYERS] + [margin], 1).cpu().numpy().astype(np.float16))
        return np.concatenate(out)


def train_crops(clip, seed):
    rng = random.Random(seed)
    x = v.random_crop(clip, rng)
    noisy = v.add_noise(x, rng.uniform(0, 20), rng)
    try:
        aug = v.augment(x, rng)
    except Exception:
        aug = noisy
    return [x, noisy, aug]


def run(name, ext):
    dest = OUT / f"{name}.npz"
    if dest.exists():
        print(f"{name}: done already", flush=True)
        return
    t = time.time()
    clips, y, g = collect(name)
    tr, ev, _ = v.speaker_split(g, seed=0, frac=(0.85, 0.15, 0.0))
    ev = np.array([i for c in (0, 1) for i in [j for j in ev if y[j] == c][:N_EVAL]])   # balanced eval pool
    with ThreadPoolExecutor(8) as ex:
        crops = list(ex.map(lambda i: train_crops(clips[i], 7919 * int(i) + 1), tr))   # random.Random rejects numpy ints
    feats = [[] for _ in range(3)]
    for s in range(0, len(crops), 200):
        for k in range(3):
            feats[k].append(ext([c[k] for c in crops[s:s + 200]]))
    Xtr = np.stack([np.concatenate(f) for f in feats], 1)          # (n, 3 variants, D)
    base = [v.loop_pad(clips[i][: v.CROP]) for i in ev]
    Xev = []
    for cond in v.EVAL_CONDITIONS:
        with ThreadPoolExecutor(8) as ex:
            rend = list(ex.map(lambda a: v.degrade(a[1], cond, seed=a[0]), enumerate(base)))
        Xev.append(ext(rend))
    np.savez(dest, Xtr=Xtr, ytr=y[tr], gtr=np.array(g, dtype=object)[tr], Xev=np.stack(Xev, 1), yev=y[ev], conds=np.array(list(v.EVAL_CONDITIONS)))
    print(f"{name}: train {len(tr)} clips x3, eval {len(ev)} clips x{len(Xev)} conditions | real/fake in train {int((y[tr] == 0).sum())}/{int((y[tr] == 1).sum())} | {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or list(SOURCES)
    ext = Extractor()
    for s in which:
        try:
            run(s, ext)
        except Exception as e:
            print(f"{s}: FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)
