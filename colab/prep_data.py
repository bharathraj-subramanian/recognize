"""Download and pack the public datasets for the voice fine-tune (run on Colab: python colab/prep_data.py [asv itw gary]).
Writes data/voice_ft/{asv,itw,gary}.npz (int16, 16 kHz mono, silence-trimmed, y: 0=real 1=fake, g=speaker/group).

  asv : ASVspoof2019 LA (SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA): TRAINING source, split by speaker later.
        All bona fide clips + a random ~equal number of spoof clips (the corpus is ~90% spoof).
  itw : In-the-Wild (SpeechAntiSpoofingBenchmarks/InTheWild): EVALUATION ONLY, never trained on.
  gary: garystafford/deepfake-audio-detection: EVALUATION ONLY, never trained on.
"""
from __future__ import annotations

import io
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import voice_ft as v  # noqa: E402

OUT = ROOT / "data" / "voice_ft"
MAX_S = 8


def decode(b: bytes):
    import soundfile as sf
    try:
        x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    except Exception:
        return None
    x = v.trim_silence(v.resample_to_16k(x.mean(axis=1), sr))
    return x[: MAX_S * v.SR] if len(x) >= v.SR // 2 else None   # drop clips with under 0.5 s of sound


def shards(repo: str) -> list[str]:
    from huggingface_hub import HfApi
    return sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                  if f.endswith(".parquet") and "labels" not in f)


def rows(repo: str, shard: str):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    for batch in pq.ParquetFile(hf_hub_download(repo, shard, repo_type="dataset")).iter_batches(batch_size=64):
        yield from batch.to_pylist()


def group_of(r: dict, key: str | None, fallback: str) -> str:
    if key:
        try:
            return str(json.loads(r["notes"])[key])
        except Exception:
            pass
    return fallback


def pack(name: str, clips, labels, groups) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    v.save_set(OUT / f"{name}.npz", clips, labels, groups)
    y = np.array(labels)
    print(f"{name}: {len(clips)} clips | real {int((y == 0).sum())} fake {int((y == 1).sum())} | "
          f"{len(set(groups))} groups | mean {np.mean([len(c) for c in clips]) / v.SR:.1f}s", flush=True)


def prep_asv(seed: int = 0) -> None:
    rng = random.Random(seed)
    repo = "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA"
    keep_spoof = 7355 / 63882   # LA eval: 7355 bona fide vs 63882 spoof -> subsample spoof to roughly balance
    clips, labels, groups = [], [], []
    t = time.time()
    for sh in shards(repo):
        for r in rows(repo, sh):
            y = int(r["label"])
            if y == 1 and rng.random() > keep_spoof:
                continue
            x = decode(r["audio"]["bytes"])
            if x is not None:
                clips.append(x); labels.append(y); groups.append(group_of(r, "speaker_id", "unknown"))
        print(f"  asv {sh}: {len(clips)} kept ({time.time() - t:.0f}s)", flush=True)
    pack("asv", clips, labels, groups)


def prep_balanced(name: str, repo: str, per_class: int, group_key: str | None, per_shard: int | None = None) -> None:
    """Up to per_class clips per class, spread across shards (per_shard) for speaker diversity."""
    clips, labels, groups = [], [], []
    count = {0: 0, 1: 0}
    for sh in shards(repo):
        in_shard = {0: 0, 1: 0}
        for r in rows(repo, sh):
            y = int(r["label"])
            if count[y] >= per_class or (per_shard and in_shard[y] >= per_shard):
                continue
            x = decode(r["audio"]["bytes"])
            if x is not None:
                clips.append(x); labels.append(y); groups.append(group_of(r, group_key, f"{name}{len(clips)}"))
                count[y] += 1; in_shard[y] += 1
        print(f"  {name} {sh}: {count}", flush=True)
        if all(c >= per_class for c in count.values()):
            break
    pack(name, clips, labels, groups)


if __name__ == "__main__":
    which = sys.argv[1:] or ["asv", "itw", "gary"]
    if "asv" in which:
        prep_asv()
    if "itw" in which:
        prep_balanced("itw", "SpeechAntiSpoofingBenchmarks/InTheWild", per_class=800, group_key="speaker", per_shard=110)
    if "gary" in which:
        prep_balanced("gary", "garystafford/deepfake-audio-detection", per_class=500, group_key=None)
