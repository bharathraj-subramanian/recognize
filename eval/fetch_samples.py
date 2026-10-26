"""Fetch small labelled public samples for sanity-evaluating the real detectors.
Run: python -m eval.fetch_samples   (downloads ~1 GB of shards once; samples land in data/eval_samples/, gitignored)
Layout: data/eval_samples/{faces_gan,faces_diffusion,audio}/{real,fake}/..."""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

N = 80
OUT = Path(__file__).resolve().parent.parent / "data" / "eval_samples"


def _rows(parquet_path: str, n: int, col: str):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(parquet_path)
    got = 0
    for batch in pf.iter_batches(batch_size=32):
        for row in batch.to_pylist():
            yield row
            got += 1
            if got >= n:
                return


def faces_gan() -> None:
    from huggingface_hub import hf_hub_download
    for label in ("real", "fake"):
        p = hf_hub_download(f"34data/140k-real-fake-faces-{label}", "data.parquet", repo_type="dataset")
        d = OUT / "faces_gan" / label
        d.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(_rows(p, N, "image")):
            (d / f"{i:03d}.jpg").write_bytes(bytes(r["image"]))
    print("faces_gan done")


def faces_diffusion() -> None:
    """Real = IMDB-WIKI crops ('wiki.zip'); fake = text2img / inpainting / insight diffusion outputs.
    Read only the first N members via HTTP range requests instead of downloading ~1 GB zips."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    for label, zname, k in (("real", "wiki.zip", N), ("fake", "text2img.zip", N // 2), ("fake", "inpainting.zip", N // 4),
                            ("fake", "insight.zip", N // 4)):
        d = OUT / "faces_diffusion" / label
        d.mkdir(parents=True, exist_ok=True)
        with fs.open(f"datasets/OpenRL/DeepFakeFace/{zname}", "rb") as f, zipfile.ZipFile(f) as z:
            names = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))][:k]
            for i, n in enumerate(names):
                (d / f"{zname[:-4]}_{i:03d}{Path(n).suffix}").write_bytes(z.read(n))
    print("faces_diffusion done")


def audio() -> None:
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA", "data/test-00000-of-00009.parquet",
                        repo_type="dataset")
    counts = {"real": 0, "fake": 0}
    for r in _rows(p, 10_000, "audio"):
        # ASVspoof convention: 'bonafide' = real, 'spoof' = fake. Label name comes from the notes/labels; see below.
        lab = r.get("label")
        key = "real" if str(lab) in ("bonafide", "0", "real") else "fake"
        if counts[key] >= N // 2:
            if all(v >= N // 2 for v in counts.values()):
                break
            continue
        d = OUT / "audio" / key
        d.mkdir(parents=True, exist_ok=True)
        data, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
        sf.write(d / f"{counts[key]:03d}.wav", data, sr)
        counts[key] += 1
    print("audio done", counts)


def audio_ood() -> None:
    """Out-of-domain voice set (different source from ASVspoof): garystafford/deepfake-audio-detection."""
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    files = [f for f in HfApi().list_repo_files("garystafford/deepfake-audio-detection", repo_type="dataset")
             if f.endswith(".parquet")]
    counts = {"real": 0, "fake": 0}
    names = ["real", "fake"]  # ClassLabel order from the dataset card
    for f in files:
        for r in _rows(hf_hub_download("garystafford/deepfake-audio-detection", f, repo_type="dataset"), 5000, "audio"):
            key = names[int(r["label"])]
            if counts[key] >= N:
                if all(v >= N for v in counts.values()):
                    break
                continue
            d = OUT / "audio_ood" / key
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{counts[key]:03d}.bin").write_bytes(r["audio"]["bytes"])  # keep the original container; ffmpeg/soundfile decode it
            counts[key] += 1
        if all(v >= N for v in counts.values()):
            break
    print("audio_ood done", counts)


if __name__ == "__main__" and "--ood" in sys.argv:
    audio_ood()

if __name__ == "__main__" and "--probe" not in sys.argv and "--ood" not in sys.argv:
    for fn in (faces_gan, faces_diffusion, audio):
        try:
            fn()
        except Exception as e:  # keep going: partial samples are still useful
            print(fn.__name__, "FAILED:", repr(e)[:300])


# ---------------------------------------------------------------- larger probe-training set
PROBE = OUT.parent / "face_probe"  # data/face_probe/<generator>/<label>/; gitignored like eval_samples


def face_probe_set(skip: int = 100) -> None:
    """Training data for the CLIP face probe, keyed by generator so whole generators can be held out.
    Indices start at `skip` so nothing overlaps the evaluation samples above.
      real: ffhq (older GAN real source) and wiki (IMDB-WIKI crops, real source for the diffusion fakes)
      fake: stylegan, text2img, inpainting, insight"""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, hf_hub_download
    plan = {"ffhq": ("real", 500), "stylegan": ("fake", 500)}
    for gen, (label, n) in plan.items():
        repo = "34data/140k-real-fake-faces-" + label
        p = hf_hub_download(repo, "data.parquet", repo_type="dataset")
        d = PROBE / gen / label
        d.mkdir(parents=True, exist_ok=True)
        i = 0
        for batch in pq.ParquetFile(p).iter_batches(batch_size=64):
            for r in batch.to_pylist():
                i += 1
                if i <= skip:
                    continue
                (d / f"{i:05d}.jpg").write_bytes(bytes(r["image"]))
                if i - skip >= n:
                    break
            if i - skip >= n:
                break
        print(gen, "done", flush=True)
    fs = HfFileSystem()
    for gen, zname, label, n in (("wiki", "wiki.zip", "real", 600), ("text2img", "text2img.zip", "fake", 300),
                                 ("inpainting", "inpainting.zip", "fake", 300), ("insight", "insight.zip", "fake", 300)):
        d = PROBE / gen / label
        d.mkdir(parents=True, exist_ok=True)
        with fs.open(f"datasets/OpenRL/DeepFakeFace/{zname}", "rb") as f, zipfile.ZipFile(f) as z:
            names = [m for m in z.namelist() if m.lower().endswith((".jpg", ".jpeg", ".png"))]
            names = names[skip: skip + n]
            for j, m in enumerate(names):
                (d / f"{j:05d}{Path(m).suffix}").write_bytes(z.read(m))
        print(gen, "done", flush=True)


if __name__ == "__main__" and "--probe" in sys.argv:
    face_probe_set()
