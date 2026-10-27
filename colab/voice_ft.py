"""Voice spoof-detector fine-tuning with codec augmentation (runs on Colab; the audio helpers are unit-tested locally).

Goal: fix the measured fragility of VOICE.SPOOF.CLS (the same TTS clip scored p=0.44 as WAV and 0.94 after AAC).
Protocol: train on ASVspoof2019 LA by SPEAKER split with random codec/noise augmentation; evaluate baseline vs fine-tuned on
identical audio: held-out ASVspoof speakers, In-the-Wild and garystafford (never trained on), each clean and under codecs.
Only public datasets are used; no real personal data ever goes to Colab.
"""
from __future__ import annotations

import json
import math
import random
import subprocess
from pathlib import Path

import numpy as np

SR = 16000
CROP = 4 * SR  # every model input is exactly 4 s: shorter clips are loop-padded, longer ones cropped


# --------------------------------------------------------------------------------------- basic audio helpers
def resample_to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x.astype(np.float32)
    from scipy.signal import resample_poly
    g = math.gcd(SR, int(sr))
    return resample_poly(x, SR // g, int(sr) // g).astype(np.float32)


def trim_silence(x: np.ndarray, thresh_db: float = -40.0, pad_s: float = 0.1) -> np.ndarray:
    """Cut leading/trailing silence. ASVspoof bona fide and spoof clips differ in silence length, a known shortcut; trimming
    makes the model listen to speech. Falls back to the whole clip if nothing is above the threshold."""
    frame = SR // 100
    n = len(x) // frame
    if n < 3:
        return x
    rms = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-12) + 1e-12)
    idx = np.where(db > thresh_db)[0]
    if idx.size == 0:
        return x
    pad = int(pad_s * SR)
    return x[max(idx[0] * frame - pad, 0): min((idx[-1] + 1) * frame + pad, len(x))]


def loop_pad(x: np.ndarray, n: int = CROP) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    reps = int(math.ceil(n / max(len(x), 1)))
    return np.tile(x, reps)[:n]


def random_crop(x: np.ndarray, rng: random.Random, n: int = CROP) -> np.ndarray:
    if len(x) <= n:
        return loop_pad(x, n)
    s = rng.randint(0, len(x) - n)
    return x[s: s + n]


def normalize(x: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance per utterance: what the wav2vec2 feature extractor does (do_normalize=True)."""
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


def to_int16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


def from_int16(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / 32767.0


# --------------------------------------------------------------------------------------- codecs (ffmpeg round trips)
def _ffmpeg(args: list[str], data: bytes) -> bytes:
    return subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *args], input=data, capture_output=True,
                          timeout=60, check=True).stdout


# name -> function(param) -> ffmpeg encode args (input is raw f32le mono 16 kHz on stdin, output is the encoded stream)
CODECS = {
    "aac": (lambda p: ["-c:a", "aac", "-b:a", f"{p}k", "-f", "adts"], [24, 32, 48, 64, 96]),
    "mp3": (lambda p: ["-c:a", "libmp3lame", "-b:a", f"{p}k", "-f", "mp3"], [16, 24, 32, 48, 64]),
    "opus": (lambda p: ["-c:a", "libopus", "-b:a", f"{p}k", "-application", "voip", "-f", "ogg"], [6, 8, 12, 16, 24]),
    "mulaw": (lambda p: ["-ar", "8000", "-c:a", "pcm_mulaw", "-f", "wav"], [None]),
    "alaw": (lambda p: ["-ar", "8000", "-c:a", "pcm_alaw", "-f", "wav"], [None]),
    "vorbis": (lambda p: ["-c:a", "libvorbis", "-b:a", f"{p}k", "-f", "ogg"], [32, 48, 64]),
    # never used in training: tests generalisation to an unseen codec
    "g722": (lambda p: ["-c:a", "g722", "-f", "wav"], [None]),
    "adpcm_ms": (lambda p: ["-ar", "8000", "-c:a", "adpcm_ms", "-f", "wav"], [None]),
}
TRAIN_CODECS = ["aac", "mp3", "opus", "mulaw", "alaw", "vorbis"]
HELD_OUT_CODECS = ["g722", "adpcm_ms"]


def available_codecs() -> dict[str, bool]:
    """Probe which codecs this ffmpeg build can really round-trip."""
    t = (np.sin(2 * np.pi * 300 * np.arange(SR) / SR) * 0.3).astype(np.float32)
    out = {}
    for name, (enc, params) in CODECS.items():
        try:
            apply_codec(t, name, params[0])
            out[name] = True
        except Exception:
            out[name] = False
    return out


def apply_codec(x: np.ndarray, name: str, param=None) -> np.ndarray:
    """float32 16 kHz mono -> encode -> decode -> float32 16 kHz mono, same length as the input."""
    enc, _ = CODECS[name]
    raw = x.astype("<f4").tobytes()
    coded = _ffmpeg(["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0", *enc(param), "pipe:1"], raw)
    dec = _ffmpeg(["-i", "pipe:0", "-f", "f32le", "-ar", str(SR), "-ac", "1", "pipe:1"], coded)
    y = np.frombuffer(dec, dtype="<f4").copy()
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y[: len(x)]


def add_noise(x: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    p = float(np.mean(x ** 2)) + 1e-12
    noise = np.random.default_rng(rng.randint(0, 2 ** 31)).normal(0, math.sqrt(p / 10 ** (snr_db / 10)), len(x))
    return (x + noise).astype(np.float32)


def augment(x: np.ndarray, rng: random.Random, usable: list[str] | None = None) -> np.ndarray:
    """Random channel degradation for training. ~15% stay clean; otherwise gain, noise and one codec (25%: two chained,
    like a clip re-shared through a messaging app)."""
    usable = usable or TRAIN_CODECS
    if rng.random() < 0.15:
        return x
    if rng.random() < 0.5:
        x = x * 10 ** (rng.uniform(-10, 6) / 20)
    if rng.random() < 0.4:
        x = add_noise(x, rng.uniform(5, 30), rng)
    x = np.clip(x, -1.0, 1.0)
    for _ in range(2 if rng.random() < 0.25 else 1):
        name = rng.choice(usable)
        x = apply_codec(x, name, rng.choice(CODECS[name][1]))
    return x


# eval conditions: fixed, so the baseline and the fine-tuned model see byte-identical audio
EVAL_CONDITIONS = {
    "clean": None,
    "aac64": ("aac", 64),
    "mp3_48": ("mp3", 48),
    "opus12": ("opus", 12),
    "mulaw8k": ("mulaw", None),
    "noise10dB": ("noise", 10),
    "g722_heldout": ("g722", None),          # _heldout = codec family never seen in training
    "adpcm_ms_heldout": ("adpcm_ms", None),  # (names are also used as file names, so no special characters)
}


def degrade(x: np.ndarray, cond: str, seed: int = 0) -> np.ndarray:
    spec = EVAL_CONDITIONS[cond]
    if spec is None:
        return x
    kind, param = spec
    if kind == "noise":
        return add_noise(x, param, random.Random(seed))
    return apply_codec(x, kind, param)


# --------------------------------------------------------------------------------------- metrics
def auc_eer(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import roc_auc_score, roc_curve
    if len(set(y.tolist())) < 2:
        return float("nan"), float("nan")
    fpr, tpr, _ = roc_curve(y, p)
    i = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return float(roc_auc_score(y, p)), float((fpr[i] + 1 - tpr[i]) / 2)


# --------------------------------------------------------------------------------------- linear heads (face, voice, tamper)
def fit(X: np.ndarray, y: np.ndarray, w: np.ndarray, C: float):
    """Weighted, standardised L2 logistic regression on the GPU (LBFGS). Returns (mean, std, coef, intercept).
    Shared by colab/train_faces.py, colab/train_voice_multi.py and colab/tamper.py."""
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


# --------------------------------------------------------------------------------------- packed clip storage
def save_set(path: str | Path, clips: list[np.ndarray], labels: list[int], groups: list[str]) -> None:
    offs = np.cumsum([0] + [len(c) for c in clips]).astype(np.int64)
    np.savez(path, flat=np.concatenate([to_int16(c) for c in clips]), offs=offs, y=np.array(labels, dtype=np.int8),
             g=np.array(groups, dtype=object))


def load_set(path: str | Path):
    z = np.load(path, allow_pickle=True)
    flat, offs = z["flat"], z["offs"]
    clips = [from_int16(flat[offs[i]: offs[i + 1]]) for i in range(len(offs) - 1)]
    return clips, z["y"].astype(int), list(z["g"])


def speaker_split(groups: list[str], seed: int = 0, frac=(0.7, 0.15, 0.15)):
    """Assign whole speakers to train/val/test so no speaker appears in two splits. Returns three index arrays."""
    spk = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(spk)
    a, b = int(frac[0] * len(spk)), int((frac[0] + frac[1]) * len(spk))
    part = {s: 0 if i < a else 1 if i < b else 2 for i, s in enumerate(spk)}
    ids = np.array([part[g] for g in groups])
    return [np.where(ids == k)[0] for k in range(3)]


# --------------------------------------------------------------------------------------- model side (needs torch)
def p_fake_from_logits(logits, fake_index: int):
    import torch
    return torch.softmax(logits.float(), dim=-1)[:, fake_index]


def fake_label_index(id2label: dict) -> int:
    real_names = {"real", "bonafide", "genuine", "human", "humanvoice", "authentic"}
    for i, n in id2label.items():
        if str(n).lower() not in real_names:
            return int(i)
    raise ValueError(f"cannot find the fake label in {id2label}")


def predict(model, X: np.ndarray, device: str = "cuda", batch: int = 32, fake_index: int = 1) -> np.ndarray:
    """X: (N, CROP) float32 raw audio (already clean/degraded). Applies per-utterance normalisation. Returns p(fake)."""
    import torch
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(np.stack([normalize(x) for x in X[i:i + batch]])).to(device)
            out.append(p_fake_from_logits(model(input_values=xb).logits, fake_index).cpu().numpy())
    return np.concatenate(out)
