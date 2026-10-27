"""Voice worker: audio loading, Silero VAD, windowed spoof classifier, Whisper digit transcript, speaker embedding.

Honest scope: the PDF recommends an XLS-R/WavLM + AASIST model fine-tuned on ASVspoof 5 with codec augmentation.
VOICE.SPOOF.CLS uses a public pretrained wav2vec2 classifier (see idv/models.py). Alone it is brittle to codecs and
noise (measured: 41-51% accuracy at 10 dB noise on two test sets), so when eval/voice_probe.json exists a linear probe
on its frozen layer-6 features (trained by colab/train_voice_multi.py on clean, noisy and codec-degraded copies of 6 public datasets) replaces its
output: 77% mean accuracy over 8 conditions on a dataset it never saw (ASVspoof5), see eval/reports/voice_multi_metrics.txt.
Treat it as one input to fusion.
"""
from __future__ import annotations

import functools
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .. import models
from ..fusion import llr_from_p
from ..quality import MIN_SPEECH_S, audio_quality
from ..schema import Check, Span

SR = 16000
WIN_S, HOP_S = 4.0, 2.0


def load_audio(path: str | Path) -> np.ndarray | None:
    """Mono float32 at 16 kHz. soundfile first; ffmpeg for webm/mp3/m4a and other containers."""
    import soundfile as sf
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = data.mean(axis=1)
    except Exception:
        try:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "a.wav"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-ac", "1", "-ar", str(SR), str(out)],
                               check=True, capture_output=True, timeout=120)
                data, sr = sf.read(str(out), dtype="float32", always_2d=True)
                x = data.mean(axis=1)
        except Exception:
            return None
    if x.size == 0:
        return None
    if sr != SR:
        import torch
        import torchaudio.functional as AF
        x = AF.resample(torch.from_numpy(x), sr, SR).numpy()
    return x.astype(np.float32)


@functools.lru_cache(maxsize=1)
def _vad():
    """Silero VAD, loaded once per process (it is called several times per case). A failed load is not cached."""
    from silero_vad import load_silero_vad
    return load_silero_vad()


def speech_segments(x: np.ndarray) -> list[tuple[float, float]]:
    """Speech spans in seconds. Silero VAD; falls back to a crude energy gate if it cannot load."""
    try:
        import torch
        from silero_vad import get_speech_timestamps
        ts = get_speech_timestamps(torch.from_numpy(x), _vad(), sampling_rate=SR, return_seconds=True)
        return [(t["start"], t["end"]) for t in ts]
    except Exception:
        frame = SR // 50
        n = len(x) // frame
        e = (x[: n * frame].reshape(n, frame) ** 2).mean(axis=1)
        on = e > max(np.median(e) * 3, 1e-6)
        segs, start = [], None
        for i, v in enumerate(on):
            if v and start is None:
                start = i
            if not v and start is not None:
                segs.append((start * 0.02, i * 0.02)); start = None
        if start is not None:
            segs.append((start * 0.02, n * 0.02))
        return segs


def _speech_fraction(segs, a: float, b: float) -> float:
    ov = sum(max(0.0, min(b, e) - max(a, s)) for s, e in segs)
    return ov / max(b - a, 1e-6)


def _windows(duration: float) -> list[tuple[float, float]]:
    if duration <= WIN_S:
        return [(0.0, duration)]
    starts = np.arange(0.0, duration - WIN_S + 1e-6, HOP_S)
    wins = [(float(s), float(s + WIN_S)) for s in starts]
    if wins[-1][1] < duration - 0.5:
        wins.append((duration - WIN_S, duration))
    return wins


_probe: dict | None = None


def load_probe() -> dict | None:
    """Linear probe on the classifier's frozen hidden states, from colab/train_voice_multi.py. Absent (or trained on another
    checkpoint's features) => the plain classifier output is used instead."""
    global _probe
    if _probe is None:
        try:
            _probe = json.loads(models.VOICE_PROBE_PATH.read_text(encoding="utf-8"))
        except Exception:
            _probe = {}
        if _probe.get("model") != models.model_id("voice_cls"):
            _probe = {}
        elif "layer" not in _probe and _probe.get("layers"):   # v2 heads (colab/train_voice_multi.py) name the layer list
            _probe["layer"] = _probe["layers"][0]
    return _probe or None


def _probe_p(out, probe: dict, real_idx: set[int]) -> list[float]:
    """p(fake) per row from a model output run with hidden states: mean-pooled layer + (fake - real) logit margin."""
    import torch
    lg = out.logits.float()
    real = sorted(real_idx)[0]
    fake = next(i for i in range(lg.shape[1]) if i not in real_idx)
    feat = torch.cat([out.hidden_states[probe["layer"]].float().mean(1), (lg[:, fake] - lg[:, real]).unsqueeze(1)], 1)
    z = ((feat.cpu().numpy() - np.array(probe["mean"])) / np.array(probe["std"])) @ np.array(probe["coef"]) + probe["intercept"]
    return (1 / (1 + np.exp(-z))).tolist()


def _classify_windows(x: np.ndarray, wins: list[tuple[float, float]]) -> list[float]:
    import torch
    loaded = models.hf_classifier("voice_cls")
    if loaded is None:
        return []
    model, fe, real_idx = loaded
    probe = load_probe()
    segs = [x[int(a * SR): int(b * SR)] for a, b in wins]
    if probe:   # the probe was trained on exactly 4 s inputs, shorter ones loop-padded
        segs = [np.resize(s, int(WIN_S * SR)) if len(s) < int(WIN_S * SR) else s for s in segs]
    # Batch windows of identical length only: no padding is ever added, so every window is normalised and scored
    # exactly as it would be alone. Batch size follows the GPU (4 on a 4 GiB laptop GPU, 48 on a Colab T4).
    by_len: dict[int, list[int]] = {}
    for i, s in enumerate(segs):
        by_len.setdefault(len(s), []).append(i)
    ps = [0.0] * len(segs)
    bs = models.batch_size("voice_windows")
    for idxs in by_len.values():
        for k in range(0, len(idxs), bs):
            chunk = idxs[k:k + bs]
            inputs = fe([segs[i] for i in chunk], sampling_rate=SR, return_tensors="pt", padding=False)
            inputs = {n: t.to(models.device()) for n, t in inputs.items()}
            if models.use_half():
                inputs = {n: (t.half() if t.dtype == torch.float32 else t) for n, t in inputs.items()}
            with torch.no_grad():
                out = model(**inputs, output_hidden_states=bool(probe))
                if probe:
                    fake = _probe_p(out, probe, real_idx)
                else:
                    fake = (1.0 - torch.softmax(out.logits.float(), dim=-1)[:, sorted(real_idx)].sum(dim=1)).cpu().tolist()
            for i, v in zip(chunk, fake):
                ps[i] = float(v)
    return ps


def _calibrate(p: float) -> float:
    cal = models.calibration("voice_cls")
    if cal is None:
        return p
    a, b = cal
    pc = min(max(p, 1e-4), 1 - 1e-4)
    return 1 / (1 + math.exp(-(a * math.log(pc / (1 - pc)) + b)))


def merge_spans(wins, ps, threshold: float = 0.5) -> list[Span]:
    spans: list[Span] = []
    for (a, b), p in zip(wins, ps):
        if p < threshold:
            continue
        if spans and a <= spans[-1].end_s:
            spans[-1] = Span(start_s=spans[-1].start_s, end_s=b, score=max(spans[-1].score, p))
        else:
            spans.append(Span(start_s=a, end_s=b, score=p))
    return spans


def analyze_voice(path: str | Path, want_spans: bool = True, x: np.ndarray | None = None) -> list[Check]:
    """VOICE.SPOOF.CLS check, or [] if the audio is unusable (corrupt, <2 s speech, no model)."""
    x = load_audio(path) if x is None else x
    if x is None:
        return []
    segs = speech_segments(x)
    speech_s = sum(e - s for s, e in segs)
    if speech_s < MIN_SPEECH_S:
        return []
    wins = [w for w in _windows(len(x) / SR) if _speech_fraction(segs, *w) >= 0.5] or _windows(len(x) / SR)
    ps = _classify_windows(x, wins)
    if not ps:
        return []
    # speech-fraction-weighted mean in logit space: windows with more speech count more, one outlier cannot dominate
    w = np.array([_speech_fraction(segs, *win) for win in wins]) + 1e-3
    lg = np.log(np.clip(ps, 1e-4, 1 - 1e-4) / (1 - np.clip(ps, 1e-4, 1 - 1e-4)))
    raw = float(1 / (1 + np.exp(-(lg * w).sum() / w.sum())))
    probe = load_probe()
    p = raw if probe else _calibrate(raw)   # the old Platt fit belongs to the plain classifier's output, not the probe's
    q = audio_quality(x, SR, speech_s)
    version = (f"+probe@{probe.get('version', '?')}" if probe else "+platt" if models.calibration("voice_cls") else "")
    return [Check(check_id="VOICE.SPOOF.CLS", modality="voice", kind="artifact", p_synthetic=p, quality=q,
                  llr_contribution=llr_from_p(p),
                  spans=merge_spans(wins, ps) if want_spans else [],
                  model_version=models.model_id("voice_cls") + version,
                  detail={"speech_s": round(speech_s, 2), "windows": len(wins), "p_raw": raw,
                          "p_windows": [round(v, 3) for v in ps]})]


# ---------------------------------------------------------------- ASR + speaker
def transcribe(path: str | Path, x: np.ndarray | None = None) -> tuple[str, float] | None:
    """(text, confidence in 0..1) via faster-whisper on CPU, or None if unavailable. Prompted for digits."""
    wm = models.whisper()
    x = load_audio(path) if x is None else x
    if wm is None or x is None:
        return None
    segs, _ = wm.transcribe(x, beam_size=5, language=None, vad_filter=True,
                            initial_prompt="The speaker reads a six digit number: ")
    segs = list(segs)
    if not segs:
        return "", 0.0
    text = " ".join(s.text.strip() for s in segs)
    conf = float(np.exp(np.mean([s.avg_logprob for s in segs])))
    return text, float(np.clip(conf, 0.0, 1.0))


def speaker_embedding(path: str | Path, x: np.ndarray | None = None) -> np.ndarray | None:
    """L2-normalised WavLM x-vector (MIT licence) for voice duplicate search, or None."""
    import torch
    loaded = models.speaker_model()
    x = load_audio(path) if x is None else x
    if loaded is None or x is None:
        return None
    model, fe = loaded
    seg = x[: SR * 20]  # cap at 20 s
    inputs = fe(seg, sampling_rate=SR, return_tensors="pt", padding=True).to(models.device())
    with torch.no_grad():
        e = model(**inputs).embeddings[0].float().cpu().numpy()
    return e / (np.linalg.norm(e) or 1.0)
