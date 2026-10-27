"""Per-input quality scores in [0, 1]; they multiply each detector's weight (PDF 6.2)."""
from __future__ import annotations

import numpy as np

MIN_SPEECH_S = 2.0   # PDF 1.5: under 2 s of speech is rejected as insufficient quality (voice worker and upload checks use this)


def image_quality(path_or_array) -> float:
    """Blur (Laplacian variance) and exposure -> q. Returns 0.0 for unreadable input."""
    import cv2

    img = cv2.imread(str(path_or_array)) if not isinstance(path_or_array, np.ndarray) else path_or_array
    if img is None or img.size == 0:
        return 0.0
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharp = min(cv2.Laplacian(g, cv2.CV_64F).var() / 150.0, 1.0)
    mean = float(g.mean())
    exposure = 1.0 - min(abs(mean - 128) / 128.0, 1.0) ** 2
    size = min(min(g.shape) / 400.0, 1.0)
    return float(np.clip(0.5 * sharp + 0.3 * exposure + 0.2 * size, 0.0, 1.0))


def audio_quality(samples: np.ndarray, sr: int, speech_seconds: float) -> float:
    """Speech duration + crude SNR. Under 2 s of speech is rejected (PDF 1.5)."""
    if speech_seconds < MIN_SPEECH_S or samples.size == 0:
        return 0.0
    x = samples.astype(np.float64)
    frame = max(int(0.02 * sr), 1)
    n = len(x) // frame
    if n < 5:
        return 0.3
    e = np.sort((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    noise, sig = e[: max(n // 10, 1)].mean() + 1e-12, e[-max(n // 3, 1):].mean() + 1e-12
    snr_db = 10 * np.log10(sig / noise)
    return float(np.clip(0.5 * min(speech_seconds / 6.0, 1.0) + 0.5 * np.clip(snr_db / 25.0, 0, 1), 0, 1))
