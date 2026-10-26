"""Benchmark every model on the current machine: load time, peak GPU memory and throughput at the batch size the
hardware layer picks. Run the same script on the laptop and on Colab to compare.
Run: python -m eval.benchmark_models   -> eval/reports/benchmark_<where>_<gpu>.json
Inputs are synthetic (random images and noise), so no personal or dataset media is involved."""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from idv import models  # noqa: E402


def _cuda():
    import torch
    return torch.cuda if models.device() == "cuda" else None


def measure(name: str, load, run, n_items: int) -> dict:
    cuda = _cuda()
    base = 0
    if cuda:
        cuda.empty_cache()
        cuda.reset_peak_memory_stats()
        base = cuda.memory_allocated()   # earlier models stay loaded; report only this model's own footprint
    t0 = time.perf_counter()
    loaded = load()
    load_s = time.perf_counter() - t0
    if loaded is None:
        return {"model": name, "ok": False, "error": models.errors.get(name, "failed to load")}
    try:
        run()                                   # warm-up (kernels, cudnn autotune)
        if cuda:
            cuda.synchronize()
        t1 = time.perf_counter()
        run()
        if cuda:
            cuda.synchronize()
        dt = time.perf_counter() - t1
    except Exception as e:                      # OOM or anything else: record it instead of crashing the report
        return {"model": name, "ok": False, "load_s": round(load_s, 1), "error": f"{type(e).__name__}: {e}"[:200]}
    out = {"model": name, "ok": True, "load_s": round(load_s, 1), "items": n_items,
           "items_per_s": round(n_items / dt, 2), "seconds": round(dt, 2)}
    if cuda:
        out["peak_vram_gb"] = round((cuda.max_memory_allocated() - base) / 2 ** 30, 2)
    return out


def main() -> None:
    from PIL import Image

    from idv.workers import face, voice
    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)) for _ in range(64)]
    photos = [Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)) for _ in range(8)]
    audio = (rng.normal(0, 0.1, 30 * voice.SR)).astype(np.float32)   # 30 s of noise -> 14 windows
    wins = voice._windows(len(audio) / voice.SR)

    def mtcnn_run():
        mtcnn, _ = models.face_stack()
        for p in photos:
            mtcnn.detect(p)

    hw = models.hardware()
    results = {
        "hardware": hw, "python": platform.python_version(), "os": platform.platform(),
        "batch_sizes": {t: models.batch_size(t) for t in ("clip", "voice_windows", "speaker")},
        "half_precision": models.use_half(),
        "models": [
            measure("clip", models.clip_vision, lambda: face.clip_features(imgs), len(imgs)),
            measure("voice_cls", lambda: models.hf_classifier("voice_cls"),
                    lambda: voice._classify_windows(audio, wins), len(wins)),
            measure("face_stack", models.face_stack, mtcnn_run, len(photos)),
            measure("speaker", models.speaker_model, lambda: voice.speaker_embedding(None, x=audio[: 10 * voice.SR]), 1),
            measure("whisper", models.whisper, lambda: voice.transcribe(None, x=audio[: 10 * voice.SR]), 1),
        ],
    }
    try:
        import torch
        import transformers
        results["torch"], results["transformers"] = torch.__version__, transformers.__version__
    except Exception:
        pass
    tag = f"{hw['where']}_{(hw['gpu'] or 'cpu').replace(' ', '_')}"
    out = ROOT / "eval" / "reports" / f"benchmark_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
