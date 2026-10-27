"""Lazy model registry. Every loader returns None (and records why) if a model cannot be loaded, so a
missing dependency or download makes that modality absent instead of crashing a case.
Model ids can be overridden with environment variables, e.g. IDV_FACE_CLS=org/model."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CALIBRATION_PATH = ROOT / "eval" / "calibration.json"
FACE_PROBE_PATH = ROOT / "eval" / "face_probe.json"
ORIENTATION_PATH = ROOT / "eval" / "orientation_head.json"
VOICE_PROBE_PATH = ROOT / "eval" / "voice_probe.json"

DEFAULTS = {
    "clip": "openai/clip-vit-large-patch14",                       # frozen features for the face probe (MIT)
    "voice_cls": "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification",  # XLS-R-53 300M, Apache-2.0; best OOD of 4 tried
    "speaker": "microsoft/wavlm-base-plus-sv",                     # WavLM x-vector, MIT
    "asr": "base",                                                 # faster-whisper size
    "arcface": "public-data/insightface:models/buffalo_l/w600k_r50.onnx",  # InsightFace ArcFace R50 (non-commercial)
}
REAL_NAMES = {"real", "bonafide", "genuine", "human", "humanvoice", "authentic"}

_cache: dict[str, object] = {}
errors: dict[str, str] = {}


def model_id(key: str) -> str:
    return os.environ.get(f"IDV_{key.upper()}", DEFAULTS[key])


def device() -> str:
    """cuda if available, unless IDV_DEVICE forces cpu/cuda (useful to debug or to leave the GPU free)."""
    import torch
    forced = os.environ.get("IDV_DEVICE", "").strip().lower()
    if forced in ("cpu", "cuda"):
        return "cuda" if forced == "cuda" and torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def use_half() -> bool:
    """fp16 on GPU (halves memory and is faster on tensor cores); fp32 on CPU. IDV_FP32=1 disables it for debugging."""
    return device() == "cuda" and os.environ.get("IDV_FP32", "") != "1"


def on_colab() -> bool:
    import sys
    return "google.colab" in sys.modules or os.path.exists("/content/sample_data") or "COLAB_GPU" in os.environ


def hardware() -> dict:
    """Where are we running and how big is the GPU? Drives batch sizes; also recorded in benchmark reports."""
    info = {"device": device(), "where": "colab" if on_colab() else "local", "gpu": None, "vram_gb": 0.0}
    try:
        import torch
        if device() == "cuda":
            p = torch.cuda.get_device_properties(0)
            info.update(gpu=p.name, vram_gb=round(p.total_memory / 2 ** 30, 1))
    except Exception:
        pass
    return info


# Largest batch that is comfortable per VRAM tier (GiB thresholds, ascending). Measured on a 4 GiB RTX 2050 and a 15 GiB
# T4 (see eval/benchmark_models.py); the CPU row is deliberately tiny. Override any with IDV_BATCH_<TASK>=n.
_BATCH_TIERS = {
    #               cpu  <6 GiB  <12 GiB  >=12 GiB
    "clip":        (2,   8,      24,      64),    # CLIP ViT-L/14 fp16, 224 px crops (face probe features)
    "voice_windows": (1, 4,      16,      48),    # XLS-R 300M fp16, 4 s windows
    "speaker":     (1,   2,      8,       16),    # WavLM-base x-vector
}


def batch_size(task: str) -> int:
    forced = os.environ.get(f"IDV_BATCH_{task.upper()}", "").strip()
    if forced.isdigit() and int(forced) > 0:
        return int(forced)
    cpu, small, mid, big = _BATCH_TIERS[task]
    if device() == "cpu":
        return cpu
    gb = hardware()["vram_gb"]
    return small if gb < 6 else mid if gb < 12 else big


def _load(key: str, fn):
    if key in _cache:
        return _cache[key]
    try:
        _cache[key] = fn()
    except Exception as e:  # missing package, no network, OOM...
        errors[key] = f"{type(e).__name__}: {e}"[:300]
        if is_memory_error(e):
            raise           # transient: not cached, and the caller's step reports it (or retries) instead of silently skipping
        _cache[key] = None
    else:
        errors.pop(key, None)
    return _cache[key]


def forget_failures() -> None:
    """Let the next load retry the models that failed before (e.g. a download during a network outage)."""
    for key in [k for k, v in _cache.items() if v is None]:
        del _cache[key]


def is_memory_error(e: BaseException) -> bool:
    """GPU out of memory (cuBLAS reports it as an execution failure), or Windows refusing to commit more RAM."""
    msg = str(e).lower()
    return isinstance(e, MemoryError) or any(s in msg for s in ("out of memory", "paging file", "cublas_status"))


def is_gpu_error(e: BaseException) -> bool:
    """Out of memory on the GPU. A RAM shortage is not one: moving to the CPU (fp32 weights) would need even more RAM."""
    msg = str(e).lower()
    return "cuda" in msg or "cublas" in msg


def use_cpu() -> None:
    """Last resort after GPU failures: this process runs on the CPU from now on (slower, but every check still runs)."""
    os.environ["IDV_DEVICE"] = "cpu"
    for key in ("clip", "voice_cls", "face_stack", "speaker"):
        _cache.pop(key, None)       # reloaded from the local cache on the CPU when next needed
    errors["device"] = "GPU ran out of memory; switched to CPU for this server process"
    free_gpu_cache()


def free_gpu_cache() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _half_dtype():
    """Load weights straight in fp16 when they will run in fp16: halves the RAM needed while loading."""
    import torch
    return torch.float16 if use_half() else None


def hf_classifier(key: str):
    """(model, processor_or_feature_extractor, real_index_set) for an HF classification checkpoint."""
    def go():
        import torch
        from transformers import (AutoFeatureExtractor, AutoImageProcessor, AutoModelForAudioClassification,
                                 AutoModelForImageClassification)
        mid = model_id(key)
        auto = AutoModelForAudioClassification if key.startswith("voice") else AutoModelForImageClassification
        m = auto.from_pretrained(mid, dtype=_half_dtype()).to(device()).eval()
        if use_half():
            m = m.half()
        fe = (AutoFeatureExtractor if key.startswith("voice") else AutoImageProcessor).from_pretrained(mid)
        real = {int(i) for i, n in m.config.id2label.items() if str(n).lower() in REAL_NAMES}
        if not real:
            raise ValueError(f"cannot identify the 'real' label in {m.config.id2label}")
        return m, fe, real
    return _load(key, go)


def clip_vision():
    """Frozen CLIP ViT-L/14 vision tower (+ its image processor) used as the face-probe feature extractor."""
    def go():
        from transformers import CLIPImageProcessor, CLIPVisionModel
        mid = model_id("clip")
        m = CLIPVisionModel.from_pretrained(mid, dtype=_half_dtype()).to(device()).eval()
        if use_half():
            m = m.half()
        return m, CLIPImageProcessor.from_pretrained(mid)
    return _load("clip", go)


def face_stack():
    """(mtcnn, resnet) from facenet-pytorch: MTCNN detector + landmarks, InceptionResnetV1 (VGGFace2) embeddings."""
    def go():
        from facenet_pytorch import MTCNN, InceptionResnetV1
        d = device()
        return (MTCNN(image_size=160, margin=20, keep_all=False, post_process=True, device=d, select_largest=True),
                InceptionResnetV1(pretrained="vggface2").eval().to(d))
    return _load("face_stack", go)


def arcface():
    """ArcFace R50 (InsightFace buffalo_l) as an ONNX session on the CPU: ~0.2 s per face, no GPU memory needed."""
    def go():
        import onnxruntime as ort
        local = ROOT / "models" / "w600k_r50.onnx"     # placed by a resumable download (slow links); else the HF cache
        if local.exists():
            path = str(local)
        else:
            from huggingface_hub import hf_hub_download
            repo, fname = model_id("arcface").split(":", 1)
            path = hf_hub_download(repo, fname)
        return ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return _load("arcface", go)


def ocr():
    """EasyOCR English reader on the CPU (keeps the small GPU free); models live in ~/.EasyOCR (~94 MB, fetched once if absent)."""
    def go():
        import easyocr
        return easyocr.Reader(["en"], gpu=False, verbose=False)
    return _load("ocr", go)


def whisper():
    def go():
        from faster_whisper import WhisperModel
        # GPU on Linux (Colab ships the CUDA libraries CTranslate2 needs); CPU int8 on Windows, where CUDA needs extra
        # cuBLAS/cuDNN DLLs. IDV_ASR_DEVICE=cpu|cuda overrides.
        want = os.environ.get("IDV_ASR_DEVICE", "").lower() or ("cuda" if device() == "cuda" and os.name != "nt" else "cpu")
        return WhisperModel(model_id("asr"), device=want, compute_type="float16" if want == "cuda" else "int8")
    return _load("whisper", go)


def speaker_model():
    def go():
        from transformers import AutoFeatureExtractor, WavLMForXVector
        mid = model_id("speaker")
        return WavLMForXVector.from_pretrained(mid).to(device()).eval(), AutoFeatureExtractor.from_pretrained(mid)
    return _load("speaker", go)


def calibration(key: str) -> tuple[float, float] | None:
    """Platt parameters (a, b) so p_cal = sigmoid(a*logit(p_raw)+b), fitted by `python -m eval.eval_detectors --calibrate`."""
    try:
        d = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))[key]
        if d.get("model") == model_id(key):
            return float(d["a"]), float(d["b"])
    except Exception:
        pass
    return None
