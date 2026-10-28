"""Metadata worker (PDF 4.1 / Phase 1 step 5). Rules output signed LLRs; presence of an AI
declaration is near-conclusive, absence of EXIF is ~neutral (screenshots/messengers strip it)."""
from __future__ import annotations

import re
from pathlib import Path

from ..schema import Check

AI_SOURCE_TYPES = (b"trainedalgorithmicmedia", b"compositewithtrainedalgorithmicmedia", b"algorithmicmedia")
GENERATOR_WORDS = ("stable diffusion", "midjourney", "dall-e", "dall·e", "firefly", "comfyui", "automatic1111",
                   "imagen", "gemini", "flux", "sdxl")
PNG_PARAM_KEYS = ("parameters", "prompt", "workflow", "sd-metadata", "invokeai")
# Who signed the AI declaration, as named in the C2PA manifest (ChatGPT downloads carry "OpenAI" and "ChatGPT")
C2PA_MAKERS = ((b"openai", "OpenAI ChatGPT"), (b"adobe firefly", "Adobe Firefly"), (b"midjourney", "Midjourney"))


def maker(low: bytes) -> str:
    return next((name for key, name in C2PA_MAKERS if key in low), "")


def _png_text(path: Path) -> dict[str, str]:
    from PIL import Image

    try:
        with Image.open(path) as im:
            return {str(k): str(v) for k, v in (im.info or {}).items() if isinstance(v, (str, bytes))}
    except Exception:
        return {}


def _exif(path: Path) -> dict[int, object]:
    from PIL import Image

    try:
        with Image.open(path) as im:
            return dict(im.getexif() or {})
    except Exception:
        return {}


def metadata_bytes(raw: bytes) -> bytes:
    """The file without its compressed pixels: JPEG segments before the start of scan, PNG chunks other than image data.
    Short words like 'flux' turn up by chance in compressed pixels (in 2% of 4 MB files, measured), so they are not searched."""
    out = []
    if raw[:2] == b"\xff\xd8":                        # JPEG: marker (2 bytes) + length (2 bytes, includes itself) + data
        i = 2
        while i + 4 <= len(raw) and raw[i] == 0xFF and raw[i + 1] != 0xDA:   # 0xDA = start of scan: pixels follow
            n = int.from_bytes(raw[i + 2:i + 4], "big")
            out.append(raw[i + 4:i + 2 + n])
            i += 2 + n
        return b"".join(out)
    if raw[:8] == b"\x89PNG\r\n\x1a\n":               # PNG: length (4) + type (4) + data + CRC (4)
        i = 8
        while i + 8 <= len(raw):
            n = int.from_bytes(raw[i:i + 4], "big")
            if raw[i + 4:i + 8] not in (b"IDAT", b"fdAT"):
                out.append(raw[i + 8:i + 8 + n])
            i += 12 + n
        return b"".join(out)
    return raw


def declared_ai(path: Path) -> list[str]:
    """Return human-readable reasons the file declares AI generation (empty if none)."""
    reasons: list[str] = []
    low = metadata_bytes(path.read_bytes()).lower()
    if any(t in low for t in AI_SOURCE_TYPES):
        reasons.append("IPTC/XMP DigitalSourceType declares AI-generated media")
    if b"c2pa" in low or b"jumb" in low:
        if any(w.encode() in low for w in GENERATOR_WORDS) or b"trainedalgorithmicmedia" in low:
            by = maker(low)
            reasons.append(f"C2PA manifest with an AI-generation assertion{f' from {by}' if by else ''} (unvalidated heuristic)")
    for k, v in _png_text(path).items():
        if k.lower() in PNG_PARAM_KEYS and re.search(r"steps:|sampler|cfg scale|\"class_type\"|seed", str(v), re.I):
            reasons.append(f"PNG text chunk '{k}' carries generator parameters")
    exif = _exif(path)
    software = str(exif.get(0x0131, "")).lower()
    if any(w in software for w in GENERATOR_WORDS):
        reasons.append(f"EXIF Software tag names a generator ({software[:40]})")
    return reasons


def analyze_metadata(path: str | Path, session_time: float | None = None) -> list[Check]:
    p = Path(path)
    checks: list[Check] = []
    reasons = declared_ai(p)
    if reasons:
        checks.append(Check(check_id="META.PROVENANCE.AI", modality="metadata", kind="consistency",
                            passed=False, llr_contribution=6.0, quality=1.0,
                            observed="; ".join(reasons), model_version="meta-rules@1",
                            detail={"reasons": reasons, "maker": maker(metadata_bytes(p.read_bytes()).lower())}))
    else:
        checks.append(Check(check_id="META.PROVENANCE.AI", modality="metadata", kind="consistency",
                            passed=True, llr_contribution=0.0, quality=1.0,
                            observed="no declared AI provenance", model_version="meta-rules@1"))

    exif = _exif(p)
    camera = bool(exif.get(0x010F) or exif.get(0x0110))
    has_dt = bool(exif.get(0x9003) or exif.get(0x0132))
    if not exif:
        llr, note = 0.0, "no EXIF (neutral: screenshots and messengers strip it)"
    elif camera and has_dt:
        llr, note = -0.6, "camera make/model and capture time present"
    elif camera and not has_dt:
        llr, note = 0.4, "camera make/model without a capture time"
    else:
        llr, note = 0.0, "partial EXIF"
    checks.append(Check(check_id="META.EXIF.COHERENCE", modality="metadata", kind="consistency",
                        passed=llr <= 0, llr_contribution=llr, quality=1.0, observed=note,
                        model_version="meta-rules@1"))
    return checks
