"""How often does rule R8 (strong single detector: p>=0.9 and quality>=0.7) fire on REAL vs FAKE samples?
The real-sample rate is the false-positive cost of the rule. Run: python -m eval.measure_r8"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from idv.rules import STRONG_P, STRONG_Q  # noqa: E402
from idv.workers import face, voice  # noqa: E402

S = ROOT / "data" / "eval_samples"


def rate(items):
    n = len(items)
    fire = sum(1 for p, q in items if p >= STRONG_P and q >= STRONG_Q)
    conf = sum(1 for p, q in items if p >= STRONG_P)
    return n, fire, conf


def main() -> None:
    print(f"R8 thresholds: p>={STRONG_P}, quality>={STRONG_Q}")
    for s in ("faces_gan", "faces_diffusion"):
        for lab in ("real", "fake"):
            items = [r for f in sorted((S / s / lab).glob("*")) if (r := face.classify_generated(f))]
            n, fire, conf = rate(items)
            print(f"face  {s:16s} {lab:4s} n={n:3d} R8 fires {fire:3d} ({fire / max(n, 1):5.1%})  [p>=0.9 regardless of quality: {conf / max(n, 1):5.1%}]")
    for s in ("audio", "audio_ood"):
        for lab in ("real", "fake"):
            items = []
            for f in sorted((S / s / lab).glob("*")):
                r = voice.analyze_voice(f, want_spans=False)
                if r:
                    items.append((r[0].p_synthetic, r[0].quality))
            n, fire, conf = rate(items)
            print(f"voice {s:16s} {lab:4s} n={n:3d} R8 fires {fire:3d} ({fire / max(n, 1):5.1%})  [p>=0.9 regardless of quality: {conf / max(n, 1):5.1%}]")


if __name__ == "__main__":
    main()
