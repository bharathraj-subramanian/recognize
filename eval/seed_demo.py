"""Seed the six PDF 6.7 demo scenarios into the SQLite store using SIMULATED model outputs
(embeddings, detector probabilities). Documents are the ICAO 9303 public specimen MRZ (Utopia),
never a replica of a real government ID. Run: python -m eval.seed_demo"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from idv import store  # noqa: E402
from idv.fusion import llr_from_p  # noqa: E402
from idv.pipeline import run_case  # noqa: E402
from idv.schema import Check, Span  # noqa: E402

SPECIMEN_MRZ = ["P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
                "L898902C36UTO7408122F1204159ZE184226B<<<<<10"]
TAMPERED_MRZ = [SPECIMEN_MRZ[0], SPECIMEN_MRZ[1][:13] + "8" + SPECIMEN_MRZ[1][14:]]
rng = np.random.default_rng(7)


def emb(seed):
    return np.random.default_rng(seed).normal(size=512)


def art(cid, mod, p, q=0.85, spans=None):
    return Check(check_id=cid, modality=mod, kind="artifact", p_synthetic=p, quality=q,
                 llr_contribution=llr_from_p(p), spans=spans or [], model_version="simulated@demo")


def main() -> None:
    con = store.connect()
    alice = emb(1)
    digits = "481902"
    ok_say = "four eight one nine oh two"
    cases = [
        ("1 genuine", dict(claimed={"name": "Anna Eriksson", "doc_number": "L898902C3"}, mrz_lines=SPECIMEN_MRZ,
                           challenge_digits=digits, transcript=ok_say, doc_embedding=alice,
                           selfie_embedding=alice + rng.normal(scale=0.4, size=512),
                           extra_checks=[art("FACE.IMG.GENERATED", "face", 0.05), art("VOICE.SPOOF.CLS", "voice", 0.04)])),
        ("2 AI selfie + genuine doc", dict(claimed={"name": "Bo Lind", "doc_number": "B1"}, mrz_lines=SPECIMEN_MRZ,
                                           challenge_digits=digits, transcript=ok_say, doc_embedding=emb(2),
                                           selfie_embedding=emb(3),
                                           extra_checks=[art("FACE.IMG.GENERATED", "face", 0.96)])),
        ("3 cloned voice", dict(claimed={"name": "Cy Rao", "doc_number": "C1"}, mrz_lines=SPECIMEN_MRZ,
                                challenge_digits=digits, transcript=ok_say, doc_embedding=emb(4),
                                selfie_embedding=emb(4) + rng.normal(scale=0.3, size=512),
                                extra_checks=[art("FACE.IMG.GENERATED", "face", 0.1),
                                              art("VOICE.SPOOF.CLS", "voice", 0.94, spans=[Span(start_s=1.6, end_s=3.2, score=0.97)])])),
        ("4 portrait-swapped doc", dict(claimed={"name": "Di Wu", "doc_number": "D1"}, mrz_lines=TAMPERED_MRZ,
                                        doc_embedding=emb(5), selfie_embedding=emb(6),
                                        extra_checks=[art("DOC.TAMPER.MAP", "document", 0.91),
                                                      art("FACE.IMG.GENERATED", "face", 0.1)])),
        ("5 replayed genuine video", dict(claimed={"name": "Ed Fox", "doc_number": "E1"}, mrz_lines=SPECIMEN_MRZ,
                                          challenge_digits="739150", transcript=ok_say, doc_embedding=emb(8),
                                          selfie_embedding=emb(8) + rng.normal(scale=0.3, size=512),
                                          extra_checks=[art("FACE.VIDEO.TEMPORAL", "face_video", 0.06)])),
        ("6 synthetic identity (reused face)", dict(claimed={"name": "Fay Gil", "doc_number": "F9"}, mrz_lines=SPECIMEN_MRZ,
                                                    challenge_digits=digits, transcript=ok_say, doc_embedding=alice,
                                                    selfie_embedding=alice + rng.normal(scale=0.4, size=512),
                                                    extra_checks=[art("FACE.IMG.GENERATED", "face", 0.07)])),
    ]
    for label, kw in cases:
        c = run_case(con=con, **kw)
        print(f"{label:38s} case={c.case_id} risk={c.risk} band={c.band} rules={c.rules_fired}")


if __name__ == "__main__":
    main()
