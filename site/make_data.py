"""Build the website's data from the project itself: measured results in eval/reports, trained heads in eval/*.json and the
thresholds as the code defines them, so the site cannot drift from the system it describes.
Run from site/:  npm run data   (uses the project's .venv). Writes src/data/*.json."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "src" / "data"
sys.path.insert(0, str(ROOT))

from idv import fusion, models, quality, rules, session, uploads, validation  # noqa: E402
from idv.explain import TEMPLATES  # noqa: E402
from idv.workers import consistency, face, idcard, metadata, voice  # noqa: E402

R = ROOT / "eval" / "reports"
OUT.mkdir(parents=True, exist_ok=True)


def save(name, rows):
    (OUT / f"{name}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{name}: {len(rows)}")


# ---------------------------------------------------------------- thresholds and settings, read from the code
fz = json.loads((ROOT / "eval" / "fuser.json").read_text())
fprobe = json.loads((ROOT / "eval" / "face_probe.json").read_text())
vprobe = json.loads((ROOT / "eval" / "voice_probe.json").read_text())
lim = {k: {"types": sorted(e.lstrip(".") for e in v[0]), "mb": v[1] // uploads.MB, "seconds": v[2]} for k, v in uploads.LIMITS.items()}
save("params", {
    "limits": lim,
    "challenge": {"digits": 6, "directions": list(session.DIRECTIONS), "live_seconds": session.EXPIRY_S, "upload_window_s": uploads.CHALLENGE_WINDOW_S,
                  "min_asr_conf": consistency.MIN_ASR_CONF},
    "validation": {"min_side_px": validation.MIN_SIDE_PX, "min_video_side_px": validation.MIN_VIDEO_SIDE_PX,
                   "min_face_height": validation.MIN_FACE_REL_SIZE, "sharpness_warn": validation.SHARPNESS_WARN,
                   "dark": validation.DARK, "bright": validation.BRIGHT, "video_frames": validation.VIDEO_FRAMES,
                   "min_face_frames": validation.MIN_FACE_FRAME_FRACTION, "min_speech_s": quality.MIN_SPEECH_S},
    "face": {"max_side": face.MAX_SIDE, "turns": list(face.TURNS), "upright_p": face.UPRIGHT_P, "crop_margin": 0.35,
             "probe_layers": fprobe["layers"], "probe_crop_cap": fprobe.get("crop_cap", 160), "probe_sources": len(fprobe["sources"]),
             "video_frames": 16, "match": consistency.FACE_THRESHOLDS["face_arcface"][0],
             "duplicate": consistency.FACE_THRESHOLDS["face_arcface"][1],
             "fallback_match": consistency.FACE_THRESHOLDS["face"][0], "fallback_duplicate": consistency.FACE_THRESHOLDS["face"][1]},
    "voice": {"rate": voice.SR, "window_s": voice.WIN_S, "hop_s": voice.HOP_S, "min_speech_s": voice.MIN_SPEECH_S,
              "probe_layer": vprobe["layers"][0], "probe_sources": len(vprobe["sources"]),
              "duplicate": consistency.VOICE_DUPLICATE_THRESHOLD, "speaker_cap_s": 20},
    "document": {"min_ocr_conf": idcard.MIN_OCR_CONF, "name_line_min": idcard.NAME_LINE_MIN, "name_match": 0.8,
                 "uidai_certs": len(list(idcard.CERT_DIR.glob("*.cer")))},
    "metadata": {"generator_words": list(metadata.GENERATOR_WORDS), "c2pa_makers": [n for _, n in metadata.C2PA_MAKERS]},
    "fusion": {"clip": fusion.CLIP_C, "min_quality": fusion.MIN_QUALITY, "min_modalities": fusion.MIN_MODALITIES,
               "min_evidence": fusion.MIN_EVIDENCE, "bands": [b[0] for b in fusion.BANDS], "slots": len(fz["slots"]),
               "strong_p": rules.STRONG_P, "strong_q": rules.STRONG_Q},
    "models": dict(models.DEFAULTS),
})

# ---------------------------------------------------------------- measured results
rows = []
for version, f in (("Current", "orientation_metrics.txt"), ("First version", "orientation_metrics_v1_quarter_turns.txt")):
    for a, acc in re.findall(r"angle\s+(-?\d+): ([\d.]+)", (R / f).read_text()):
        rows.append({"version": version, "angle": int(a), "accuracy": float(acc)})
save("orientation", rows)

names = {"asv19": "ASVspoof 2019", "asv21": "ASVspoof 2021 DF", "brspeech": "BRSpeech (Portuguese)", "gary": "garystafford",
         "itw": "In-the-Wild", "asv5": "ASVspoof 5 (sealed)"}
conds = {"clean": "Clean", "aac64": "AAC 64k", "mp3_48": "MP3 48k", "opus12": "Opus 12k", "mulaw8k": "mu-law 8k",
         "noise10dB": "Noise 10 dB", "g722_heldout": "G.722 (unseen)", "adpcm_ms_heldout": "ADPCM (unseen)"}
rows = []
for ds, sealed, cond, acc, auc, base in re.findall(
        r"^(\w+)\s+(\(SEALED\))?\s*(clean|aac64|mp3_48|opus12|mulaw8k|noise10dB|g722_heldout|adpcm_ms_heldout)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
        (R / "voice_multi_metrics.txt").read_text(), re.M):
    rows.append({"dataset": names[ds], "condition": conds[cond], "probe_accuracy": float(acc), "probe_auc": float(auc),
                 "original_accuracy": float(base), "sealed": bool(sealed)})
save("voice", rows)

t = (R / "tamper_metrics.txt").read_text()
rows = [{"test": f"Held-out {s}", "auc": float(a)} for s, a in re.findall(r"held-out (\S+)\s*: AUC ([\d.]+)", t)]
rows.append({"test": "Sealed: Flux.1 edits", "auc": float(re.search(r"SEALED .*?AUC ([\d.]+)", t)[1])})
m = re.search(r"DOCUMENT .*?AUC ([\d.]+) acc ([\d.]+) \(forged caught ([\d.]+), real flagged ([\d.]+)\)", t)
rows.append({"test": "ID documents (never trained on)", "auc": float(m[1]), "real_flagged": float(m[4])})
save("tamper", rows)

n = len(fz["slots"])
save("fuser_weights", [{"check": s, "risky": round(fz["weights"][i], 3), "reassuring": round(fz["weights"][n + i], 3)}
                       for i, s in enumerate(fz["slots"])])
save("fuser_metrics", dict((k, float(v)) for k, v in re.findall(r"(\w[\w@%]*)=([\d.]+)", (R / "fuser_metrics.txt").read_text())))

b = json.loads((R / "benchmark_local_NVIDIA_GeForce_RTX_2050.json").read_text())
label = {"clip": "CLIP ViT-L/14", "voice_cls": "XLS-R voice classifier", "face_stack": "MTCNN face detector",
         "speaker": "WavLM speaker embedding", "whisper": "Whisper base (CPU)"}
unit = {"clip": "face crops", "voice_cls": "4 s windows", "face_stack": "photos", "speaker": "10 s clips", "whisper": "10 s clips"}
save("benchmark", [{"model": label[x["model"]], "per_second": x["items_per_s"], "unit": unit[x["model"]], "load_s": x["load_s"],
                    "gpu_gb": x.get("peak_vram_gb", 0.0)} for x in b["models"]])

when = {"R1": "A typed MRZ fails its check digits, or the Aadhaar QR signature is invalid",
        "R2": "The file declares itself AI-made (IPTC, C2PA, generator tags)",
        "R3": "The spoken digits or the head turn do not answer the challenge",
        "R4": "A good selfie is not the person on the ID or in the signed Aadhaar photo",
        "R5": "The same face or voice is already on file under another identity",
        "R6": "The claimed name contradicts the card or the signed QR name",
        "R7": "The document has expired",
        "R8": "One detector is very sure on good input",
        "R9": "A number read from the photo breaks its check digit or format"}
save("rules", [{"rule": r.rule_id, "name": r.name, "floor": r.floor, "policy": r.policy, "when": when[r.rule_id]} for r in rules.RULES.values()])
save("checks", [{"check": c, "rule": rules.CHECK_TO_RULE.get(c, "")} for c in TEMPLATES])

# ---------------------------------------------------------------- results recorded in PROGRESS.md and README.md
save("face_probe", [
    {"test": "Sealed: DALL-E 2 vs IMDB", "auc": 0.965, "accuracy": 0.908, "caught": 0.90, "real_flagged": 0.08},
    {"test": "Sealed, degraded copies", "auc": 0.967, "accuracy": 0.899},
    {"test": "Local labelled samples", "auc": 0.995, "accuracy": 0.902, "caught": 0.80, "real_flagged": 0.0},
    {"test": "Previous head, local samples", "auc": 0.976, "accuracy": 0.728, "caught": 0.99, "real_flagged": 0.54},
    {"test": "Held-out StyleGAN1 family", "auc": 0.40},
    {"test": "GPT-image-2 retrain (not shipped)", "auc": 0.900, "accuracy": 0.817, "caught": 0.76, "real_flagged": 0.13},
])
save("face_match", {"threshold": 0.25, "impostor_1e3": 0.191, "impostor_1e4": 0.221, "impostor_pairs": 12403,
                    "genuine_low": 0.30, "genuine_high": 0.59, "arcface_right": 20, "facenet_right": 16, "pairs": 20})

# ---------------------------------------------------------------- the team's own files, scored 27 Oct 2026 (people anonymised)
save("chatgpt", [
    {"image": "ChatGPT portrait of Person B, downloaded", "label": "kept", "p": 0.38, "face": "matches Person B (0.94)",
     "result": "Reject, R2: signed as made with OpenAI ChatGPT", "caught_by": "provenance"},
    {"image": "ChatGPT image of Person C, downloaded", "label": "kept", "p": 0.47, "face": "matches the college ID (0.36)",
     "result": "Reject, R2: signed as made with OpenAI ChatGPT", "caught_by": "provenance"},
    {"image": "AI portrait, re-saved as JPEG", "label": "stripped", "p": 0.43, "face": "not the ID holder (0.04)",
     "result": "Reject, R4: face does not match the ID", "caught_by": "face match"},
    {"image": "AI styled photo, sent on WhatsApp", "label": "stripped", "p": 0.39, "face": "not the ID holder (0.08)",
     "result": "Reject, R4: face does not match the ID", "caught_by": "face match"},
    {"image": "AI cafe photo, re-saved as JPEG", "label": "stripped", "p": 0.37, "face": "too small to judge (quality 0.37)",
     "result": "Insufficient evidence: asks for a better selfie", "caught_by": "abstention"},
])
save("sample_run", [
    {"case": "Person A: webcam selfie, Aadhaar, voice memo", "band": "approve", "risk": 13, "rules": "", "verdict": "correct", "note": "Face 0.53. Voice real (p 0.00)."},
    {"case": "Person A: old photo, college ID photographed sideways", "band": "approve", "risk": 17, "rules": "", "verdict": "correct", "note": "Face 0.60 across a sideways card."},
    {"case": "Person B: ChatGPT portrait, driving licence", "band": "reject_recommended", "risk": 100, "rules": "R2", "verdict": "correct", "note": "Signed as made with OpenAI ChatGPT. Pixel detector alone: p 0.38."},
    {"case": "Person C: ChatGPT image, college ID", "band": "reject_recommended", "risk": 100, "rules": "R2", "verdict": "correct", "note": "Signed as made with OpenAI ChatGPT."},
    {"case": "AI portrait, Person A's Aadhaar", "band": "reject_recommended", "risk": 99, "rules": "R4", "verdict": "correct", "note": "Face 0.04: not the card holder."},
    {"case": "AI cafe photo, Person A's college ID", "band": "insufficient_evidence", "risk": None, "rules": "", "verdict": "cautious", "note": "Face quality 0.37: asks for a better selfie."},
    {"case": "Person A's selfie claiming Person B's licence", "band": "reject_recommended", "risk": 100, "rules": "R4 R5 R6", "verdict": "correct", "note": "Face 0.00, name differs, face already on file."},
    {"case": "Voice clip with no speech", "band": "insufficient_evidence", "risk": None, "rules": "", "verdict": "correct", "note": "0.0 s of speech in 58 s. No voice record stored."},
    {"case": "Person B: real photo, driving licence", "band": "reject_recommended", "risk": 100, "rules": "R6", "verdict": "fixed", "note": "OCR read VIJAY as VUAY at 0.47. Fixed the same day: the name is judged on its own line."},
    {"case": "Styled photo, Person B's licence", "band": "reject_recommended", "risk": 99, "rules": "R4 R6", "verdict": "correct", "note": "Face 0.08."},
    {"case": "Other photo, Person B's licence", "band": "reject_recommended", "risk": 93, "rules": "R4 R6", "verdict": "correct", "note": "Face 0.10."},
])
A = [("false reject", 12), ("false accept", 2), ("security", 2), ("privacy", 1), ("speed", 4), ("maintenance", 5), ("tests", 1), ("reliability", 1)]
save("audit", [{"kind": k, "count": c} for k, c in A])
