# SEED-DATA.md

All seed and training data in this repo is **synthetic or public-specimen**. Nothing is real personal data.

## 1. Demo cases — `python -m eval.seed_demo`
Writes the six PDF 6.7 scenarios into `data/idv.db`. Detector probabilities and face embeddings are **simulated** (random vectors, hand-set `p_synthetic`), labelled `model_version="simulated@demo"`. The MRZ is the public ICAO 9303 specimen (Utopia, "Anna Maria Eriksson"), never a replica of a real government ID (PDF 6.5 Phase 3 forbids that).

| # | Scenario | What it exercises | Expected |
|---|---|---|---|
| 1 | Genuine user | consistency matrix all green | approve, risk ≈ 0–10 |
| 2 | AI selfie + genuine doc | artifact detector + face mismatch | reject, rule R4 |
| 3 | Cloned voice reading the digits | digits pass, voice spoof flags span 1.6–3.2 s | review, rule R8 (strong single detector) |
| 4 | Portrait-swapped doc | tampered MRZ check digit + mismatch | reject, R1 (+R4) |
| 5 | Replay of genuine video | digits ≠ nonce though frames are real | reject, R3 |
| 6 | Same face, new name | duplicate search links case 1 | reject (policy), R5 |

Re-running appends more cases; delete `data/idv.db` first for a clean set. Case 6 depends on case 1 existing (shared embedding seed 1).

## 2. Fuser training data — `eval/make_synthetic_cases.py`
Scenario sampler composing cases from simulated check outputs. Scenarios: `genuine, fake_face, fake_voice, fake_doc, forged_mrz, face_mismatch, replay, synthetic_identity, ai_declared, all_fake`. Each attack has **one dominant signal** (correlated fakes produced nonsense weights). Modality dropout p=0.3 removes whole modalities, keeping at least 2.
Splits are seeded: train 4000 (seed 1), calibration 2000 (seed 2), test 2000 (seed 3), attack fraction 0.4.
`python -m eval.train_fuser` → `eval/fuser.json`, `eval/reports/reliability.png`, `eval/reports/fuser_metrics.txt`.
**Metrics from this data validate the fusion code only, not detection accuracy.**

## 3. Real-model data (all gitignored under `data/`; fetched by `python -m eval.fetch_samples [--probe|--ood]`)
- `data/eval_samples/faces_gan/{real,fake}` 80+80: `34data/140k-real-fake-faces-*` (FFHQ vs StyleGAN).
- `data/eval_samples/faces_diffusion/{real,fake}`: `OpenRL/DeepFakeFace` (IMDB-WIKI real vs text2img/inpainting/insight diffusion), range-read from zips.
- `data/eval_samples/audio/{real,fake}` 40+40: `SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA` (0=bonafide, 1=spoof).
- `data/eval_samples/audio_ood/{real,fake}` 80+80: `garystafford/deepfake-audio-detection` (out-of-domain set; calibration fitted here).
- `data/eval_samples/digits/`: Windows SAPI TTS "481902" clip and a 5 s test mp4 made from a still face + that audio (ffmpeg).
- `data/face_probe/<generator>/<real|fake>` ~2,500 images (ffhq 500, wiki 600, stylegan 500, text2img/inpainting/insight 300 each; indices skip the first 100 so they never overlap the eval samples) + cached CLIP features `data/face_probe_features.npz`.
Check each dataset's licence before redistributing; none are committed.

## 4. Unit-test fixtures
`tests/test_core.py` uses the ICAO specimen MRZ and seeded numpy RNGs. No files.

## Rules for new seed data
- Obviously-specimen or generated identities only; no real people, no replicas of real IDs.
- Hold out at least one generator per modality for evaluation; split by identity (no person in two splits).
- Label anything simulated as such in `model_version` and in docs.
