# PROGRESS.md — build log for future agents

Read this first if you are picking the project up (e.g. after a model change). Keep it updated: append to the log, tick the checklist, and record decisions.

## What this project is
A prototype **multimodal synthetic identity verification** system, built from the PDF
`Multimodal_Synthetic_Identity_Verification___Architecture_Deep-Dive.pdf` (32 pp., dated Oct 12 2026,
originally under `C:\Users\bhara\.claude\uploads\883ab464-...\`). The user asked for it to be built "as fast as you can",
so we build the **48-hour cut (PDF section 6.8)**, not the 21-day monorepo.
Full plan: `C:\Users\bhara\.claude\plans\c-users-bhara-claude-uploads-883ab464-0-serialized-engelbart.md`.

Core idea: per-modality detectors + cross-modal consistency checks (incl. a random challenge) -> quality-weighted
log-likelihood-ratio fuser -> 0-100 risk, hard-fail rules R1-R7, an "insufficient evidence" abstention, and a reviewer
dashboard where every explanation sentence cites a check ID.

## Environment
- Windows 11, Python 3.12.10, venv at `.venv` (use `.venv/Scripts/python.exe`).
- ffmpeg/ffprobe and Node are on PATH. GPU: RTX 2050 (4 GiB), CUDA verified: torch 2.6.0+cu124, torchvision 0.21.0+cu124.
  (`nvidia-smi` needs admin; use `torch.cuda.is_available()`.) Install torch/torchvision from `https://download.pytorch.org/whl/cu124`;
  install `facenet-pytorch` with `--no-deps` or it replaces the CUDA build.
- Core deps installed in `.venv`: streamlit, pydantic, numpy, scikit-learn, pillow, opencv-python-headless, matplotlib, pytest.
- Installed ML extras: torch, torchvision, transformers 5.x, faster-whisper, soundfile, facenet-pytorch, silero-vad, onnxruntime.
  NOT installed: insightface, paddleocr, c2pa-python, pyexiftool. Every model-backed check degrades to "modality unavailable" and
  the failure is recorded in `Case.worker_errors`; it never crashes a case.

- Cloud compute: Google Colab MCP (`googlecolab/colab-mcp`, Apache-2.0) installed once with `uv tool install git+https://github.com/googlecolab/colab-mcp@b85ab6ec5206e06fdd289ff4ff3f9c4ee767b422` and registered with
  `claude mcp add colab-mcp --scope local -- C:\Users\bhara\.local\bin\colab-mcp.exe` (2026-10-17: was `uvx git+...`, which contacts GitHub on every
  start and timed out at session start on this flaky-DNS network; the installed exe needs no network to start)
  (pinned to the v1.0.2 commit, not `main`; stored in `~/.claude.json`, private to the user, not in the repo). Needs `uv` (0.10.7 installed); it fetches Python 3.13 itself (first run took ~4.5 min, now cached).
  How it works (source read): the MCP server opens a token-protected WebSocket on 127.0.0.1 (random port, Origin limited to colab.google.com / colab.research.google.com, one client); the injected tool
  `open_colab_browser_connection` opens a Colab notebook in the browser, which connects back; notebook-editing/run tools then appear and run code in the USER'S Colab runtime.
  Tools only load after restarting Claude Code (or `/mcp`) and only unlock once the browser is connected. Colab GPUs (T4, 16 GB) are far larger than the local RTX 2050 (4 GiB).
  PRIVACY: anything uploaded to Colab leaves this machine. Use only public/synthetic data there (see docs/SEED-DATA.md); never real biometric or identity data (PDF risk 13, PDPA/DPDP).
  Remove with `claude mcp remove colab-mcp -s local`.

## Colab GPU layout (2026-10-17 "rewire for Colab's GPU")
User asked to rewire the models to suit compute on Colab's GPU. Decision: same codebase runs on the laptop (RTX 2050, 4 GiB) and
on Colab (T4, 15 GiB); heavy jobs (training, evaluation, benchmarks) run on Colab as background jobs; the dashboard keeps scoring
locally. NOT built: live dashboard -> Colab inference (needs a public tunnel; real face/voice media would transit a third party).
- `idv/models.py`: `device()` (IDV_DEVICE override), `use_half()` (fp16 on GPU; IDV_FP32=1 disables), `on_colab()`, `hardware()`,
  `batch_size(task)` by VRAM tier (laptop clip 8 / voice 4; T4 clip 64 / voice 48; IDV_BATCH_<TASK> override). Whisper uses CUDA on
  Linux (Colab), CPU int8 on Windows. Dead `face_cls` default removed.
- Workers: CLIP features and voice windows are batched by `batch_size`; voice windows are grouped by exact length so no padding
  is added (real-model test: batched == one-at-a-time within fp16 rounding).
- `eval/benchmark_models.py`: per-model load time, own peak VRAM, throughput -> `eval/reports/benchmark_<where>_<gpu>.json`.
  Laptop (RTX 2050): CLIP 48 crops/s 1.13 GB; voice XLS-R 36 windows/s 1.18 GB; MTCNN 27 img/s 0.13 GB; WavLM 0.56 GB; Whisper CPU.
- Transfer: `python scripts/make_colab_bundle.py` -> `dist/colab_bundle.zip` (code + small model-parameter JSONs only, no data;
  ~123 KB, sha256 printed). On Colab: unzip to /content/recognize, `python colab/bootstrap.py` (installs only missing packages, never
  torch; runs the fast tests), then jobs via `from colab import jobs; jobs.start("<name>")` / `jobs.status("<name>")` (logs/*.log).
- Voice fine-tune (paused earlier, now written and smoke-tested locally with a tiny random wav2vec2 + synthetic tones):
  `colab/voice_ft.py` (audio/codec helpers, metrics, speaker split), `colab/prep_data.py` (ASVspoof2019 LA = train source;
  In-the-Wild + garystafford = eval only), `colab/train_voice.py` (speaker split, codec/noise augmentation, fp16, grad
  checkpointing, frozen CNN encoder, saves only if it beats the base model on val), `colab/eval_voice.py` (byte-identical cached
  test audio for base vs fine-tuned, 8 conditions incl. 2 codecs never trained on; `--compare` table).
  Bugs the smoke tests caught: codec delay broke a naive test (fixed with alignment); held-out condition names contained `*`
  (illegal Windows file name; renamed `*_heldout`); a `global` declared after use.
- Colab run order (job names in colab/jobs.py): bootstrap -> bench -> voice_prep -> voice_eval_base -> voice_train (first with
  `--max-steps 30 --epochs 1` as a smoke test) -> voice_eval_ft -> `python colab/eval_voice.py --compare`. Then download
  models/voice_ft/best (~600 MB fp16) and point IDV_VOICE_CLS at it locally, re-fit Platt with eval/eval_detectors.py --calibrate.
- 68 tests pass locally.

## Docs index
- `docs/DATA-MODEL.md` entities, check semantics, lifecycle, invariants
- `docs/SCHEMA.md` SQLite tables, Case JSON, `fuser.json` format
- `docs/MIGRATIONS.md` no migration system yet; rules and the Postgres plan
- `docs/RLS-POLICIES.md` no auth/RLS yet; target roles and Postgres policy sketch
- `docs/SEED-DATA.md` demo cases, simulated training data, evaluation samples

## Non-negotiable design rules (from the PDF)
1. One evidence record (`idv/schema.py: Check`) per check; the dashboard and explanations are built only from these.
2. Every explanation sentence cites an existing check ID, otherwise it is dropped (`idv/explain.py`).
3. Fusion is in LLR space, quality-weighted, clipped at +/-4; missing modalities contribute 0 (`idv/fusion.py`).
4. Rules R1-R7 run before fusion and can only RAISE risk (`idv/rules.py`).
5. Abstain ("insufficient evidence") if fewer than 2 modalities have quality >= 0.5 and no rule fired.
6. Bands: 0-29 approve, 30-69 review, 70-100 reject-recommended.
7. Metadata is asymmetric: present AI provenance is strong evidence; missing EXIF is ~neutral.
8. Do not create realistic replicas of real government IDs; demo documents must be obviously specimen data.

## Decisions and deviations
- Rule floors: the source PDF's text layer scrambled the effect column. Used R1=85, R2=90, R3=80, R4=85,
  R5=70 (policy reject, labelled "policy" not fraud), R6=70, R7=60. Revisit against the PDF if exactness matters.
- Fuser persistence is **JSON** (`eval/fuser.json`), not pickle (semgrep flagged pickle). The isotonic calibrator is stored
  as `cal_x`/`cal_y` knots and applied with `np.interp`.
- **Fuser deviates from the PDF formula in two ways** (both in `idv/fusion.py` / `eval/train_fuser.py`):
  (a) features are split by sign, `[positive parts | negative parts]`, each with its own non-negative weight, because a
  detector saying "looks real" is weak reassurance and must not cancel a consistency failure (single weights collapsed to ~0
  for artifact detectors); (b) the intercept is FIXED at logit(training prior) and fitted with `scipy` L-BFGS-B
  (weights >= 0, L2 pull toward 1), so a missing modality leaves risk at the prior instead of being absorbed by a learned bias.
- The simulated scenario sampler (`eval/make_synthetic_cases.py`) gives each attack ONE dominant signal; correlated fakes
  produced nonsense weights (e.g. negative weight on the tamper map).
- **R8 (not in the PDF): strong single detector => risk floor 40 (review).** Fires when an artifact check has p_synthetic >= 0.9 AND
  quality >= 0.7 (`idv/rules.py: STRONG_P/STRONG_Q`). Added because one confident detector was being outvoted by passing consistency
  checks (demo 3 landed in approve at 26). It only raises risk, never auto-rejects (PDF: auto-reject needs a hard rule or >=2 agreeing
  modalities), and it prevents abstention. Measured firing rate (`python -m eval.measure_r8`, small samples): REAL samples 1-3%
  (face 1/80 GAN, 2/77 diffusion; voice 0/18 ASVspoof, 1/80 OOD), FAKE samples 53-84%. Face numbers are in-sample for the probe's
  generators, so optimistic; 1/80 has a wide confidence interval (~0-7%). Thresholds are placeholders to retune on more data.
- SQLite + numpy cosine search replace Postgres/pgvector; Streamlit replaces Next.js; no Redis/Docker; pipeline runs in-process.
- No live capture client in this cut. The challenge is verified server-side from uploaded media plus the signed nonce.
- No public dataset pairs face+voice+document, so the fuser is trained on *composed* cases. Reported ECE is on synthetic
  composition and is not a real-world claim.
- Licence traps: InsightFace weights are non-commercial; Ultralytics is AGPL (avoid); several forensics repos are research-only.

## Status checklist
- [x] Plan approved (48-hour cut), venv + core deps installed
- [x] `idv/schema.py` — Check / Case / ExplanationLine pydantic models
- [x] `idv/session.py` — HMAC nonce, 6 digits + head direction, 30 s expiry, spoken-digit normaliser
- [x] `idv/mrz.py` — ICAO 9303 7-3-1 check digits, TD1 + TD3 parsing, yymmdd resolver
- [x] `idv/rules.py` — R1-R7 floors, R8 strong-single-detector floor, check-to-rule map
- [x] `idv/fusion.py` — LLR fusion, abstention, JSON-persisted Fuser with isotonic knots
- [x] `idv/explain.py` — templates per check ID, ranked by |LLR|, citation validator
- [x] `idv/store.py` — SQLite cases/checks/decisions/audit/embeddings
- [x] `idv/quality.py`
- [x] `idv/workers/metadata.py` (PIL-based EXIF + byte/PNG-chunk heuristics -> R2; ExifTool/c2pa-python NOT used, C2PA is an unvalidated string heuristic)
- [x] `idv/workers/document.py` (MRZ -> R1/R6/R7; PaddleOCR optional, TruFor tamper map NOT done)
- [x] `idv/workers/consistency.py` (digits -> R3, head turn, face match -> R4, duplicates -> R5; take precomputed observations)
- [x] `idv/workers/face.py`, `idv/workers/voice.py`, `idv/models.py` — REAL models, see "Measured detector performance" (several are weak)
- [x] `eval/fetch_samples.py`, `eval/eval_detectors.py`, `eval/train_face_probe.py` — data fetch, measurement, probe training
- [x] `idv/pipeline.py` — `run_case(...)`
- [x] `eval/make_synthetic_cases.py`, `eval/train_fuser.py` (ECE ~0.03 on simulated cases, reliability plot in eval/reports/)
- [x] `app.py` — Streamlit dashboard (queue, case detail, decision, audit log, model status, New case with raw uploads); AppTest-tested, NOT viewed in a browser
- [x] `idv/validation.py` — pre-scoring checks per upload: format/size/duration, image size/blur/exposure/quality, face found/count/size, audio speech length/level/clipping, video resolution/face-visible/audio track; predicts which modalities will count (needs >=2)
- [x] `idv/uploads.py` — upload validation (extension whitelist, size caps, Pillow/ffprobe checks, duration caps), safe temp storage always deleted, challenge window
- [x] Demo cases (PDF 6.7, six scenarios) via `python -m eval.seed_demo` — SIMULATED detector outputs/embeddings
- [x] `tests/test_core.py` — 10 tests pass (MRZ vectors, rules, abstention, explain citations, session expiry, pipeline R3/R5)
- [x] `README.md` with licence register

## Canonical check IDs (keep in sync with `rules.CHECK_TO_RULE` and `explain.TEMPLATES`)
FACE.IMG.GENERATED, FACE.VIDEO.TEMPORAL, VOICE.SPOOF.CLS, DOC.TAMPER.MAP, DOC.MRZ.INTEGRITY, DOC.MRZ.EXPIRY,
DOC.FIELD.MRZ_VS_VISUAL, META.PROVENANCE.AI, META.EXIF.COHERENCE, XMODAL.CHALLENGE.DIGITS, XMODAL.CHALLENGE.HEAD,
XMODAL.FACE_MATCH, XMODAL.DUPLICATE, DOC.QR.SIGNATURE, DOC.QR.PHOTO_MATCH, DOC.QR.FIELDS, DOC.ID.NUMBER, DOC.FIELD.NAME_VS_CLAIM, DOC.VALIDITY.

## Measured detector performance (read before trusting any score)
All numbers are from small public samples (80-160 items); they are indicative, not benchmarks (PDF 6.6 wants far more).
| Check | Model | Result | Caveat |
|---|---|---|---|
| FACE.IMG.GENERATED | frozen CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) + our logistic head (`eval/face_probe.json`) | leave-one-generator-out AUC: StyleGAN 0.70, text2img 0.92, inpainting 0.99, insight 0.96; pooled 0.84, ECE 0.05 | each fake generator is paired with ONE real source (ffhq / IMDB-WIKI), so the diffusion AUCs are probably inflated by a dataset-source shortcut. After Platt, ~half of held-out REAL faces still get p>0.5. Treat as weak. |
| (rejected) public face classifiers | dima806 deepfake_vs_real, prithivMLmods v2, Organika sdxl-detector, umm-maybe, Wvolf, dima806 ai_vs_real, haywoodsloan | AUC 0.38-0.62 on StyleGAN and diffusion samples, i.e. chance, even the one trained on the StyleGAN dataset | not used. Not a pipeline bug: reproduced on CPU/GPU, fp32/fp16, full image vs crop. |
| VOICE.SPOOF.CLS | `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` (XLS-R-53, 300M) + Platt (`eval/calibration.json`) | ASVspoof2019 LA AUC 1.00; out-of-domain (`garystafford/deepfake-audio-detection`) AUC 0.944, EER 0.127; calibrated ECE 0.109 on a held-out half | model chosen using the same OOD set (4 candidates), so slightly optimistic. Alternatives OOD: Hemgg 0.924, mo-thecreator 0.80 (perfect on ASVspoof = memorised), MelodyMachine 0.50. |
| VOICE.SPOOF.CLS vs older TTS | same | Windows SAPI TTS clip: p=0.44 as WAV (missed) but 0.94 after AAC re-encode | brittle to codecs/compression: the PDF's "laundering" risk, observed. |
| XMODAL.CHALLENGE.DIGITS | faster-whisper `base` (CPU int8) | SAPI "481902" transcribed and matched; non-matching human clip failed | Windows: CTranslate2 CUDA needs cuBLAS DLLs, so ASR runs on CPU. |
| Face embedding / match / dedup | facenet-pytorch InceptionResnetV1 (VGGFace2) + MTCNN | duplicate search verified end to end (same face, new name -> R5) | thresholds (match 0.35, dup 0.6) are placeholders, NOT calibrated on real pairs. Not ArcFace/insightface (no wheel; licence). |
| Voice embedding / dedup | `microsoft/wavlm-base-plus-sv` (MIT), threshold 0.86 | works mechanically | threshold is the model card's, not measured here. |
| Head turn | MTCNN landmark yaw proxy (`face.yaw_proxy`) | unit-tested only; static-image video correctly gives "none" | no real head-turn video tested. Convention: un-mirrored frames; pass `mirrored_video=True` for mirrored selfie previews. |

Fuser retrained after these: simulated artifact detectors now use measured separability (d' from AUC) in
`eval/make_synthetic_cases.py` (FACE.VIDEO.TEMPORAL and DOC.TAMPER.MAP are assumed, not measured).

## Log (newest last)
- 2026-10-14: Read the full PDF (via `pdftotext -layout`; the Read tool's PDF mode needs poppler, which is missing).
  Plan approved. Created venv, `requirements.txt`, and all modules in the checklist. Replaced pickle with JSON after a semgrep warning.
- 2026-10-14: Ran `pytest` (10 pass), `python -m eval.train_fuser` (AUC 0.90, ECE 0.031, TPR@1%FPR 0.68 — SIMULATED data),
  `python -m eval.seed_demo` (all six PDF 6.7 scenarios land as expected: genuine=approve; AI selfie->R4; cloned voice->reject via
  detector; swapped portrait->R1+R4; replay->R3; reused face->R5), and a headless AppTest smoke test of `app.py` (no exceptions).
- Gotchas hit: poppler missing for the Read tool's PDF mode; `python -I` hides user-site packages so import checks lied;
  a learned fuser intercept made two-modality genuine cases look risky (fixed, see Decisions).

- 2026-10-15: Implemented real face/voice workers. Benchmarked 8 public face classifiers (all ~chance) and 4 voice models; built the
  CLIP probe for faces; chose Gustking XLS-R for voice. Added video (16 frames), head-turn, Whisper digits, WavLM speaker embedding,
  face+voice duplicate search, `Case.worker_errors`. Renamed FACE.IMG.CLIP_PROBE -> FACE.IMG.GENERATED, VOICE.SPOOF.SSL_AASIST -> VOICE.SPOOF.CLS
  (the architectures named by the PDF are not what is used). 19 tests pass. Fixed: duplicate check no longer counts as a modality.
- Gotchas hit: transformers 5 needs `AutoImageProcessor` for image models; `mtcnn.extract` misused (use `extract_face`); torchvision is a hidden
  dep of facenet-pytorch; shell `run_in_background` can kill long jobs (log to a file); HF Hub is intermittently unreachable (cache is used).
- 2026-10-15: Added rule R8 (strong single detector -> review floor 40), `eval/measure_r8.py`, `tests/test_r8.py` (23 tests pass); demo 3 now review.
- 2026-10-15: Added R8 (see Decisions). Installed the official Streamlit agent skill (project mode: `streamlit skills --yes` made symlinks in `.claude/skills/` and
  `.agents/skills/` pointing at the skill bundled in the installed Streamlit 1.66.0; gitignored; reinstall with `streamlit skills`; a restart makes it loadable by the Skill tool).
  Wired raw uploads into the dashboard: `idv/uploads.py`, `app.py` New case form (selfie, ID photo, video, audio, MRZ, claimed identity, optional digits override,
  mirrored-video flag), `st.status` progress, model status/warm-up panel, worker errors shown, `.streamlit/config.toml` (maxUploadSize 100 MB). Decision form no longer
  preselects "approve" (segmented control, verdict required). `run_case` now checks metadata on every supplied image. 31 -> 35 tests.
  Verified a real end-to-end upload (selfie+doc+video+audio+MRZ): 5 modalities scored, no temp files left, embeddings stored; first call ~36 s (22 s model load).
- Gotchas: shell `cd` persists between Bash calls (use absolute paths); long heredocs with quotes break the Bash tool (write the script to a file); `streamlit skills` crashes
  printing a check mark on a cp1252 console AFTER installing (harmless); `AppTest.from_file` paths are relative to the test file.
- 2026-10-15: User pointed out the dashboard had no validation place for audio/video/photo (files were only checked after pressing Score). Added `idv/validation.py` and
  per-upload panels on New case: preview (`st.image/video/audio` with alt text), pass/warn/fail findings with advice (e.g. "recapture"), a summary of usable modalities,
  and the Score button disabled while any file is rejected or there is no evidence. Uploaders moved OUT of the form (a form defers widgets, so nothing could validate on upload);
  reports are cached by file content (`st.cache_data`). Checked on real samples with the real detector/VAD. 49 tests pass. Server config now binds to localhost only.
- 2026-10-16: Installed the Google Colab MCP (see Environment). Not yet used: restart Claude Code, call `open_colab_browser_connection`, sign in and pick a GPU runtime.
  Good first jobs for Colab: retrain the CLIP face probe on more generators (`eval/train_face_probe.py`), fine-tune the voice classifier with codec augmentation, re-run `eval/eval_detectors.py` on larger sets.

## Not done / known gaps
- DOC.TAMPER.MAP (TruFor/CAT-Net), MRZ OCR in the pipeline (PaddleOCR not installed), recapture/morph detection: not implemented.
- Face video: no temporal model, no rPPG, no audio-visual lip-sync, no frame-jitter / flash-reflectance / virtual-camera checks.
- Voice: not the PDF's XLS-R+AASIST fine-tuned with codec augmentation; no speaker diarisation; <2 s speech is rejected (PDF 1.5).
- No capture client, no FastAPI endpoints, no Docker/Postgres/Redis; no auth/RLS (see docs/RLS-POLICIES.md). Do NOT load real biometric data.
- Uploads: ffmpeg/ffprobe run directly on untrusted files (the PDF asks for a sandboxed container); no auth, so do not expose the dashboard to untrusted users. The upload challenge window is 10 min (live capture would be 30 s), so uploads are weaker evidence than controlled capture.
- Validation limits: face detection can report extra faces on busy photos; speaker count is not detected (no diarisation); thresholds in `idv/validation.py` (sharpness 60, face >=15% of height, 2 s speech) are placeholders. The dashboard is not checked in a real browser (only AppTest, which cannot drive the file-upload widgets; upload logic is covered by plain pytest + one real end-to-end run).
- No artifacts (heatmaps/spectrograms) produced; `Check.artifact_url` unused.
- Demo cases (`eval.seed_demo`) still use SIMULATED outputs. Demo 3 (cloned voice) now lands in review via R8 (was approve at 26).

## Next steps (in order)
1. (done) raw uploads wired into the dashboard.
2. Retune R8 thresholds and measure its false-positive rate on more data (and on leave-one-generator-out faces). Get more/better data: more generators (current diffusion fakes share one real source), an in-the-wild voice set, codec-augmented
   training for the voice detector; re-measure and retrain the probe. Add a real-source-matched control to expose the dataset shortcut.
3. Calibrate face match / dedup thresholds on real genuine pairs (e.g. LFW pairs) at the target false-match rate.
4. Add TruFor tamper map + PaddleOCR MRZ reading; generate artifacts (Grad-CAM, spectrogram) for the dashboard.
5. Retrain the fuser on real detector outputs once enough labelled composite cases exist; keep the simulated sampler only for tests.

## Colab run log (2026-10-17, session on Sonnet 5.5)
- Colab MCP reconnected through the normal route (after `uv tool install` fix). Runtime must be switched to T4 in the MOST RECENT `empty.ipynb` tab; every
  `open_colab_browser_connection` opens a new default CPU notebook, and switching the runtime restarts the kernel and wipes /content.
- Transfer lesson: retyping base64 by hand corrupted a 22 KB bundle (the sha256 check caught it). Plain source text with a per-file sha256 (LF-normalised;
  local Windows files are CRLF) transferred exactly. Four scripts verified: voice_ft.py d2179a4e, prep_data.py 84e7ecae, train_voice.py 044a4b2a, eval_voice.py 5d3dfd2a.
- On Colab: T4 15 GiB, torch 2.11.0+cu130, transformers 5.18, all 8 ffmpeg codecs available (incl. held-out g722/adpcm_ms). /content/recognize holds the code;
  idv/models.py there is a 2-function stand-in (hardware, batch_size=48).
- Data prep started in the background (logs/prep.log): ASVspoof2019 LA (train), In-the-Wild + garystafford (eval only).
- 2026-10-17 BASELINE voice model on Colab T4 (`colab/eval_voice.py --model base --per-class 150`: 300 clips/set, first 4 s of silence-trimmed speech,
  byte-identical audio for every model; `*` = codec never used in training). AUC / EER:
  | set | clean | aac64 | mp3_48 | opus12 | mulaw8k | noise10dB | g722* | adpcm_ms* |
  |---|---|---|---|---|---|---|---|---|
  | asv_test (unseen speakers) | .985/.08 | .987/.05 | .992/.04 | .978/.08 | .986/.07 | .975/.09 | .986/.06 | .985/.07 |
  | In-the-Wild | .942/.12 | .931/.14 | .929/.14 | .923/.13 | .952/.09 | **.829/.25** | .937/.15 | .952/.10 |
  | garystafford | .840/.27 | .853/.23 | .878/.19 | **.715/.34** | .848/.22 | **.414/.58** | .783/.30 | .797/.27 |
  Finding: the baseline is robust to most codecs (the single SAPI clip flipping 0.44 -> 0.94 was an outlier); its weak spots are ADDITIVE NOISE (garystafford 0.414 =
  below chance, ITW 0.829) and very low-bitrate Opus on garystafford. Fine-tuning targets those.
- Training data: ASVspoof2019 LA 14,738 clips / 67 speakers (7,355 real, 7,383 spoof), speaker split 46 train / 10 val / 11 test (10,180 train clips). CPU (2 cores, ffmpeg
  augmentation) is the bottleneck: 5.1 clips/s => ~33 min per epoch. Run used `--epochs 2 --max-steps 850` (~45 min), val adds noise10dB, keeps best fine-tuned epoch.
- Colab tool gotchas: a cell running >~120 s is moved to the background and the cell tools disappear until it ends or `open_colab_browser_connection` is called again;
  keep poll cells under ~110 s. Background processes started with `subprocess.Popen(..., start_new_session=True)` survive this.

## Rotation robustness (2026-10-24) — GOAL MET: every tested angle >= 95%
User asked that faces be recognised regardless of angle (upside-down, sideways, tilted), target >= 95% at every angle.
- Measured first: before the change, MTCNN mostly found no face at 90/180/270 deg, and embeddings of rotated faces barely matched the
  upright original (cosine -0.14..0.49); 30-45 deg tilts lost 0.1-0.4 similarity.
- `idv/workers/face.py` `detect()` now: (1) applies the EXIF orientation tag (`ImageOps.exif_transpose`); (2) searches turns in 45 deg steps
  (0 first, exits early when the 0-deg crop is confidently upright); (3) picks the candidate a 4-class orientation head rates most upright
  (frozen CLIP ViT-L/14 features + logistic regression, `eval/orientation_head.json`, trained by `eval/train_orientation.py` on detector
  crops of the 2,500 probe-training faces at random angles); (4) levels the remaining tilt from the eye line, twice. `FaceObs` gained
  `image` (the upright image the box refers to) and `rotation`; `face_crop()` crops from it. Every caller inherits this (embed, the
  generated-face check, video frames, upload validation, probe training). Without the head file it falls back to detector confidence.
- Lessons (measured): MTCNN regresses landmarks as if faces were upright, so landmark geometry cannot tell inverted from upright;
  detector confidence alone fails on tight crops and some inverted faces; quarter-turn search alone failed at 45/135 deg (86.9/87.2%)
  because faces exactly between turns were missed or left 20-45 deg off -> 45 deg steps + double levelling fixed it.
- Result on 316 held-out faces (eval_samples, never used for training) x 10 angles, tolerance 20 deg:
  0: 98.7 | 20: 97.5 | -30: 96.5 | 45: 98.1 | -60: 97.2 | 90: 98.7 | 135: 97.5 | 180: 98.7 | -150: 97.2 | 270: 97.8 | overall 97.8%
  (`eval/reports/orientation_metrics.txt`; v1 quarter-turn numbers kept in `orientation_metrics_v1_quarter_turns.txt`).
- Cost: a normal upright photo still needs one detector pass; a hard image up to 8 MTCNN + 8 CLIP passes (~0.5-1 s on the RTX 2050).
- Tests: `tests/test_face_rotation.py` (45/90/180/-150 deg + EXIF tag). 73 tests pass.

## Research report (2026-10-24)
`reports/Robust synthetic identity detection.md` (notes in `research_notes/Robust synthetic identity detection/`): five research tracks
(rotation, generated-face detection, voice anti-spoofing, datasets & licences, IDV systems/standards) with 8 prioritised recommendations.
Top items: build a shortcut-proof evaluation gate; diagnose then retrain the voice model (RawBoost + AWGN/RIR + codecs on BOTH classes,
random silence trim/pad, logistic calibration); retrain the face probe on paired data (penultimate CLIP layer + JPEG/resize augmentation);
MRZ pass and absent C2PA should carry ~0 LLR; add or explicitly scope out an injection-attack layer (CEN/TS 18099); treat 1:N duplicate
search as a regulated component (GDPR Art. 9); licence hygiene (several datasets are NC-only).

## Voice fine-tune status (NOT finished)
- The Oct 17 Colab run trained (850 steps) but the runtime was recycled before results were saved; nothing survived. Baseline numbers are above.
- Blocker: the `colab-mcp` connection. Root cause found: on a cold start the server takes > 30 s to answer (warm: 2-4 s), and Claude Code's
  default MCP startup timeout is 30 s. Fixed by setting `MCP_TIMEOUT=120000` in `~/.claude/settings.json` (takes effect next start).
- To finish: start Claude Code, `/mcp` should show colab-mcp connected -> `open_colab_browser_connection` -> user switches the new tab to
  T4 -> transfer the 4 scripts (plain text + per-file sha256, LF-normalised; see the Oct 17 log for hashes; train_voice.py is now
  58e13edcc3f5982d / 8848 bytes) -> prep_data (~5 min) -> eval_voice --model base --per-class 150 (~10 min) -> train_voice --epochs 2
  --max-steps 850 (~45 min) -> eval_voice --model ft -> --compare. Copy models/voice_ft/best off Colab (files.download) before it recycles.
  Apply research recommendations first if time allows: RawBoost + codecs on both classes, random silence trim/pad.
- 2026-10-24 night, local fallback (not finished): `colab/voice_probe.py` was written but has NOT been run. It needs no Colab: frozen XLS-R hidden
  states plus logistic regression, trained on clean, noisy and codec copies, with a speaker-disjoint test split; it fits the 4 GB laptop GPU.
  Needs `data/voice_ft/*.npz` from `colab/prep_data.py`. The local download was stopped twice: once by a Hugging Face CDN error, once by
  Claude Code because the laptop (7.7 GB RAM) ran low on memory. ~1.1 GB of the ~7.2 GB of shards are cached in ~/.cache/huggingface.
  To resume: close other apps, then `python colab/prep_data.py` (or the larger per_class settings used in the log), then `python colab/voice_probe.py`.
  It is untested end to end, so expect small fixes on its first run.

## Voice probe on Colab (2026-10-24, in progress at time of writing)
Colab connected (T4, 12 GB RAM, 2 CPUs). `colab/voice_probe.py` = frozen XLS-R hidden states (8 layers + the base model's logit) + logistic
regression, trained on clean / noisy / codec copies, speaker-disjoint test (ASVspoof 11 speakers, In-the-Wild 9, garystafford by clip).
- Datasets (ASVspoof2019 LA, In-the-Wild, garystafford = 8.4 GB) are downloaded by Colab itself, not through the laptop connection.
- Run 1 died: rendered every augmented clip before scoring any -> 9 GB RSS, stalled. Fix: render 400 clips at a time while the GPU scores
  the previous chunk. Run 2 extracted all features (~22 min) then was OOM-killed in the fit (10.3 GB, clips still resident). Fix: features are
  cached to data/voice_ft/probe_feats.npz and non-test clips are freed before fitting. Run 3 was relaunched with both fixes.
- Only number seen so far: validation worst-set AUC 0.9946 (all layers, C=0.01) from run 2. No test accuracy yet; the 95% goal for voice is NOT yet shown.
- Colab runs one cell at a time: a long "wait" cell blocks status cells. Use short cells, and background jobs via
  `subprocess.Popen(..., start_new_session=True)`.
- Laptop RAM is only 7.7 GB: Claude Code reaps background shells when it is low, so avoid local sleep loops.

## UPDATE 2026-10-24 (final): voice probe finished and wired in
- Run 3 (from cached features, one layer per fit) finished in 31 min on the T4. Selected layer 6, C=0.1. Full table: `eval/reports/voice_probe_metrics.txt`.
- Result (held-out speakers/clips, threshold 0.5): probe accuracy 90.2%-98.9% over 24 set/condition cells; 21 of 24 are >= 95%.
  Below 95%: asv/opus12 90.2%, asv/noise10dB 93.3%, itw/adpcm_ms_heldout 94.7%. Original model, same audio: accuracy 47.6%-94.7%
  (AUC 0.399-0.993), e.g. 47.6% at 10 dB noise on In-the-Wild and 75.1% on clean garystafford; probe: 95.3% and 98.5%.
  The 95%-everywhere target is NOT met for voice; the user chose to accept ~90% rather than tune against the test sets (overfitting risk).
- Scope caveat: In-the-Wild and garystafford TRAIN splits were used, so those scores are new-speaker/new-clip, not out-of-domain.
- Wired in: `eval/voice_probe.json` (checksummed copy from Colab, 1025 features, layer 6 + fake-real logit margin) is used by
  `idv/workers/voice.py` (`load_probe`, `_probe_p`); the old Platt calibration is skipped when the probe is active; no file => old behaviour.
  Check: 4 s windows, shorter ones loop-padded exactly as in training. Model version string ends `+probe@1`.
- Verified: sample audio (project's own clips): out-of-domain set 81.8% -> 100% accuracy, in-domain set 100% -> 97.5% (1 of 40);
  full `run_case` with face + voice works and explanation lines cite VOICE.SPOOF.CLS; dashboard loads with no exceptions;
  76 tests pass (`tests/test_voice_probe.py` added: file shape, hand-computed probe maths, foreign-checkpoint probe ignored).
- Clips with under 2 s of speech still return no voice check (PDF 1.5 rule), with or without the probe.
- Repro on Colab: `python colab/prep_data.py` data -> `python colab/voice_probe.py` (extraction ~25 min, cached to data/voice_ft/probe_feats.npz;
  needs the batching/caching fixes now in the file; ~7 GB RAM). Laptop: 7.7 GB RAM, avoid heavy local jobs while Claude Code runs.

## Low-quality photos and the generated-face check (2026-10-24) - experiment REJECTED, wording fixed
- Trigger: a real low-quality phone photo (flags: sharpness, exposure, overall quality 0.27) scored p=0.90 "AI-generated".
- Experiment (`eval/train_face_probe_robust.py`, metrics in `eval/reports/face_probe_robust_metrics.txt`): trained the head on clean +
  degraded copies (downscale 0.25-0.7x, JPEG q15-70, blur/noise) of every photo, real AND fake. Leave-one-generator-out results:
  OLD head: pooled AUC 0.841 clean / 0.630 degraded; real photos flagged at p>0.5: 40.9% clean, 77.7% degraded.
  NEW head: pooled AUC 0.751 clean / 0.564 degraded; real photos flagged: 73.3% clean, 88.7% degraded. WORSE on every measure.
- Reading: heavy JPEG/downscaling destroys the high-frequency cues the generated-face probe uses (degraded AUC is near chance for both
  heads), so no retraining of this probe can fix degraded inputs; and this probe is weak even on clean input (41% of held-out clean real
  photos flagged at 0.5) - it was already documented as a weak, quality-weighted input. The shipped `eval/face_probe.json` (v1) is unchanged;
  the script now writes `eval/face_probe_robust_experiment.json` and never overwrites the shipped probe.
- What protects users already (verified on the real photo): quality 0.27 cuts its weight, a lone photo gives band=insufficient_evidence
  (abstention: fewer than 2 good modalities), nothing is rejected on it.
- Fix applied (`idv/explain.py`): a detector sentence on input with quality < 0.5 now ends "The input quality is low (q=0.27), so this is
  weak evidence." Tests: `tests/test_explain_quality.py`. Whole suite: 78 passed.
- Not done: the 7 cloud-only OneDrive photos (Windows cannot open the OneDrive placeholders; needs "Always keep on this device").
  No real speech recording has been tested yet (only the dataset clips and the project's samples).
- Voice check on an engine it never saw (Windows SAPI voices David and Zira, 6 clips, each clean / opus 12k / mp3 32k): all 18 flagged
  synthetic (p=1.00). One-sided test (fakes only): the project still has no real-speech recording test; that needs the user's own recording.
- 2026-10-24: `tests/test_e2e_real_files.py` (real models, real sample files, no precomputed scores): one case with an upside-down selfie, a
  sideways document portrait, head-turn video + spoken audio, challenge digits (Whisper), specimen MRZ, metadata, DB and duplicate search.
  Asserts no worker errors, face match passes across the rotation, MRZ and digits pass, every explanation line cites a check; a second
  identity with the same face fires R5. Whole suite: 80 passed.
- 2026-10-24 real webcam photo (user's Camera Roll, low light, 1280x720, no EXIF): face found, all six rotations (45..270, -30) matched the
  original face (cosine 0.99-1.00), generated-face p=0.62 at quality 0.63. It was banded "review" (risk 39) because two metadata checks
  that found nothing (LLR 0, quality 1) counted as a second usable modality and defeated abstention. Fix: `usable_modalities` (idv/fusion.py)
  now counts a check only if |LLR| >= MIN_EVIDENCE (0.05); the photo now gives insufficient_evidence. Tests: `tests/test_abstention.py`;
  `test_duplicate_check_does_not_count_as_a_modality` was given a metadata stand-in with real evidence (it pinned the old behaviour).
  Demo scenarios unchanged. Whole suite: 82 passed.
- 2026-10-24 phone photos (user's Samsung over USB-C/MTP, 10 newest camera JPEGs, copied to a temp folder, shrunk to 1600 px, tested, then deleted):
  no errors. 6 had a face (all small in frame: quality 0.11-0.25, flagged "Face size"); all 18 rotations (90/180/270) matched the original face;
  generated-face scores on these real photos were 0.55-0.95 (the weak probe over-flags real, small, high-resolution faces), yet every case
  ended insufficient_evidence (quality too low to count), none rejected. 4 photos had no face found at 1600 px (a face too small to find after
  downscaling is possible). OneDrive was left alone at the user's request (its cloud file provider reports "not running"; folder is pinned and
  the client was restarted; needs a click on the OneDrive tray icon).
- 2026-10-24 first REAL human speech test: one voice memo from the user's phone (Recordings/Voice Recorder, 110 s, 44 s speech; copied over USB,
  scored locally, deleted; call recordings, voicemail and other people's audio were not touched). New probe: p_fake 0.000 as recorded, 0.000 at
  opus 12k, 0.000 at mp3 32k (all correctly "real"); the original model: 0.049 / 0.077 / 0.048. n = 1 recording, one speaker: an
  existence check, not an accuracy figure. Together with the SAPI test (18/18 synthetic flagged) both directions now work on non-dataset audio.

## 2026-10-25: face head v2 (provisional), automation, and what is still open
- Colab runtime was recycled again (all features, the trained head and job state lost). Lesson: transfer results with a browser download
  (`google.colab.files.download`), not by hand-copying text; keep a cell running so the session is not idle-reaped.
- Face probe v2 (multi-layer CLIP CLS, clean+degraded training copies, 10 public sources) installed as `eval/face_probe.json`; the original is
  kept as `eval/face_probe_v1.json`. PROVISIONAL: the last chunk of the fp16 copy failed its checksum (hand-copy error; 5 out-of-range values clipped).
  Sealed Colab test (DALL-E 2 vs IMDB, never used to train or select): AUC 0.986, acc 94.9% (last-layer baseline 87.2%); dev folds weaker
  (mean AUC 0.72; one Stable Diffusion fold 0.40, partly a fold-design leak). Local labelled samples (overlap with training sources, not sealed):
  acc 91.1% / real flagged 1% / fakes caught 83% vs v1 72.8% / 54% / 99%. User's real photos now score 0.19-0.31 (v1 0.45-0.90).
  DONE 2026-10-26, see below.
- 2026-10-26 exact face head: re-ran `feat_faces.py` + `train_faces.py` on a new Colab account (T4; scripts fetched from the public repo
  github.com/bharathraj-subramanian/idv-detector-scripts, checksums verified). Two StyleGAN2 sources were skipped (HF streaming stalled), so
  9 sources were used. The head came back by browser download, sha 5cf8ab636b8e54d9 identical on both ends, and is now `eval/face_probe.json`
  (provisional copy kept as `eval/face_probe_v2_provisional_unverified.json`). Sealed DALL-E 2 vs IMDB: clean AUC 0.965 acc 90.8%
  (fakes caught 90%, reals flagged 8%), degraded AUC 0.967 acc 89.9%; last-layer baseline acc 83.1%. Dev folds still weak (StyleGAN1 fold
  AUC 0.40: the head does not catch an unseen GAN family). Local labelled samples: AUC 0.995, acc 90.2%, real flagged 0%, fakes caught 80%
  (v1: 0.976 / 72.8% / 54% / 99%). User's real photos: 0.31-0.39 (v1 0.45-0.90). 88 tests pass, pipeline OK.
- Voice multi-dataset run (`colab/feat_voice.py`, `train_voice_multi.py`) and forgery detector (`colab/tamper.py`) were written and uploaded but never
  produced results (first voice run hit a numpy-int seed bug, now fixed; the runtime was recycled before the rerun). See 2026-10-26 below.
- 2026-10-26 voice head v2: features from 7 public datasets; Dhruv0100 turned out to be an exact copy of garystafford (140/140 eval clips
  cos 1.0) and was dropped before training, so 6 datasets (asv19, asv21, asv5, itw, gary, brspeech). Leave-one-dataset-out, layer 6, C 0.1.
  Sealed ASVspoof5: 77.2% mean over 8 audio conditions (worst 71.5%, AUC 0.92) vs the original model 69.6%. Like-for-like on the same
  sealed set, the OLD recipe (asv19 + itw only) scores 80.1% (worst 71.5%, AUC 0.94): more datasets did not improve accuracy on an unseen
  dataset (difference within noise at 200 clips). Shipped anyway for coverage of the attack types it trained on (old recipe on those:
  BRSpeech 74%, garystafford 73%, ASVspoof2021 88%; v2 trained on them). Head sha e0d7173722613796, now `eval/voice_probe.json`; the old
  one is `eval/voice_probe_v1.json`; metrics `eval/reports/voice_multi_metrics.txt`. Fixed 0.5 cut-off is mis-set across datasets (AUC
  0.92-0.99 with accuracy 66-93%): calibration per deployment would gain the most. 89 tests pass, pipeline OK.
- 2026-10-26 forgery (local AI edit) detector, `colab/tamper.py`: CLIP layers 12-24 + ELA/noise-residual stats, 6 public sources.
  Sealed Flux.1 edits (OpenSDID + TGIF2): AUC 0.73, acc 71.6%, edits caught 47%, real flagged 4%. Document-forgery set (never trained
  on, n=192): AUC 0.48 = chance, real documents flagged 92%. NOT SHIPPED: in this product it would run on identity documents, where it
  is worse than no check. Metrics in `eval/reports/tamper_metrics.txt`. A document-specific forgery model needs document training data.
- Automation: `python -m scripts.pipeline all|check|smoke|demo|app|bundle` (tests/test_pipeline_script.py). 88 tests pass.
- HLD document: requested by the user; the attempt to write `docs/HLD.md` was stopped by a safety classifier and may not be retried. Not delivered.
- 2026-10-26 ChatGPT-image experiment (NOT shipped). Added GPT-4o sources from yufan/GPT4O_Image_I2I (edits) and
  yufan/GPT4O_Image_T2I to colab/feat_faces.py (3000 drawn each, ~840 with faces). The edits' *input* pictures were first used
  as "real" but are not genuine photos (88% flagged when held out; they taught "GPT-4o edit = real", fold AUC 0.03), so they
  were dropped. Sealed GPT-4o text-to-image vs IMDB: AUC 0.974, acc 91.6%, catches 95%, real flagged 12%. BUT on the user's two
  ChatGPT images (1024x1536 = the newer GPT-image model; one re-saved by a phone) it scored 0.34 / 0.42 (missed, like the
  current head's 0.37 / 0.43), and on the local labelled fakes it caught 31% vs 80% at the 0.5 cut-off. Kept the current head.
  Next step if wanted: the gated Scam-AI/gpt-image-2 set (10,217 GPT-image-2 images; needs an HF token in Colab secrets).
- 2026-10-26 GPT-image-2 follow-up (NOT shipped). Added Scam-AI/gpt-image-2 (gated, HF token in Colab secrets; 3000 drawn,
  1465 with faces) as the sealed source: trained on GPT-4o only, GPT-image-2 vs IMDB scored AUC 0.900, acc 81.7%, caught 76%,
  real flagged 13%. The shipped-style head (all sources incl. GPT-image-2) still missed the user's two ChatGPT images
  (0.33 / 0.45; the user's real photos and IDs scored 0.23-0.46, so they overlap) and caught 27% of local labelled fakes vs
  80% for the current head. Conclusion: a CLIP face-crop probe cannot separate ChatGPT *edits of real photos* that were
  cropped/re-saved. The defence for this attack in the product is the live challenge (random head turn + spoken digits).

## 2026-10-26: real-file testing, ArcFace, robustness, clean-up and document checks (current state)
Status: 114 tests pass; `python -m scripts.pipeline all` OK (tests, dashboard load, six demo scenarios). Repository:
github.com/bharathraj-subramanian/recognize (private). The public scripts repo `idv-detector-scripts` used to fetch scripts
into Colab was deleted on request; the scripts live in `colab/` here.

### Bugs found by running the dashboard on the user's own files (all fixed, with tests)
- "Insufficient evidence" for every case: RAM/GPU exhaustion (an 11 GB dashboard process on a 7.9 GB laptop, plus test runs
  sharing the 4 GB GPU). A failed model load was cached as "unavailable" until restart and the face check vanished silently;
  a GPU OOM dropped the selfie-vs-ID match. Fix: fp16 weight loading, memory errors are not cached and are raised to the
  step, steps retry once and then move the process to the CPU, a check that still fails is listed on the case
  (`tests/test_memory_recovery.py`).
- Cases with only an ID photo abstained without saying why: abstaining cases now list the evidence to add
  (`explain.insufficient_hint`, `tests/test_insufficient_hint.py`).
- Risk 100 on the user's genuine selfie + ID: with no claimed name/number every case got its case id as "identity", so a
  repeat upload of the same person fired R5 (synthetic identity). Now no duplicate check and no stored face vector without a
  claimed identity (`tests/test_unclaimed_duplicate.py`); 7 stored vectors from unnamed uploads were removed from
  `data/idv.db` (backup `data/idv.backup-20261026-1030.db`, git-ignored).
- `.aac` phone recordings were rejected by the uploader: `.aac/.opus/.amr` accepted. Recordings with < 2 s of detected speech
  used to drop the voice check silently; the case now reports the speech found (`tests/test_uploads.py`). The user's
  `hvoice.aac` (58 s, loud) has 0.0 s of detectable speech on every channel mix: steady sound without pauses, likely music or
  heavy background noise; not a decoder bug.

### Face matching: FaceNet -> ArcFace R50
- User's test folder (9 images, 3 people, 2 ChatGPT images; scored locally, nothing stored): FaceNet accepted two
  different-person pairs (0.42, 0.46) and rejected one genuine pair (0.14): 16/20 combinations right.
- ArcFace R50 (InsightFace buffalo_l `w600k_r50.onnx`, 174 MB, sha256 4c06341c33c2ca1f, run with onnxruntime on CPU, aligned
  with MTCNN's 5 landmarks). Threshold 0.25 from 12,403 different-person pairs of public faces (0.1% exceed 0.191, 0.01% exceed
  0.221); the user's genuine selfie/ID pairs scored 0.30-0.59, different people 0.00-0.21. 20/20 combinations right.
  Thresholds are kept per embedding space and duplicates are stored per space (`consistency.FACE_THRESHOLDS`,
  `tests/test_face_match_thresholds.py`).
- Face-match quality now follows the selfie's quality: a ChatGPT image of the user with a small face (quality 0.37) had been
  approved against the user's own ID; it now abstains and asks for a new selfie.

### ChatGPT images (see the two experiment entries above): not solved
- Both Colab retrains were measured and rejected; the current face head is unchanged. The live challenge is the defence.

### Clean-up
- Deleted 12 unused detector checkpoints and 6 empty entries from the Hugging Face cache (5.36 GB); kept the models the
  product uses, the music project's CLAP model and the sample datasets.
- Removed unused code (commit 4aaf552): the abandoned Kaggle attempt, the superseded Colab voice pipeline (jobs, bootstrap,
  eval_voice, prep_data, train_voice, voice_probe), the rejected robust face-probe experiment, and the old/provisional heads
  `face_probe_v1.json`, `voice_probe_v1.json`, `face_probe_v2_provisional_unverified.json` (all in git history).

### Document checks for any ID card (`idv/workers/idcard.py`, commit f8b2226)
- Aadhaar Secure QR: decode (big decimal -> gzip -> 0xFF fields, JPEG2000 photo, 256-byte signature), verify the RSA-2048
  SHA-256 signature offline against UIDAI's 7 published certificates (`idv/certs/uidai`, uidai.gov.in "Data and Downloads");
  then the signed photo vs the selfie (ArcFace) and the claimed name vs the signed name. Tested with a payload built in
  UIDAI's format and signed with a throwaway key (a one-byte change fails). Not yet tested on a real card: the user's
  whole-card photo of a masked Aadhaar is too low-resolution for the dense QR (about 3 px per module); a close-up of the QR
  or the e-Aadhaar screenshot is needed. The case shows that instruction when an Aadhaar's QR cannot be read.
- Every card, OCR (EasyOCR, CPU, ~4-9 s): document type; Aadhaar Verhoeff check digit; PAN pattern + surname letter;
  driving-licence state/RTO/year pattern and validity date; voter-ID EPIC pattern; claimed name on the card; passport MRZ
  read from the photo. OCR confidence below 0.5 makes a field check "unsure" (never counts against the applicant).
- Rules: UIDAI signature failure -> R1 (renamed "Document integrity"), QR photo mismatch -> R4, number/name contradictions
  -> R6, expired -> R7. Stored checks hold verdicts and masked numbers only.
- On the user's cards: licence detected with a valid number and validity; masked Aadhaar detected; college and other IDs
  have no national format (face match and name checks only).
- Not covered: proving a card without a QR genuine. That needs the issuer (DigiLocker, Parivahan, electoral roll APIs).

### Operations notes
- Colab MCP is registered per project folder; it was added for `C:\Users\bhara\recognize` (local scope). Colab sessions are
  recycled after idling: download results immediately (`google.colab.files.download`).
- New packages: easyocr (installed with --no-deps), zxing-cpp, cryptography.
- HLD document: still not delivered (see the 2026-10-25 entry).

## 2026-10-27: HLD delivered, code audit, all 12 findings fixed
- `HLD.md` (repository root): architecture, data model, state flows, integrations, non-functional aspects, gaps; written from the source.
- Audit (one reviewer on localhost assumed). Fixed, each with a test (`tests/test_unsure_evidence.py`, `tests/test_audit_fixes.py`):
  1. MRZ read by OCR no longer fires R1 when a line is missing or OCR confidence < 0.5 (`passed=None`).
  2. Challenge "could not tell" is not a failure: nothing heard / ASR confidence < 0.5, or a face in < 3 frames. Clear wrong answers still fail R3.
  3. Duplicate search compares identities normalised (`store.identity_key` / `same_identity`): number vs number when both exist, else name.
  4. Face match is weighted by the compared face's own quality (`face.face_quality`), never a default 1.0 when the probe did not run.
  5. A challenge scores one case only (`uploads._used_challenges`); the dashboard clears it after scoring.
  6. Tests for 1-5. 7. One source per threshold (`fusion.MIN_QUALITY`, `quality.MIN_SPEECH_S`). 8. `colab/feat_faces.py` uses
  `idv.workers.face` crops. 9. One `fit` (`colab/voice_ft.py`), one `auc_eer`, one `ece`. 10. Deleted `document.ocr_mrz_lines` and
  `XMODAL.DOB_VS_AGE`. 11. `face.embed(img, obs)` reuses a detection. 12. Silero VAD loaded once (`voice._vad`).
- Behaviour notes: a silent or very noisy replay no longer fires R3 (no challenge evidence instead); a selfie video now gives a face
  match even without the face probe. Still open (HLD §6 gap 10): a face mismatch on a poor selfie fires R4.
- `python -m scripts.pipeline all`: 133 tests pass, dashboard loads, six demo scenarios unchanged.

## 2026-10-27 (later): second audit, 14 findings fixed
See HLD.md §6.2 for the list. Behaviour changes a reviewer will notice: an ID number or MRZ read from the photo that breaks its
check digit is shown for checking by eye instead of firing R1/R6 (a typed MRZ still fires R1); a face mismatch on a poor face no
longer fires R4; photos are shrunk to 1600 px before face detection; "Load models now" really retries. Measured during the audit:
"flux"/"sdxl" in 2% of random 4 MB buffers; two noise-only clips at x-vector cosine 0.995; 9.7 s vs 2.0 s face search (12 MP vs
1600 px, upside down, RTX 2050).
- 2026-10-27: checked the user's sample files (C:\Users\bhara\checkproject) through the upload path. Genuine Bharathraj cases
  approved; impostor and AI cases rejected; one false reject found and fixed (licence name misread, see HLD §6.3). Added rule R9
  (review 40) for check-digit/format failures on numbers read from a photo. The 11 test cases were deleted from data/idv.db
  (backup data/idv.backup-20261027-1216.db). 147 tests pass.
- 2026-10-28: ChatGPT images are named in the explanation ("signed as made with OpenAI ChatGPT") from the C2PA manifest
  (`metadata.C2PA_MAKERS`). Checked on the team's ChatGPT portrait: R2, risk 100, while the pixel detector alone gave p 0.38.
  Copies that lost the label (re-saved, WhatsApp) are not flagged as AI; they were caught by face mismatch or abstained.
  Added the project website in `site/` (npm, Vite, d3): numbers generated by `site/make_data.py` from the reports and the code,
  dashboard screenshots taken by `site/scripts/shots.mjs` from a demo-only database. 148 tests pass.
