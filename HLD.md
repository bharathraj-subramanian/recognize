# High-Level Design: Multimodal Synthetic Identity Verification

**Status:** v1.0 · 2026-10-26 · written from the source in this repository (`app.py`, `idv/`, `colab/`, `eval/`, `scripts/`, `docs/`).
Detailed references: [docs/DATA-MODEL.md](docs/DATA-MODEL.md), [docs/SCHEMA.md](docs/SCHEMA.md), [docs/RLS-POLICIES.md](docs/RLS-POLICIES.md),
[docs/MIGRATIONS.md](docs/MIGRATIONS.md), [docs/SEED-DATA.md](docs/SEED-DATA.md), measured results in [README.md](README.md) and [PROGRESS.md](PROGRESS.md).

---

## 1. Executive summary

### 1.1 What the system does
A reviewer uploads evidence for one applicant (selfie, ID-card photo, selfie video, voice recording, optional MRZ text and claimed
name / document number). The system answers: **is this a real person presenting their own genuine identity, or a synthetic,
forged, replayed or reused one?** It returns a 0–100 risk, a band, the rules that fired, and a short explanation in which every
sentence cites the evidence record it came from. A human reviewer makes the final decision, which is written to an audit log.

It is the "48-hour cut" of a larger architecture (PDF §6.8): a single-process Python app with a Streamlit dashboard and SQLite,
not the full service stack (no capture client, API, Postgres or queue).

### 1.2 Core business logic
1. **Every check writes one evidence record** (`idv.schema.Check`). The dashboard and explanations are built only from these.
2. **Three kinds of evidence**
   - *Artifact detectors*: "is this file synthetic?" (`p_synthetic` + input `quality`), for example a generated face or a cloned voice.
   - *Consistency checks*: "do the pieces agree?" (`passed / expected / observed`), for example MRZ check digits, a UIDAI signature, selfie vs ID
     portrait, spoken digits vs the issued challenge, or duplicate identity.
   - *Rules* R1–R9 that set a minimum risk (a floor).
3. **Fusion in log-likelihood-ratio (LLR) space**: each check contributes a signed LLR (positive = riskier), weighted by
   input quality and clipped to ±4. A trained logistic fuser plus isotonic calibration turns these into risk. A missing modality contributes 0.
4. **Rules run before fusion and can only raise risk.**
5. **Abstain instead of guessing**: fewer than two usable modalities (quality ≥ 0.5 and |LLR| ≥ 0.05) with no rule fired
   gives `insufficient_evidence`, plus a hint about what to add. **Evidence the system could not read is "could not tell"
   (`passed = None`, LLR 0), never a failure.** Rules ignore quality, so this is the only thing that stops poor capture from
   triggering a hard rule. It covers OCR confidence < 0.5 (ID numbers, names, validity, and the MRZ read from a passport photo),
   an MRZ that cannot be parsed, an unreadable Aadhaar QR, a spoken-digit answer where nothing was heard or ASR confidence is < 0.5,
   a head turn with a face in fewer than 3 frames, a face mismatch on a face of quality < 0.5 (selfie or the Aadhaar QR photo), and
   a name line read with confidence < 0.5. An ID number or MRZ read from a photo that breaks its check digit or format fires R9
   (review, 40) instead of a reject; a typed MRZ that fails is R1. A clearly heard
   wrong answer, a face seen not turning, or a good face that does not match still fails.
6. **Bands**: < 30 `approve`, 30–69 `review`, ≥ 70 `reject_recommended`. Nothing is rejected automatically. A person decides.

### 1.3 Attacks covered
| Attack | Main defences (check IDs) |
|---|---|
| AI-generated selfie or video face | `FACE.IMG.GENERATED`, `FACE.VIDEO.TEMPORAL`, `META.PROVENANCE.AI`, R8 |
| Cloned / TTS voice | `VOICE.SPOOF.CLS` (with time spans), R8 |
| Replay of a genuine recording | `XMODAL.CHALLENGE.DIGITS`, `XMODAL.CHALLENGE.HEAD` (fresh random challenge), R3 |
| Someone else's card / swapped portrait | `XMODAL.FACE_MATCH`, `DOC.QR.PHOTO_MATCH`, R4 |
| Edited or forged document data | `DOC.QR.SIGNATURE` (cryptographic proof for Aadhaar), `DOC.MRZ.INTEGRITY` (typed: R1; from a photo: R9), `DOC.ID.NUMBER` (R9) |
| Expired document | `DOC.MRZ.EXPIRY`, `DOC.VALIDITY`, R7 |
| Synthetic identity (one face, many names) | `XMODAL.DUPLICATE` over stored face / voice embeddings, R5 (policy) |

---

## 2. System architecture and module boundaries

### 2.1 Topology
The system has two separate halves that share no running process. They are linked only by small JSON model files
committed to the repository.

```mermaid
flowchart LR
  subgraph OFF["Offline: Google Colab T4 (public data only)"]
    HF[(Hugging Face public datasets)] --> FF[colab/feat_faces.py<br/>colab/feat_voice.py<br/>colab/tamper.py]
    FF --> NPZ[(/content/feats/*.npz<br/>one file per source, resumable)]
    NPZ --> TR[colab/train_faces.py<br/>colab/train_voice_multi.py]
    TR --> HEADS[(face_probe_v2.json<br/>voice_probe_v2.json<br/>+ metrics.txt)]
  end
  subgraph LOCALTRAIN["Offline: local (eval/)"]
    SIM[make_synthetic_cases.py] --> TF[train_fuser.py]
    SMP[(data/eval_samples)] --> ED[eval_detectors.py --calibrate]
    SMP --> TO[train_orientation.py]
  end
  HEADS -- "browser download + sha256 check" --> REPO
  TF --> REPO
  ED --> REPO
  TO --> REPO
  REPO[(eval/*.json<br/>fuser · face_probe · voice_probe<br/>orientation_head · calibration)]

  subgraph ON["Online: one Python process on the laptop (localhost only)"]
    UI[app.py Streamlit] --> VAL[idv/validation.py]
    UI --> UP[idv/uploads.py]
    UP --> PIPE[idv/pipeline.run_case]
    PIPE --> W[idv/workers/*]
    W --> MOD[idv/models.py<br/>lazy model registry]
    PIPE --> RF[idv/rules.py → idv/fusion.py → idv/explain.py]
    RF --> ST[(SQLite data/idv.db)]
    ST --> UI
  end
  REPO --> MOD
  REPO --> RF
  BUNDLE[scripts/make_colab_bundle.py] -. "code only, no data" .-> OFF
```

### 2.2 Online components (`idv/`, `app.py`)

| Layer | Module | Responsibility | Depends on |
|---|---|---|---|
| Presentation | `app.py` | Streamlit pages: **Queue** (cases by risk), **New case** (uploads, live validation, challenge, scoring), **Audit log**; case detail with evidence table, explanation, spans, duplicate links, decision form; model-status panel (`warm_models`) | `idv.store`, `idv.uploads`, `idv.validation`, `idv.session`, `idv.models` |
| Pre-scoring gate | `idv/validation.py` | Per-upload findings (`ok/warn/fail`) with advice: size, sharpness, exposure, face found / count / size, speech length, clipping, video resolution, faces visible, audio track. Predicts usable modalities (`summarize`). Never raises; holds no media, so it is safe to cache (`cached_report`) | `uploads.save_upload`, `quality`, `workers.face`, `workers.voice` |
| Trust boundary | `idv/uploads.py` | Allow-listed extensions and size / duration caps (`LIMITS`), Pillow `verify`, time-limited `ffprobe`, fixed server-side file names, temp dir **always deleted**, challenge-window check (10 min for uploads) | `session`, `pipeline` |
| Challenge | `idv/session.py` | 6 random digits + head direction, HMAC-SHA256-signed token (`IDV_SECRET`), expiry, spoken-number normaliser | — |
| Orchestrator | `idv/pipeline.py` `run_case` | Runs workers per supplied file, each in `guarded()` (time it, retry after a memory error, fall back to CPU, record the failure in `worker_errors`); joins embeddings across modalities; fusion; explanation; persistence | workers, `fusion`, `explain`, `store`, `models` |
| Workers | `idv/workers/face.py` | Rotation-robust detection (EXIF, 45° search, CLIP orientation head, eye-line levelling), ArcFace R50 / FaceNet embeddings, CLIP multi-layer generated-face probe, video frame sampling and head-turn yaw | `models` |
| | `idv/workers/voice.py` | Audio load (soundfile → ffmpeg), Silero VAD, 4 s windowed XLS-R classifier + linear probe, spans, Whisper transcript, WavLM x-vector | `models`, `quality` |
| | `idv/workers/idcard.py` | Aadhaar Secure QR decode + UIDAI RSA signature check (offline certificates), QR photo vs selfie, EasyOCR → document type → number rules (Verhoeff, PAN, DL, EPIC), name vs claim, licence validity, passport MRZ read from the photo | `models.ocr`, `face`, `document` |
| | `idv/workers/document.py` + `idv/mrz.py` | ICAO 9303 TD1 / TD3 parse, 7-3-1 check digits, expiry (an MRZ read from a photo fires R9, review, not R1) | — |
| | `idv/workers/metadata.py` | Declared AI provenance (IPTC/XMP DigitalSourceType, C2PA heuristic, PNG generator parameters, EXIF Software) and EXIF coherence | Pillow |
| | `idv/workers/consistency.py` | Pure functions over precomputed observations: digits, head turn, face match, duplicates; per-embedding-space thresholds | `session` |
| Decision | `idv/rules.py` | `CHECK_TO_RULE` map, rule floors R1–R9, `rule_for` (a check may name its own rule), `strong_detector_hits` | `schema` |
| | `idv/fusion.py` | `Fuser` (sign-split features, fixed prior intercept, non-negative weights, isotonic knots), abstention, bands | `rules`, `eval/fuser.json` |
| | `idv/explain.py` | Templates per check ID, ranked by \|LLR\|, low-quality and rule suffixes, citation validator, abstention hint | `rules`, `fusion` |
| Models | `idv/models.py` | Lazy cached loaders that return `None` on failure (reason in `errors`); device / fp16 / VRAM-tier batch sizes; memory-error classification; CPU fallback; Platt lookup | torch, transformers, onnxruntime, easyocr, faster-whisper |
| Persistence | `idv/store.py` | SQLite `cases`, `decisions`, `audit`, `embeddings`; numpy cosine duplicate search | numpy |
| Quality | `idv/quality.py` | Image q (sharpness, exposure, size) and audio q (speech length, rough SNR) in [0, 1] | OpenCV |

**Boundary rules that hold in the code**
- Workers only *produce* `Check`s; they never fuse, persist or decide. `consistency.py` takes plain values, so it can be tested without models.
- `fusion` and `rules` are pure functions of `list[Check]`. A new check affects the score only through its LLR, a fuser slot, or a `CHECK_TO_RULE` entry.
- Offline code (`colab/`, `eval/`) is never imported by the running app. `eval/` imports `idv/` so that training and runtime share the same
  feature code (for example `fusion.feature_vector` and `face.face_crop` / `cap_crop`), which prevents train/serve drift.

### 2.3 How one case is scored
```mermaid
sequenceDiagram
  actor R as Reviewer
  participant UI as app.py
  participant V as validation
  participant U as uploads
  participant P as run_case
  participant W as workers
  participant D as rules + fusion + explain
  participant S as SQLite
  R->>UI: Issue challenge (optional)
  UI-->>R: digits + head direction (HMAC token)
  R->>UI: upload selfie / ID / video / audio, MRZ, claimed name or number
  UI->>V: validate_media (cached by content)
  V-->>UI: findings, usable modalities (Score disabled on any fail)
  R->>UI: Score case
  UI->>U: run_uploaded_case
  U->>U: verify token age, save to temp dir with fixed names
  U->>P: run_case(paths, challenge, claimed)
  P->>W: face image / video, doc portrait, audio + VAD + ASR + speaker, metadata, MRZ, ID card
  W-->>P: Check[] + embeddings (failures go to worker_errors)
  P->>P: face match (weighted by the quality of the face compared), duplicate search (only with a claimed identity)
  P->>D: evaluate_rules → fuse → build_explanation
  P->>S: save_case + audit "case_scored" {models}, then embeddings
  U->>U: delete temp dir
  UI-->>R: risk, band, rules, cited explanation, evidence table
  R->>UI: verdict + mandatory reason code
  UI->>S: add_decision + audit "decision:<verdict>"
```

---

## 3. Data models and state flow

### 3.1 Domain model (`idv/schema.py`, pydantic v2)
```mermaid
erDiagram
  CHALLENGE ||--o| CASE : "token checked when scoring (not stored)"
  CASE ||--|{ CHECK : contains
  CHECK ||--o{ SPAN : "flagged time ranges"
  CASE ||--o{ EXPLANATION_LINE : contains
  EXPLANATION_LINE }o--|{ CHECK : cites
  CASE ||--o{ DECISION : "reviewer verdicts"
  CASE ||--o{ AUDIT : events
  CASE ||--o{ EMBEDDING : "face / voice vectors (claimed identity only)"
```

| Entity | Key fields | Stored in |
|---|---|---|
| **Challenge** | `session_id`, `digits` (6), `head_direction`, `issued_at`, `token` (base64 body + HMAC) | not stored; held in Streamlit session state |
| **Case** | `case_id` (`c_` + 8 hex), `risk` (int or null), `band`, `modalities_used`, `checks`, `rules_fired`, `explanation`, `timings_ms`, `claimed`, `worker_errors`, `created_at` | `cases.body` as JSON, plus `risk` / `band` / `created_at` columns |
| **Check** | `check_id`, `modality` (may be compound, e.g. `face+document`), `kind` (`artifact` / `consistency` / `rule`), `p_synthetic`, `quality`, `llr_contribution`, `passed` (True / False / None), `expected`, `observed`, `spans`, `model_version`, `detail` | inside the Case |
| **ExplanationLine** | `text`, `cites[]` (must be existing check IDs) | inside the Case |
| **Decision** | `verdict` (approve / reject / escalate), `reason_code` (required), `note`, `reviewer`, `at` | `decisions` |
| **Audit event** | `at`, `actor`, `action` (`case_scored`, `decision:*`), `case_id`, `detail` (model versions or reason) | `audit` |
| **Embedding** | `case_id`, `kind` (`face_arcface` / `face` / `voice`), `identity` (`store.identity_key`: `NUMBER\|NAME`, upper-cased, spaces collapsed), `vec` (float32, L2-normalised) | `embeddings` |

**Identity matching for duplicate search** (`store.same_identity`): two cases are the same claimed identity when both have a
document number and the numbers are equal, or, when either case has no number, when the names are equal. So "anna eriksson" and
"Anna Eriksson", or a later application that adds a number, are the same person. One face under two different document numbers is
still a duplicate (R5). Rows stored before this format (a bare number or name) are compared as both.

**Check catalogue** (IDs are kept in step across `rules.CHECK_TO_RULE`, `explain.TEMPLATES` and the fuser slots):

| Modality | Check ID | Kind | Rule on `passed=False` | Fuser slot |
|---|---|---|---|---|
| face | `FACE.IMG.GENERATED` | artifact | R8 if p ≥ 0.9 and q ≥ 0.7 | yes |
| face_video | `FACE.VIDEO.TEMPORAL` | artifact | R8 | yes |
| voice | `VOICE.SPOOF.CLS` | artifact | R8 | yes |
| document | `DOC.MRZ.INTEGRITY` / `DOC.QR.SIGNATURE` | consistency | R1 (85) | MRZ only |
| metadata | `META.PROVENANCE.AI` | consistency | R2 (90) | yes |
| voice/face_video + session | `XMODAL.CHALLENGE.DIGITS` / `.HEAD` | consistency | R3 (80) | digits only |
| face + document | `XMODAL.FACE_MATCH` / `DOC.QR.PHOTO_MATCH` | consistency | R4 (85) | face match only |
| session | `XMODAL.DUPLICATE` | consistency | R5 (70, policy) | yes |
| document | `DOC.QR.FIELDS`, `DOC.FIELD.NAME_VS_CLAIM` | consistency | R6 (70) | no |
| document | `DOC.ID.NUMBER`, and `DOC.MRZ.INTEGRITY` read from a photo | consistency | R9 (40, review) | MRZ only |
| document | `DOC.MRZ.EXPIRY`, `DOC.VALIDITY` | consistency | R7 (60) | no |
| metadata | `META.EXIF.COHERENCE` | consistency | — | no |

Checks without a fuser slot act only through their rules: a failure raises the floor, but a pass does not lower the score.

### 3.2 Scoring maths (`idv/fusion.py`)
```
feature_i   = q_i · clip(LLR_i, −4, +4), split into [positive part | negative part] per slot
raw         = sigmoid(b0 + Σ w·feature)      b0 fixed = logit(training prior); w ≥ 0, L2 pull toward 1
risk        = round(100 · isotonic(raw))     knots cal_x / cal_y in eval/fuser.json
risk        = max(risk, max floor of rules fired)
band        = approve < 30 ≤ review < 70 ≤ reject_recommended
abstain     ⇔ |usable modalities| < 2 and no rule fired   (usable: q ≥ 0.5 and |LLR| ≥ 0.05; "session" is not a modality)
```
Splitting by sign lets "detector fired" carry strong weight while "detector saw nothing" is only weak reassurance. A
non-negative weight means evidence pointing to synthetic can never lower risk.

### 3.3 Case state flow
`Case.status` is always `completed`: scoring is synchronous and in-process. The real lifecycle lives in the UI and the database:

```mermaid
stateDiagram-v2
  [*] --> Drafting: New case page
  Drafting --> Drafting: upload → validate_media (ok / warn / fail)
  Drafting --> ChallengeIssued: Issue challenge (optional)
  ChallengeIssued --> Drafting
  Drafting --> Blocked: any file fails, or no evidence (Score disabled)
  Blocked --> Drafting: replace the file
  Drafting --> Scoring: Score case
  Scoring --> Drafting: UploadError (expired challenge, bad file) - nothing saved
  Scoring --> Scored: run_case + save_case + audit
  Scored --> Abstained: band = insufficient_evidence (hint lists what to add)
  Scored --> Banded: approve / review / reject_recommended
  Abstained --> Decided: reviewer verdict + reason
  Banded --> Decided: reviewer verdict + reason
  Decided --> Decided: further decisions append (history shown)
```

### 3.4 Offline model lifecycle (training, evaluation, release)
There is no job runner or registry service. Each head goes through the same fixed, scripted steps:

```mermaid
stateDiagram-v2
  [*] --> Bundled: scripts/make_colab_bundle.py (code + JSON only, sha256)
  Bundled --> Extracting: colab/feat_*.py streams public datasets
  Extracting --> Extracting: per-source .npz written; finished sources skipped on rerun
  Extracting --> Training: colab/train_*.py
  Training --> Evaluated: dev folds choose settings · SEALED source measured once · metrics.txt
  Evaluated --> Shipped: copied to eval/*.json by browser download + sha256 match, committed
  Evaluated --> Rejected: worse than the current head (kept in git history and PROGRESS.md)
  Shipped --> [*]: picked up on the next model load
```

| Artifact | Produced by | Read by | Version guard |
|---|---|---|---|
| `eval/face_probe.json` (v2: CLIP layers, mean / std / coef / Platt) | `colab/train_faces.py` | `face.load_probe` | `version` field picks the v1 or v2 feature recipe; no file means no `FACE.IMG.GENERATED` check |
| `eval/voice_probe.json` | `colab/train_voice_multi.py` | `voice.load_probe` | ignored unless `model` equals the loaded classifier id |
| `eval/orientation_head.json` | `eval/train_orientation.py` | `face.load_orientation_head` | without it, detector confidence is used instead |
| `eval/calibration.json` (Platt a, b) | `eval/eval_detectors.py --calibrate` | `models.calibration` | used only when `model` matches; skipped when the voice probe is active |
| `eval/fuser.json` | `eval/train_fuser.py` (simulated composed cases) | `fusion.load_fuser` | without it, an untrained unit-weight fuser is used |
| `eval/reports/*` | each script | people | metric text, reliability plot, benchmark JSON |

Evaluation discipline (in the scripts): splits by speaker or source, leave-one-generator / dataset / source-out dev folds, one **sealed**
set never used for selection (DALL-E 2 vs IMDB or GPT-image-2 for faces, ASVspoof5 for voice, Flux edits for tamper), and a fixed 0.5 cut-off.

---

## 4. Integration points and external dependencies

### 4.1 Runtime models (downloaded once to local caches; ids can be overridden with `IDV_<KEY>`)
| Purpose | Model | Runs on | Licence note |
|---|---|---|---|
| Face detection + landmarks, fallback embeddings | facenet-pytorch MTCNN + InceptionResnetV1 (VGGFace2) | GPU / CPU | MIT code; check the VGGFace2 terms |
| Face match / duplicates | InsightFace ArcFace R50 `w600k_r50.onnx` (`models/` or HF mirror) | CPU, onnxruntime | **non-commercial** |
| Generated-face and orientation features | `openai/clip-vit-large-patch14` (frozen) | GPU fp16 | MIT |
| Voice spoof | `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` + probe | GPU fp16 | Apache-2.0 |
| Speaker embedding | `microsoft/wavlm-base-plus-sv` | GPU / CPU | MIT |
| Spoken digits | faster-whisper `base` (CUDA on Linux, CPU int8 on Windows) | CPU locally | MIT |
| VAD | Silero VAD (energy-gate fallback) | CPU | MIT |
| OCR | EasyOCR English | CPU | Apache-2.0 |

### 4.2 Other integrations
| Integration | Direction | Details |
|---|---|---|
| UIDAI public certificates | local files | 7 certificates in `idv/certs/uidai`; offline RSA-2048 / SHA-256 PKCS#1 v1.5 check (`cryptography`); no network call |
| QR decoding | library | `zxing-cpp` with OpenCV perspective-warp, enlarge and binarise variants |
| ffmpeg / ffprobe | subprocess | duration probe (15 s timeout), audio decode (120 s), codec round trips for training |
| Hugging Face Hub | outbound, download only | model weights at runtime; public datasets in Colab only |
| Google Colab (T4) via `colab-mcp` | manual | training and evaluation on public data only; code goes in through the bundle, results come back by browser download + sha256 |
| SQLite | local file | `data/idv.db` (`IDV_DB` override, `:memory:` in tests) |

**Configuration**: `IDV_SECRET` (HMAC key, dev default), `IDV_DB`, `IDV_FUSER`, `IDV_DEVICE`, `IDV_FP32`, `IDV_BATCH_<TASK>`, `IDV_ASR_DEVICE`,
`IDV_<MODEL>` ids. `.streamlit/config.toml` binds to `localhost`, caps uploads at 100 MB and turns off usage stats.

**Not integrated**: issuer APIs (DigiLocker, Parivahan, electoral roll), a capture client, any HTTP API, object storage, a queue.

---

## 5. Non-functional aspects

### 5.1 Error handling and fault tolerance
| Failure | Behaviour | Where |
|---|---|---|
| Missing package, download or weights | the loader returns `None` and records the reason; that modality is absent; the dashboard shows it | `models._load`, `warm_models` |
| GPU / RAM out of memory | not cached (so it can be retried); the step frees the CUDA cache and retries, then switches the process to CPU and retries; a step that still fails is listed in `Case.worker_errors` and shown to the reviewer | `pipeline.guarded`, `models.use_cpu` |
| Partial warm-up failure | `warm_models.clear()` so the next click retries | `app.py` |
| Bad or oversized upload | `UploadError` with a safe message; nothing saved | `uploads.save_upload` |
| Validation crash | becomes a `warn` finding; scoring may still work | `validation.validate_media` |
| Too little speech (< 2 s) | no voice check; the case says how much speech was found | `pipeline`, `voice.analyze_voice` |
| Unsure OCR or unreadable QR | `passed=None`, LLR 0, with an instruction (for example "upload a close-up of the QR") | `idcard` |
| MRZ OCR missed a line, or read it unsurely | `passed=None`, LLR 0; the reviewer can type the lines to check them | `document.analyze_document` |
| Nothing heard, or low ASR confidence | digits check `passed=None`; a clearly heard wrong answer still fails (R3) | `consistency.check_digits` |
| Face in fewer than 3 video frames | head-turn check `passed=None`; a face seen not turning still fails (R3) | `face.head_turn_direction`, `consistency.check_head_turn` |
| Generated-face check could not run (no probe, CLIP failed) | face match still weighted by the face's own quality (`face.face_quality`: crop sharpness × face size × detector confidence), never by a default of 1.0 | `pipeline.run_case` |
| Unexpected error while scoring | generic message, no stack trace, nothing saved | `app.py` |
| Explanation not backed by a check | sentence dropped | `explain.validate_explanation` |
| Training job crashes or runtime recycled | per-source `.npz` outputs are resumable (finished sources skipped); a corrupt sample is skipped, not fatal | `colab/feat_*.py` |

### 5.2 Latency and throughput
- **Measured on an RTX 2050 (4 GiB)** (`eval/reports/benchmark_local_*.json`): CLIP 48 crops/s (1.13 GB VRAM), XLS-R 36 windows/s (1.18 GB),
  MTCNN 27 images/s, WavLM 0.56 GB, Whisper on CPU about 0.7 s per 10 s of audio. Model load times are 1–17 s each.
- **End to end**: the first case takes about 36 s (about 22 s of that is model loading; "Load models now" warms them up first). OCR adds
  4–9 s per ID card on CPU. A rotated face costs at most 8 MTCNN + 8 CLIP passes (about 0.5–1 s). Per-stage timings are stored in `Case.timings_ms`.
- **Batching**: batch sizes come from VRAM tiers (`models.batch_size`: laptop CLIP 8 / voice 4, T4 64 / 48) and fp16 halves memory. Voice
  windows are batched only with windows of the same length, so padding never changes a score.
- **Caching**: models load once per process (`_cache` and `st.cache_resource`); validation is cached by file content (`st.cache_data`, 16 entries, 1 h).

### 5.3 Scaling strategy
The current build is single-user and single-process by design. Its limits and the path beyond them:

| Concern | Today | Path (from docs/MIGRATIONS.md and docs/RLS-POLICIES.md) |
|---|---|---|
| Concurrency | Streamlit process, synchronous `run_case` | API in front of stateless GPU workers fed by a queue; `run_case` is already a pure function of its inputs |
| Duplicate search | full numpy scan of `embeddings` | pgvector `vector(512)` with an ANN index |
| Storage | SQLite, `body` as JSON text, no foreign keys or indexes | Postgres `JSONB`, generated `risk` / `band` columns, foreign keys, Alembic migrations |
| Media | deleted after scoring | object storage with a TTL and signed `artifact_url` |
| Offline compute | one Colab T4, manual steps | the same scripts; outputs are already per-source and resumable |

### 5.4 Security, privacy and audit
- **Trust boundary**: allow-listed extensions, size and duration caps, decode checks, fixed file names, temp directories always removed,
  subprocess timeouts. ffmpeg is **not** sandboxed, so the app must stay on localhost (which the config enforces).
- **Replay defence**: HMAC-signed challenge with constant-time comparison and expiry (30 s by design, 10 min window for uploads).
  A challenge scores **one case only** (`uploads._used_challenges`, per process: scoring again with it says "already used for case …"), so an answer
  recorded for one case cannot pass another.
- **Data minimisation**: raw media is deleted after scoring. Document checks keep verdicts and masked numbers only (nothing read from a card's
  text or QR is stored: name, address, photo or full number). Embeddings are stored only when a name or number is claimed. Only public data goes to Colab.
- **Audit**: every scoring writes `case_scored` with the model versions used; every decision writes `decision:<verdict>` with a reason code that is mandatory.
  The audit log is visible in the dashboard.
- **Not yet in place** (documented in `docs/RLS-POLICIES.md`): authentication (the reviewer name is free text), append-only enforcement for
  `decisions` / `audit`, encryption at rest, a retention job, and a non-default `IDV_SECRET`. **Do not load real biometric data into this build.**

### 5.5 Modularity and testability
- Adding a check means a worker that returns a `Check`, a template in `explain.TEMPLATES`, and optionally a rule in `CHECK_TO_RULE` and a slot in
  `make_synthetic_cases.py` (then retrain the fuser). The orchestrator only needs one `guarded(...)` call.
- Swapping a model is done through environment variables. Heads refuse to load against a different backbone (`voice_probe.model` check).
- 22 test modules / 133 tests, all passing on 2026-10-27 (`python -m scripts.pipeline all`: compile, tests, headless dashboard load, six demo
  scenarios): MRZ vectors, rules, abstention, explanation citations, sessions, uploads, validation, ID-card logic (Verhoeff, QR signature with a
  throwaway key), memory recovery, rotation, thresholds, unsure evidence never firing a rule (`tests/test_unsure_evidence.py`), and one
  real-file end-to-end case.

---

## 6. Known gaps and risks

| # | Gap / risk | Impact | Notes |
|---|---|---|---|
| 1 | Fuser trained on **simulated** composed cases | weights and calibration have no real-world meaning | retrain on labelled real cases; reviewer decisions are meant to become labels |
| 2 | Weak, narrow detectors | the face probe misses unseen GAN families (StyleGAN1 fold AUC 0.40) and ChatGPT edits of real photos; voice falls to 72–82% on an unseen dataset | the live challenge is the defence for ChatGPT edits; recalibrate thresholds per deployment |
| 3 | Defined but never produced: `DOC.TAMPER.MAP` | a fuser slot and template exist but no worker emits it (it exists only in simulation and demos) | the tamper detector was trained and rejected (AUC 0.48 on documents) |
| 4 | (resolved) the unused PaddleOCR `ocr_mrz_lines` and the never-produced `XMODAL.DOB_VS_AGE` were deleted | — | MRZ is read by EasyOCR in `idcard.analyze_card` |
| 5 | Aadhaar QR signature tested only on a self-built payload | a real-card failure mode may be untested | needs a close-up QR or e-Aadhaar sample |
| 6 | Non-Aadhaar cards cannot be proven genuine offline | consistency checks only catch careless forgeries | issuer APIs needed |
| 7 | No auth, no RLS, dev HMAC secret, unsandboxed ffmpeg | unsafe beyond localhost prototyping | see §5.4 |
| 8 | Licences | ArcFace weights are non-commercial; several datasets are NC or research-only | see the README licence register |
| 9 | (resolved) doc drift in `docs/SCHEMA.md` and the `models.calibration` docstring | — | — |
| 10 | (resolved) a face mismatch on a poor face fired R4 | — | `passed=None` below quality 0.5 (§6.2 #5) |

### 6.1 Code audit, 2026-10-26
A full read of the repository found the issues below; all 12 are fixed, with tests (`tests/test_unsure_evidence.py`, `tests/test_audit_fixes.py`). Load assumed: one reviewer on localhost, one case at a time.

| # | Finding | Status |
|---|---|---|
| 1 | An MRZ read by OCR from a passport photo fired R1 (risk ≥ 85) when OCR missed a line or misread a digit at low confidence | **fixed**: `document.analyze_document` gives `passed=None` for an unparseable shape or OCR confidence < 0.5 |
| 2 | "Could not see / hear" counted as a failed challenge (R3): ASR heard nothing, or a face in < 3 frames | **fixed**: `check_digits` / `check_head_turn` give `passed=None`; clear wrong answers still fail |
| 3 | The same person was flagged as a synthetic identity (R5) for a differently written name, or for adding a document number later | **fixed**: `store.identity_key` / `same_identity` |
| 4 | The face match got full trust (q = 1.0) whenever the generated-face check did not run (video selfie, missing probe, CLIP failed) | **fixed**: `face.face_quality`, carried with the embedding in `run_case` |
| 5 | A challenge stays in the session after scoring, so the next case reuses the same digits for up to 10 min | **fixed**: single-use challenges in `uploads.run_uploaded_case` (`tests/test_uploads.py`); the dashboard clears it after scoring |
| 6 | No test ensured that unsure evidence never fires a rule | **fixed**: `tests/test_unsure_evidence.py` (9 tests) |
| 7 | The same thresholds are defined in several places (quality 0.5 in `fusion`, `validation`, `explain`; 2 s of speech in `voice`, `validation`, `quality`) | **fixed**: `fusion.MIN_QUALITY` and `quality.MIN_SPEECH_S`, imported everywhere else |
| 8 | The training face crop (`colab/feat_faces.py`) is a copy of `face.square_crop` / `cap_crop` | **fixed**: `feat_faces.py` imports them |
| 9 | `fit()` copied 3× in `colab/`, `auc_eer` and `ece` 2× each | **fixed**: `colab/voice_ft.fit` and `auc_eer`, `eval/train_fuser.ece` (`tests/test_colab_voice_ft.py`) |
| 10 | Dead code: `document.ocr_mrz_lines`, the `XMODAL.DOB_VS_AGE` rule and template | **fixed**: deleted, and the `models.calibration` docstring corrected |
| 11 | Selfie face detection runs twice per case (`analyze_face_image` → `embed` re-detects) | **fixed**: `embed(img, obs)`; the video path reuses the best frame's `FaceObs` too |
| 12 | The Silero VAD model reloads on every `speech_segments` call | **fixed**: `voice._vad` (`functools.lru_cache`) |

### 6.2 Second code audit, 2026-10-27
A second full read, including the fixes of §6.1, found 14 issues; all are fixed, with tests (`tests/test_unsure_evidence.py`,
`tests/test_audit_fixes.py`, `tests/test_idcard.py`). Measured where a measurement was possible.

| # | Finding | Fix |
|---|---|---|
| 1 | The name check glued words across OCR lines (`INDIAANNA`), so a name on its own line scored 0.73 and fired R6 | words split on any non-letter (`idcard._words`) |
| 2 | The AI-provenance check searched the compressed pixels: "flux"/"sdxl" appear by chance in 2% of 4 MB files, so ~2% of genuine C2PA-signed photos fired R2 | only metadata is searched (`metadata.metadata_bytes`: JPEG segments before the scan, PNG chunks other than image data) |
| 3 | Audio with no speech was stored as a voice; two noise-only clips match at cosine 0.995, firing R5 between different people | the speaker embedding is taken only when the voice check ran |
| 4 | Identities differed by spaces, dashes, dots or word order, and rows stored before `identity_key` never matched | `store._num` / `_name`; old rows match either field; nothing comparable is not a second identity |
| 5 | A mismatch on a poor selfie (or the 60×80 px QR photo, quality hard-coded 1.0) fired R4 and skipped abstention | `passed=None` below quality 0.5; the QR photo uses its measured face quality |
| 6 | Names failed on initials ("BHARATHRAJ S" vs "Bharathraj Subramanian": 0.69) and the PAN surname letter depended on typed word order | an initial matches any word with that letter; the PAN letter may be any claimed word's initial |
| 7 | A correct answer with extra words ("going to read …" adds a 2) or in Devanagari digits failed R3 | `expected in observed`; any script's digits are normalised |
| 8 | The MRZ check stored the document number, birth date and surname read from the card | `detail` keeps the check results only |
| 9 | One misread character in an OCR'd number or MRZ fired R1/R6 | a failure on a photo reading is "could not tell" (shown for the reviewer); the MRZ is judged with its own lines' confidence; a typed MRZ keeps full force |
| 10 | Scoring again after a case silently dropped the challenge (§6.1 #5 cleared it) | the dashboard keeps it; the single-use check answers "already used" |
| 11 | "Load models now" could not retry: Streamlit cached the failure, and a failed download stayed `None` | not st-cached; `models.forget_failures()` before loading |
| 12 | The face search took 9.7 s on an upside-down 12 MP photo, in validation and again in scoring | photos are shrunk to 1600 px first (`face.MAX_SIDE`) |
| 13 | Unreachable options: `printed_fields` / `DOC.FIELD.MRZ_VS_VISUAL`, `image_path`, `age_gap_years` | deleted |
| 14 | The photo was decoded again after the face was found | `classify_generated` and `analyze_face_image` reuse `obs.image` |

### 6.3 Follow-up, 2026-10-27 (tested on the user's sample files)
- A genuine driving licence fired R6: OCR read "VIJAY P G" as "VUAY P G" with 0.47 confidence, but the name was judged with the
  card's median (0.76). The name is now judged with the confidence of the line that resembles the claimed name (similarity
  >= 0.6, `idcard.NAME_LINE_MIN`); an unrelated smudged line cannot excuse a clearly printed different name.
- §6.2 #9 made a failed check digit on a number read from a photo "could not tell", so a crude fake was only flagged. It now fires
  the new rule **R9** (risk floor 40 = review): a person checks it; a genuine card with one misread character is not rejected.
- ChatGPT images: the provenance check now names the maker found in the C2PA manifest (`metadata.C2PA_MAKERS`: OpenAI ChatGPT,
  Adobe Firefly, Midjourney), and the explanation says "signed as made with OpenAI ChatGPT". A copy that lost its label is
  not flagged as AI by any check; the face match and the live challenge are the defence there (see §6 gap 2).
- The project website lives in `site/` (npm, Vite, d3). Its numbers are generated from the reports and the code by
  `site/make_data.py`, so the site cannot drift from the system it describes.
