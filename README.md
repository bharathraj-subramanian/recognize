# Multimodal Synthetic Identity Verification — 48-hour cut

Layered evidence fusion: per-modality checks + cross-modal consistency checks (with a random challenge)
-> quality-weighted LLR fuser -> 0-100 risk, rules R1-R9, abstention, and a reviewer dashboard where every
explanation sentence cites a check ID. See `PROGRESS.md` for status, decisions and next steps.

## Setup (Windows, Python 3.12)
```
python -m venv .venv
.venv\Scripts\pip install torch==2.6.0 torchvision==0.21.0 torchaudio --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install --no-deps facenet-pytorch easyocr      # --no-deps: both would otherwise replace the CUDA torch
.venv\Scripts\pip install python-bidi shapely pyclipper scikit-image   # easyocr's own dependencies
```
First use downloads models into the usual caches (once): CLIP ViT-L/14, the XLS-R voice classifier, WavLM, Whisper base,
EasyOCR (~94 MB in `~/.EasyOCR`) and ArcFace (174 MB; put `w600k_r50.onnx` in `models/` to skip the download).
The small trained heads (`eval/face_probe.json`, `eval/voice_probe.json`, `eval/orientation_head.json`, `eval/fuser.json`)
and UIDAI's public certificates (`idv/certs/uidai`) are in the repository.

## Run
```
.venv\Scripts\python -m scripts.pipeline app        # dashboard on http://localhost:8501 (click "Load models now" first)
.venv\Scripts\python -m eval.train_fuser            # retrains eval/fuser.json, writes eval/reports/
.venv\Scripts\python -m eval.seed_demo              # six demo scenarios into data/idv.db
.venv\Scripts\python -m pytest tests
.venv\Scripts\python -m scripts.add_reviewer <name>   # reviewer account; once one exists the dashboard asks for a login
.venv\Scripts\python -m scripts.retention --days 30   # delete cases and their face/voice vectors older than 30 days
.venv\Scripts\python -m eval.field_eval <manifest.csv>  # labelled real-file evaluation: false accepts / false rejects
```

## Docker
```
set IDV_SECRET=<python -c "import secrets; print(secrets.token_hex(32))">
docker compose up --build          # http://localhost:8501, GPU if the NVIDIA runtime is available
docker build -t recognize-idv:cpu --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .   # CPU-only image
```
The image holds the app only: no database, no samples, no model weights. Weights are downloaded on first use into the
`idv-cache` volume (the ArcFace weights are non-commercial, so they are not redistributed in the image; copy
`w600k_r50.onnx` into the `idv-models` volume to skip that download). Cases and reviewer accounts live in `idv-data`.
The port is published on 127.0.0.1 only: there is no TLS. Package versions are pinned in `docker/constraints.txt`.
Add a reviewer inside the container with `docker compose exec dashboard python -m scripts.add_reviewer <name>`.

## One command for everything
```
.venv\Scripts\python -m scripts.pipeline all        # compile + full test suite + dashboard load + demo scenarios (throwaway database)
.venv\Scripts\python -m scripts.pipeline check      # compile + tests only
.venv\Scripts\python -m scripts.pipeline app        # dashboard on localhost only
.venv\Scripts\python -m scripts.pipeline demo       # seed the six demo scenarios into data/idv.db
.venv\Scripts\python -m scripts.pipeline bundle     # pack the code for Colab (dist/colab_bundle.zip + checksum)
```
Steps run in the order given and the first failure stops the run with a non-zero exit code.

## What a case runs
`run_case(selfie_path=..., doc_image_path=..., video_path=..., audio_path=..., challenge_digits=..., challenge_direction=..., claimed=...)`
(the dashboard's New case page calls it with the uploads) runs:
- **Face:** MTCNN detection with rotation search (any angle), frozen CLIP ViT-L/14 multi-layer probe (generated-face score),
  ArcFace R50 embeddings for selfie-vs-ID match and duplicate search (FaceNet VGGFace2 as fallback), temporal check for video.
- **Voice:** Silero VAD, XLS-R spoof classifier + linear probe, faster-whisper for the spoken challenge digits, WavLM speaker embedding.
- **Document:** Aadhaar Secure QR signature (UIDAI certificates), OCR-based ID-number rules / name / validity for any card,
  passport MRZ check digits (read from the photo or typed), ID-card portrait vs selfie.
- **Metadata:** declared AI provenance (C2PA / generator tags), EXIF coherence.
- **Cross-modal:** challenge digits and head turn, face match, duplicate identity (only when a name or ID number is claimed).
Then rules R1-R9 set risk floors, the LLR fuser scores the rest, and fewer than two usable kinds of evidence abstains.

Each case in the dashboard also shows **whether the evidence agrees** (a graph and table of every link: selfie and ID photo,
claimed name and document, document integrity and validity, face and voice authenticity, live challenge, earlier cases, each
marked consistent, conflict, inconclusive or not checked), the **document assurance** kept as three different statements
(cryptographically verified by the UIDAI signature; consistency checks passed; checks failed; visual tampering is not
assessed), the **challenge timeline** (requested against observed), and a **downloadable evidence report** (Markdown) with
the score, every check, missing or inconclusive evidence, the recommended next step and the reviewer decisions. The
**Attack lab** page shows the labelled field evaluation; the **Identity network** page links stored cases that share a face
or voice, red when the claimed identities differ (a lead for the reviewer, not proof).
Re-measure the detectors with `python -m eval.fetch_samples && python -m eval.eval_detectors`.

## Robustness behaviour
- **Low memory (4 GB GPU, 8 GB RAM laptops):** weights load in fp16; a model load or step that runs out of GPU memory or RAM
  is retried, then the process falls back to the CPU; a check that still cannot run is listed on the case, never silently dropped.
- **Uploads:** JPG/PNG images; WAV, FLAC, MP3, M4A, OGG, WEBM, AAC, OPUS and AMR audio (phone recorders); size and length limits
  are enforced, and recordings with under 2 s of speech are reported as such.
- **Abstention says what is missing:** an undecided case lists the evidence to add (selfie, ID photo, voice/video) or asks for
  a new selfie when the face is too small or unclear (quality below 0.5).
- **Selfie quality gates the face match:** a poor selfie (e.g. a small face in a downloaded or generated picture) cannot count as
  strong evidence just because it resembles the ID photo.
- **Duplicates need a claimed identity:** without a name or ID number there is nothing to compare, so a person re-submitting
  their own photos is never flagged as a "synthetic identity", and no face vector is stored for such a case.
- **Inconclusive AI-image scores:** a face score between 0.3 and 0.7, or from an input of quality below 0.5, counts neither
  for nor against (the detector loses its cues on degraded copies: pooled AUC 0.84 clean, 0.63 degraded on held-out
  generator families), and the explanation says the detector was inconclusive.
- **Live capture:** the New case page can take the selfie with the browser's camera and record the spoken challenge digits with
  the microphone. The head turn still needs an uploaded video. Every challenge is fresh, signed, valid 10 minutes, single use.
- **Reviewer accounts:** `python -m scripts.add_reviewer <name>` stores a salted PBKDF2-SHA256 hash in `data/reviewers.json`
  (git-ignored). Once an account exists the dashboard requires a login, slows down repeated failures, and records logins,
  failed logins and every decision under the signed-in name in the audit log. Without accounts it warns that it is open.
- **Retention:** `python -m scripts.retention --days N` (or `--case <id>` for one person's request) deletes case records and
  their face and voice vectors; decisions and the audit log are kept, and the deletion is audited.
- **Privacy:** uploads are deleted after scoring; the database keeps check verdicts, masked document numbers and embeddings for
  claimed identities only; nothing read from an ID card's text or QR (name, address, photo, full number) is stored.

## Measured results (details and caveats in `PROGRESS.md` and `eval/reports/`)
- **Any angle:** faces are found and turned upright from EXIF tags, quarter turns and 45-degree steps (an orientation head picks the
  upright reading, then the eye line levels it). 316 held-out faces x 10 angles (0 to 270, upside-down included): **96.5-98.7% at every
  angle**, 97.8% overall (`eval/reports/orientation_metrics.txt`).
- **Voice under real-world audio (previous head, in git history):** a probe on frozen XLS-R features, trained on clean, noisy
  and codec-degraded audio from 2 datasets. Held-out speakers of those datasets,
  24 conditions (clean, AAC, MP3, Opus 12 kbps, mu-law, 10 dB noise, two unseen codecs): **90.2-98.9% accuracy, 21 of 24 at 95% or more**;
  the original model scored 47.6-94.7% on the same audio (`eval/reports/voice_probe_metrics.txt`). Windows' built-in speech engine,
  which it never saw, is flagged on 18 of 18 clips, clean and compressed.
- **Voice on a dataset it never saw:** the shipped voice head is trained on 6 public anti-spoofing datasets (English and Portuguese,
  clean and codec-compressed attacks). On sealed ASVspoof5: **77.2% mean accuracy over 8 audio conditions, AUC 0.92** (the original
  model: 69.6%). A head trained on only 2 datasets does as well there (80.1%), so the extra data buys coverage of those attack types,
  not better generalisation (`eval/reports/voice_multi_metrics.txt`).
- **Selfie vs ID-card face match:** ArcFace R50 (InsightFace buffalo_l, run with onnxruntime; place `w600k_r50.onnx` in
  `models/` or it is fetched from the HF mirror). Threshold 0.25, set above the 1-in-10,000 score of 12,403 different-person
  pairs (0.22). On 20 labelled real selfie/ID combinations of three people it got 20/20 right; the previous FaceNet model
  accepted two different-person pairs (0.42 and 0.46) and rejected one genuine pair. Without the ArcFace file it falls back
  to FaceNet with its own threshold.
- **Document checks, any card** (`idv/workers/idcard.py`, run on the uploaded ID photo):
  - *Aadhaar Secure QR*: the QR payload is verified offline against UIDAI's published RSA-2048 certificates
    (`idv/certs/uidai`, from uidai.gov.in "Data and Downloads"). This is proof: changing the name, number or photo breaks the
    signature (tested with a tampered payload). The photo signed into the QR is compared with the selfie, and the claimed name
    with the signed name. Dense QRs need a close-up photo of the QR (or the e-Aadhaar); a whole-card phone photo usually
    cannot be decoded, and the case then says so instead of counting it either way.
  - *Every card, by OCR (EasyOCR)*: document type, then the ID-number rules (Aadhaar Verhoeff check digit, PAN pattern and
    surname letter, driving-licence state/RTO/year pattern, voter-ID EPIC pattern), the claimed name printed on the card, and
    the validity date. Passport MRZ lines are read from the photo and their check digits verified. When OCR confidence is
    below 0.5 a field check is marked unsure and never counts against the applicant. A number or MRZ read from the photo that
    breaks its check digit or format fires R9 (review, risk 40), not a reject: one misread character does that as surely as a
    crude fake, so a person checks it by eye or types the MRZ (a typed MRZ that fails is R1). The name is judged with the
    confidence of the line it was read from, when that line resembles the claimed name. On the user's 4 real cards: licence
    detected with a valid number and date; masked Aadhaar detected (QR not readable from that photo); college/other IDs
    have no national format, so only the face match and name checks apply.
  - Only Aadhaar can be *proven* genuine offline. For the other cards these are consistency checks: they catch expired
    cards and someone else's card (name), show a suspicious number for the reviewer to check, not a careful forgery that keeps a valid-looking number. Production
    systems close that gap by asking the issuer (DigiLocker, Parivahan, the electoral roll), which needs registered API access.
- **AI-generated faces:** a probe on five intermediate CLIP layers, trained on 9 public real and generated face sources (clean and
  degraded copies). Sealed test on a generator and real set it never saw (DALL-E 2 vs IMDB): **AUC 0.965, 90.8% accuracy, 8% of real
  faces flagged**; 89.9% on degraded copies. Local labelled samples: 0% of real faces flagged (the previous probe flagged 54%).
  It does not generalise to every unseen generator family (a held-out StyleGAN1 fold scores AUC 0.40).
- On a dataset it never saw, voice accuracy is 72-82% per condition, well below the 90-99% seen on new speakers of known datasets;
  the score ranks well (AUC 0.92) but the fixed cut-off does not transfer, so a deployment should recalibrate it. The generated-face check is
  unreliable on low-quality photos: when input quality is below 0.5 the explanation says so, and the case abstains rather than rejects.

## Honest limitations
- The face and voice detectors are real but **weak and measured only on small public samples**; the face probe misses some
  unseen generator families (see above), including ChatGPT-made images of real people (two tested, scored 0.37 and 0.43:
  not flagged; they were stopped only by a low-quality selfie or a face mismatch). A photo-edit detector was
  trained (`colab/tamper.py`) but is not shipped: on identity documents it is at chance (AUC 0.48) and flags 92% of genuine ones
  (`eval/reports/tamper_metrics.txt`). Real human speech has been tested on one phone recording from one speaker.
- **ChatGPT-made photos are the open gap.** Two Colab retrains with ChatGPT images (GPT-4o edits and text-to-image, then
  GPT-image-2) caught 76-95% of held-out public ChatGPT faces but still missed the user's own ChatGPT edits of real photos, and
  were not shipped (PROGRESS.md). The product's defence for that attack is the live challenge (random head turn + spoken digits).
- **Aadhaar signature verification is tested on a payload built and signed in UIDAI's format, not yet on a real card's QR**
  (the user's whole-card photo was too small to decode). OCR adds about 4-9 s per ID card on the CPU.
- The demo cases still seed simulated detector outputs (`eval/seed_demo.py`). The metadata, MRZ, document, challenge,
  face-match and duplicate checks are real code.
- The fuser is trained on **simulated composed cases**; its ECE/AUC validate the fusion plumbing only and are
  not evidence of real-world detection accuracy.
- Live capture covers the selfie photo and the voice answer; there is no in-browser video recorder yet, so the head-turn
  challenge is answered with an uploaded video, which earns less trust than a live one.
- **Document tampering is not assessed.** The one detector built for it is at chance on documents and is not used anywhere;
  the score has no slot for it. Document checks are the UIDAI signature (proof) and consistency checks (not proof).
- Security for a shared deployment is not finished: reviewer login is local (one role, no SSO), the database and its
  embeddings are not encrypted at rest, and the dashboard must stay on localhost or behind a TLS proxy.

## Licence register (check before any commercial use)
| Component | Licence note |
|---|---|
| InsightFace weights (ArcFace buffalo_l) | non-commercial research only |
| Ultralytics YOLO | AGPL-3.0 — avoided |
| TruFor / CAT-Net and several forensics repos | check each repo; often research-only |
| facenet-pytorch (MIT code; VGGFace2-trained weights: check dataset terms), CLIP (MIT), WavLM-sv (MIT), faster-whisper, Silero VAD | MIT / Apache-2.0 |
| Gustking XLS-R deepfake classifier | Apache-2.0 (training data unknown) |
| EasyOCR, zxing-cpp, cryptography, onnxruntime | Apache-2.0 / BSD / MIT |
| UIDAI public certificates (`idv/certs/uidai`) | published by UIDAI for offline verification of Secure QR / offline e-KYC |
| ChatGPT-image training sets (yufan GPT4O_Image_*, Scam-AI/gpt-image-2) | used for experiments only; gpt-image-2 is CC BY-NC-SA |
| FF++, DFDC, Celeb-DF, DF40, FakeAVCeleb | request forms, research use |

## Project website (`site/`)
A static site that explains the project: inputs, every check with its thresholds, ChatGPT-image detection, the rules, measured
accuracy and the test on real files. Built with npm (Vite, d3); its numbers come from the project itself, never typed by hand.
```
cd site
npm install
npm run dev          # http://localhost:5173
npm run data         # rebuild src/data/*.json from eval/reports, eval/*.json and the code's thresholds (uses ../.venv)
npm run build        # static site in site/dist (works from any folder)
npm run shots        # re-take the dashboard screenshots; needs a demo-only dashboard on :8502 (see scripts/shots.mjs)
```
