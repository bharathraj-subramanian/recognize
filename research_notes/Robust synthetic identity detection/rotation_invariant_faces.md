# Rotation-invariant face detection, alignment and recognition (in-plane 0-360 degrees)

Status note (as of 2026-10-24): research was cut off once by a rate limit and resumed. Everything below was fetched or searched in this session. Items that could not be verified are in the Gaps sections. Most primary rotation-specific literature found is from 2018; I found no 2022-2026 papers that benchmark rotated-face detection (search tooling limitation, not proof they do not exist).

## Q1. Which face detectors are rotation-invariant or rotation-robust, how robust, licences, usable pretrained weights in Python?

### Takeaway
PCN (CVPR 2018) is the only detector found that is explicitly designed for full 360 degree in-plane rotation, with BSD-2-Clause code and ports, but it is an old Caffe/PyTorch 1.0-era codebase and its original weights path is Caffe-based. The mainstream detectors (RetinaFace, SCRFD, YuNet, BlazeFace, YOLO-face) have no sourced evidence of rotation robustness; the standard practical approach is to run an upright detector on 0/90/180/270 rotated copies.

### Cited Findings
- PCN is a three-stage coarse-to-fine cascade. Each stage classifies face/non-face and calibrates the in-plane (RIP) angle toward upright: input range [-180, 180]; PCN-1 picks 0 or 180 (range becomes [-90, 90]); PCN-2 picks -90/0/90 (range becomes [-45, 45]); PCN-3 regresses a continuous angle within [-45, 45]; total angle = sum of the three. — [PCN paper via ar5iv](https://ar5iv.labs.arxiv.org/html/1804.06039); [CVPR page](https://openaccess.thecvf.com/content_cvpr_2018/html/Shi_Real-Time_Rotation-Invariant_Face_CVPR_2018_paper.html)
- PCN training: WIDER FACE training set with boxes made square, upright faces rotated to cover 360 degrees; Caffe, SGD. Stage orientation classification accuracy reported as PCN-1 95%, PCN-2 96%, PCN-3 mean angle error 8 degrees (rotation-router baseline 90%). — [ar5iv](https://ar5iv.labs.arxiv.org/html/1804.06039)
- PCN on Multi-Oriented FDDB (FDDB images rotated by -90, 90, 180 degrees to make Up/Down/Left/Right), recall at 100 false positives: Up 87.8, Down 87.5, Left 87.1, Right 87.3, average 87.4; 29 FPS CPU / 63 FPS GPU on 640x480 with 40x40 minimum face, 4.2 MB model. Comparators (average): Cascade CNN 84.9, Divide-and-Conquer 85.5, Rotation Router 84.8, SSD500 86.1, Faster R-CNN VGG16 86.2, R-FCN ResNet-50 86.4. Note: recall is similar across all four orientations, i.e. the model has no orientation bias; absolute ceiling is about 87% at 100 FP on FDDB. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1804.06039); protocol description in [search summary of arXiv](https://arxiv.org/pdf/1804.06039)
- PCN rotated-WIDER FACE subset: 370 images, 987 rotated faces, manually selected; reported only as ROC curves; PCN beats Faster R-CNN (VGG16) at low false-positive counts. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1804.06039)
- PCN official repo (Rock-100/FaceKit): BSD 2-Clause; needs Linux, Caffe, OpenCV 2.4.10-compatible; includes `PyPCN.py`, but the Python interface is only supported on Ubuntu 18.04; lists third-party ports (Python 3 interface, PyCaffe, PyTorch). Speed benchmark in README is on VGA images, 40x40 min face, 3.4 GHz CPU, GTX Titan X. — [FaceKit](https://github.com/Rock-100/FaceKit), [PCN folder](https://github.com/Rock-100/FaceKit/tree/master/PCN)
- PyTorch port siriusdemon/pytorch-PCN: BSD 2-Clause; PyTorch 1.0, Python 3.5/3.6 tested, OpenCV 4; `pip install .`; `demo.py`, `webcam.py`; README admits "There is still one image failed"; page does not state where pretrained weights come from (a `caffenet` folder exists). — [pytorch-PCN](https://github.com/siriusdemon/pytorch-PCN)
- Simplest rotation-invariant detector construction in the literature: run an upright detector on the image rotated by 0, -90, 90, 180 degrees. — quoted in [search summary of arXiv rotation-invariant detection](https://arxiv.org/pdf/1804.06039) (the 4-rotation wrapper idea is also what the user's pipeline already does)
- Immich (production photo app) maintainers considered running detection on all four orientations and rejected it: about 4x slower, more complexity, more false positives; a rotated (about -90) face partly hidden behind another person was missed and the issue was closed "not planned" (Aug 2024). They note alignment only normalises already-detected faces and does not decide detection; the face was likely a low-scoring candidate filtered by threshold. — [immich issue 11693](https://github.com/immich-app/immich/issues/11693)
- YuNet (OpenCV Zoo, `cv2.FaceDetectorYN`): MIT licence; WIDER FACE val AP 0.834/0.824/0.708 (easy/medium/hard) per README intro (table lists 0.8844/0.8656/0.7503 for the base model; README does not explain the gap); detects faces roughly 10x10 to 300x300 px; README says nothing about rotation. — [HF YuNet README](https://huggingface.co/opencv/face_detection_yunet/blob/main/README.md)
- InsightFace (hosts RetinaFace and SCRFD): code is MIT, but training data and models trained on it (including those auto-downloaded by the Python library) are non-commercial research only; some packages (inswapper, buffalo_l recognition, InspireFace) require contacting the company for a licence. README says nothing about rotation handling. — [insightface README](https://github.com/deepinsight/insightface)
- MediaPipe BlazeFace short-range is described as optimised for selfie-like, front-facing, short-range images (128x128 input); full-range is CenterNet-style for back-camera images. The retrieved pages say nothing about roll/rotation. — [MediaPipe face detector guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector). BlazeFace paper abstract frames it as a front-end producing face regions for downstream keypoint/geometry models; abstract does not discuss rotation. — [arXiv 1907.05047](https://arxiv.org/abs/1907.05047)
- YOLOv8-based face detectors: Ultralytics YOLOv8 is AGPL-3.0 (commercial use only under AGPL terms or a paid enterprise licence); a community YOLOv8 face model is listed as AGPL-3.0; another YOLO face/person model on HF had no licence stated in the result. — [Roboflow licence page](https://roboflow.com/model-licenses/yolov8), [HF YOLO-Face-Person-Detector](https://huggingface.co/iitolstykh/YOLO-Face-Person-Detector). Flag: AGPL / non-commercial.
- facenet-pytorch (the user's MTCNN + InceptionResnetV1): MIT licence. — [facenet-pytorch](https://github.com/timesler/facenet-pytorch)

### Inferences
- MTCNN's failure at 90/180/270 matches its training distribution (upright faces); PCN's design shows the full-circle problem is solved by a coarse 0/180 then 0/+-90 then fine-angle cascade, which suggests a cheaper imitation: use the existing 4-quarter-turn search to resolve the coarse 360-to-90 step, and use only the level-the-eye-line step for the +-45 residual. That is essentially PCN's decomposition with MTCNN as the detector (reasoning, not a sourced result).
- Detector confidence at the correct quarter turn will be the main selector; the user's local observation (some inverted tight crops at 0.998) means confidence alone cannot be trusted, which is why an additional orientation signal is needed.
- Licences for a free/permissive pipeline: PCN code (BSD-2), YuNet (MIT), facenet-pytorch (MIT) are fine; InsightFace weights (non-commercial), YOLOv8 (AGPL) need flagging.

### Gaps
- No sourced measurement of RetinaFace, SCRFD, YuNet, BlazeFace/MediaPipe or YOLO-face accuracy under 90/180/270 rotation. Recommend measuring locally on the user's rotated test set.
- Could not confirm whether pretrained PCN weights are directly downloadable for the PyTorch port or are the original Caffe model files, nor their weight licence beyond the BSD-2 code licence.
- MediaPipe Face Landmarker/FaceMesh roll handling (it derives ROI rotation from keypoints in its tracking pipeline) was not verified from a fetched source.
- No 2022-2026 rotation-specific detector paper found; the search tool did not surface any, so state of the art after 2018 is unknown.

## Q2. Methods to estimate image or face orientation (0/90/180/270 classifiers, continuous roll regression, self-supervised, CLIP zero-shot)

### Takeaway
Supervised 4-way orientation classifiers are reported near 98% on generic photos and are trivially trainable with free labels (rotate upright images); LLM/VLM zero-shot rotation recognition is poor, especially 90 vs 270. No sourced zero-shot CLIP number was found.

### Cited Findings
- RotNet (Gidaris et al., ICLR 2018): trains ConvNets to predict which of the 2D rotations was applied, as a self-supervised proxy; AlexNet reached 54.4 mAP on VOC07 detection. The 4-way rotation-classification accuracy itself was not retrieved. — [arXiv 1803.07728 via ar5iv](https://ar5iv.labs.arxiv.org/html/1803.07728)
- Open-source supervised orientation model (DuarteBarbosa/deep-image-orientation-detection): EfficientNetV2 fine-tuned for 4-way (0/90/180/270), MIT licence, ONNX export provided; trained on 189,018 unique images (COCO, AI-vs-real, TextOCR, personal) augmented to 756,072 samples, 5 h on one H100; model page reports 98.82% validation accuracy, whereas a search-result excerpt of another revision of the same card reports 97.53% (revisions disagree). Validation only, no per-class numbers; ONNX on RTX 4080, 5,055 images single-thread 60.8 s vs 135.7 s PyTorch. Not face-specific. — [HF model card](https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection); 97.53% from [search excerpt of older card revision](https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection/blob/e52a56e7bd532c51e25e5ad4b1deda123e77dcc3/README.md)
- RotBench (2025): multimodal LLMs (GPT-5, o3, Gemini-2.5-Pro among them) do not reliably identify 4-way image rotation; upright mostly OK, some manage 180, none reliably separate 90 from 270; fine-tuning improved 180 but not 90 vs 270; showing the image in several orientations plus voting gave moderate gains. A reported example: Qwen-2.5-VL-7B zero-shot accuracy about 0.99/0.51/0.05/0.09 at 0/90/180/270. — [RotBench arXiv 2508.13968](https://arxiv.org/abs/2508.13968); numbers from [search result](https://arxiv.org/pdf/2508.13968)
- CLIP and unusual poses (2022): zero-shot CLIP degrades on objects in unusual poses; adding "upside-down"/"flipped" prompts helped on that benchmark but hurt on upright objects. — [arXiv 2207.08034](https://arxiv.org/pdf/2207.08034)
- In-plane face orientation estimation from the eye line: one paper reports that estimating in-plane angle and aligning gave significant recognition gains on IMM. — [HAL paper](https://hal.archives-ouvertes.fr/hal-01169835)
- A 2017 landmark pipeline estimates roll from two rough landmarks, rotates the image if the estimated pose is more than 45 degrees from upright, and trains its landmark model with random 0-360 rotation augmentation. — [arXiv 1705.02402](https://arxiv.org/pdf/1705.02402)
- PCN-1/PCN-2 act as orientation classifiers on face candidates: 95% and 96% accuracy for the 0/180 and 0/+-90 decisions. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1804.06039)

### Inferences
- A face-specific 4-way classifier (small CNN or a linear/MLP head on the existing frozen CLIP ViT-L/14 features, trained on upright face crops rotated by 0/90/180/270, including tight crops) can be built with free labels; because VLM zero-shot is weak at 90 vs 270, a trained head on features is more trustworthy than text prompts. The 98% generic figure is for whole photos, not face crops, so face-crop accuracy needs measuring.
- To reach 95% at every angle, fuse independent cues (detector confidence per quarter turn, orientation-classifier probability, and perhaps recognition-embedding agreement under test-time rotation) rather than relying on any one. This is engineering inference, not a sourced result.
- Mixed-radix approach: classifier chooses the quarter turn; roll within +-45 degrees is then solved geometrically from the eye line, which is reliable only after the face is within the upright regime for which MTCNN landmarks are valid.

### Gaps
- No sourced zero-shot CLIP accuracy for 0/90/180/270 and no face-crop-specific orientation accuracy found.
- RotNet's own 4-way pretext accuracy not retrieved.
- Continuous roll regression accuracy for faces (e.g. degrees MAE across 360) not found beyond PCN-3's 8 degree mean error.

## Q3. How much do face-recognition embeddings degrade with in-plane rotation, and what alignment or test-time augmentation fixes it?

### Takeaway
I found no direct in-plane (roll) measurement for FaceNet/ArcFace/AdaFace. The only quantitative benchmark found (OODFace) measures out-of-plane head-pose changes, not in-plane roll, so it must not be used as a roll number. Alignment to upright is the standard mitigation and is supported qualitatively.

### Cited Findings
- OODFace "rotation-left/right" is head-pose editing (frontal to side profile via pivotal-tuning edits), not in-plane image rotation. On LFW-V, accuracy clean to rotation-left/right: FaceNet 99.23 to 95.95/95.86; ArcFace 99.50 to 96.20/96.27; AdaFace 99.83 to 96.79/96.77; SphereFace 98.20 to 94.99/94.76; CosFace 98.63 to 95.35/95.32; ElasticFace 99.80 to 96.65/96.63. — [OODFace HTML table 3](https://arxiv.org/html/2412.02479v2); overview in [arXiv abstract](https://arxiv.org/abs/2412.02479). Correction: an earlier search snippet implied ArcFace/AdaFace at 100% under rotation; the fetched table contradicts that.
- Rotation-augmented training for pose: on Multi-PIE a ResNet-18 baseline falls to 39.0% rank-1 at +-90 degrees yaw while the rotate-and-render model reaches 94.4%; MegaFace identification 97.48 vs 97.00 for R18. This is out-of-plane yaw, not roll. — [Rotate-and-Render arXiv 2003.08124](https://arxiv.org/pdf/2003.08124)
- A remote-proctoring study reports ArcFace begins failing verification around 45 degrees of facial rotation (VGG-Face degrades more gradually); rotation type not clear from the excerpt. — [arXiv 2205.03009](https://arxiv.org/pdf/2205.03009). A forensic evaluation reports ArcFace accuracy 95.6% baseline, 93.8% with larger head rotations (also pose, not roll). — [arXiv 2311.06145](https://arxiv.org/pdf/2311.06145)
- Alignment: Immich maintainers state alignment exists to normalise faces to upright so the recogniser performs better, separate from detection. — [immich issue 11693](https://github.com/immich-app/immich/issues/11693). Eye-line in-plane correction improved recognition on IMM. — [HAL paper](https://hal.archives-ouvertes.fr/hal-01169835)
- facenet-pytorch recognisers were trained on 160x160 crops produced by MTCNN (aligned-ish, upright crops). — [facenet-pytorch README](https://github.com/timesler/facenet-pytorch)

### Inferences
- InceptionResnetV1 (VGGFace2) was trained on upright crops, so a 90/180 degree rotated crop is far outside its training distribution; the practical expectation is a large embedding drift at large roll and little at small roll, but the magnitude was not found in sources and must be measured (rotate LFW/own set by 0-360 in 15 degree steps and plot same-identity cosine similarity).
- Fix hierarchy (reasoned, standard practice): (1) get orientation right before embedding (the main lever); (2) align with eye line / 5-point similarity transform to canonical upright template; (3) optionally average embeddings of the aligned crop and its horizontal flip (flip-TTA is standard in ArcFace-style evaluation; not verified here from a source); (4) optional rotation-TTA with a small set of angles around the estimated roll and take max/mean similarity as a cheap safety net; (5) fine-tune with random 0-360 rotation augmentation if alignment is not possible.
- With correct orientation and alignment the identity-matching error should be dominated by detection/orientation errors, so the 95% target depends mostly on Q1/Q2.

### Gaps
- No source quantifying ArcFace/FaceNet/AdaFace accuracy under pure in-plane rotation at 90/180/270 (the prior search found none; OODFace measures yaw-type pose).
- No source on flip-TTA or rotation-TTA gains in this specific setup; no number for rotation-augmented fine-tuning of VGGFace2 InceptionResnetV1.
- OODFace CFP-FP-V and YTF-V rotation numbers were in appendices not read.

## Q4. Benchmarks/datasets for rotated-face detection and current numbers

### Takeaway
The only established protocols found are PCN's: Multi-Oriented FDDB (FDDB rotated by -90/90/180) and a 370-image rotated WIDER FACE subset; the best sourced numbers are PCN's 2018 results (about 87.4% average recall at 100 FP). No recent (2022-2026) benchmark results found.

### Cited Findings
- Multi-Oriented FDDB protocol: FDDB images rotated by -90, 90 and 180 degrees, scored with the official FDDB tool and ignoring predicted RIP angle (horizontal boxes). — [search summary of PCN arXiv](https://arxiv.org/pdf/1804.06039)
- Full per-orientation recall table for PCN and 8 baselines (above, Q1); Rotation WIDER FACE: 370 images / 987 faces, ROC only. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1804.06039)
- A Rotation Ensemble Module paper (2018) reports up to 50.8% accuracy on FDDB at 20 false rate with IoU 75%, about 10.7% above its baseline (strict-IoU metric, not comparable to the 100-FP recall above). — [catalyzex entry](https://www.catalyzex.com/paper/rotation-ensemble-module-for-detecting); arXiv [1812.07762](https://arxiv.org/abs/1812.07762v1)
- A 2019 identity-document face detection paper uses multi-oriented FDDB and Rotation WIDER FACE and reports PCN performs much better than the baseline cascade (numbers not extracted; the PDF could not be parsed). — [arXiv 1911.03567](https://arxiv.org/pdf/1911.03567)
- Real-world failure evidence: Immich issue above (rotated, partially occluded face missed). — [immich 11693](https://github.com/immich-app/immich/issues/11693)

### Inferences
- A rotated benchmark is trivial to generate for the user's own data: rotate each test image by k*15 degrees (reflect/black padding must be fixed and documented), keep ground-truth identity and orientation labels, and report per-angle accuracy; gate on min over angles to meet "95% at every angle". Note that non-multiple-of-90 rotations add black corners that can themselves cue orientation or hurt detection.
- 87.4% recall at 100 FP (FDDB) is a detection-only ceiling for a 2018 model; the user's goal (95% correct orientation and identity) is on already-detected faces, so it is a different metric and not directly comparable.

### Gaps
- No post-2018 rotated-face detection results found (no current SOTA numbers).
- PCN rotated-WIDER FACE numbers are only in plots; not extractable from text.
- No benchmark found for rotated face recognition (identity matching under roll).

## Q5. Known failure modes (tight crops, profile faces, low resolution, multiple faces) and mitigations

### Takeaway
Sourced evidence on failure modes is thin; the documented ones are low-confidence filtering of rotated faces, orientation ambiguity of 90 vs 270 and 180 for learned models, and false positives/cost of 4x multi-rotation search. Tight crops, profiles and low resolution are inferred from first principles and the user's local measurements.

### Cited Findings
- Running detection on all four orientations costs about 4x and adds false positives (Immich maintainers' stated reason for not doing it). — [immich 11693](https://github.com/immich-app/immich/issues/11693)
- Rotated faces are often detected as low-scoring candidates and removed by the score threshold, rather than not detected at all. — [immich 11693](https://github.com/immich-app/immich/issues/11693)
- EXIF orientation is applied by Immich for normalisation; the remaining problem is photos with missing/incorrect orientation metadata or only the person rotated. — [immich 11693](https://github.com/immich-app/immich/issues/11693)
- 90 vs 270 is the hardest confusion for VLMs and fine-tuning does not fix it; voting over multiple orientation views helps. — [RotBench](https://arxiv.org/abs/2508.13968)
- Small rotated faces: YuNet claims faces down to about 10x10 px; PCN's speed/accuracy measured with 40x40 min face; both indicate a resolution floor but no rotation-specific resolution analysis was found. — [YuNet README](https://huggingface.co/opencv/face_detection_yunet/blob/main/README.md), [ar5iv](https://ar5iv.labs.arxiv.org/html/1804.06039)
- A recent continuous 2D landmark paper (2024) notes strong in-plane head rotation remains a hard case for landmark detectors. — [arXiv 2405.20117](https://arxiv.org/pdf/2405.20117) (as summarised by search)
- User's own local measurements (given in the brief): MTCNN misses faces at 90/180/270; its landmarks are regressed as if upright so landmark geometry cannot separate upright from inverted; confidence separates orientations mostly but tight crops give some inverted faces 0.998.

### Inferences
- Tight crops (no head/hair/shoulder context) remove the cues that tell up from down; on tight crops rely on facial-feature layout (eyes above mouth) learned by a classifier trained on tight crops, and evaluate separately. Pad the crop or run the detector on the full image when possible.
- Mitigations to test: lower the MTCNN thresholds on the rotated passes instead of the default and rely on the orientation classifier to arbitrate; per-face (not per-image) orientation decision for multi-face images since people may be rotated differently; take the vote across the four rotations for each face with the highest summed evidence; for 90 vs 270 add a test of left-right asymmetry cues only if the classifier is weak; keep EXIF transpose first (`ImageOps.exif_transpose`) so that only genuinely rotated content hits the expensive path.
- Profile faces: MTCNN/5-point alignment is unreliable for yaw beyond about 60 degrees; treat them as low-confidence matches rather than forcing alignment (reasoned, not sourced).
- Between-90-degree angles (e.g. 135 degrees): the quarter-turn search leaves up to 45 degrees of residual, which MTCNN handled poorly in no sourced test; PCN-3's continuous stage covers +-45 with 8 degree mean error, supporting the idea that a residual roll within +-45 is manageable.

### Gaps
- No quantified failure rates for tight crops, profiles, low resolution or multi-face scenes under rotation in any source found.
- No source on MTCNN's tolerance to residual roll (e.g. what max roll it still detects); measure locally.
- No source on false-positive rates of the 4-rotation wrapper versus PCN.

## Recommended local experiment plan (inferences, for the report writer)
1. Build a test set from the user's identities; rotate each image in 15 degree steps (0-345), record detection rate, orientation correctness and same-identity cosine similarity per angle; the acceptance gate is min over angles at least 95%.
2. Compare: (a) current 4-quarter-turn + CLIP classifier; (b) add a trained face-crop orientation head and confidence fusion; (c) optional PCN (BSD-2) as an independent angle estimator or fallback detector; (d) YuNet (MIT) / SCRFD (non-commercial weights) on rotated copies as additional baselines.
3. After alignment, compare InceptionResnetV1 embeddings with and without flip averaging and a small rotation-TTA.
