"""Face worker: detection, embeddings, generated-face classifier, video aggregation, head-turn direction.

FACE.IMG.GENERATED is the PDF's recipe: frozen CLIP ViT-L/14 features (CLS tokens of 5 layers) + a linear head trained by
colab/train_faces.py on public real-vs-generated faces, evaluated leave-one-generator-out. Public pretrained
face-deepfake checkpoints were benchmarked first and were all near chance on our samples, so none are used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import models
from ..fusion import detector_evidence
from ..quality import image_quality
from ..schema import Check


@dataclass
class FaceObs:
    crop_160: object            # tensor 3x160x160 (MTCNN, standardised) or None
    box: tuple[float, float, float, float]
    landmarks: np.ndarray       # 5x2: left eye, right eye, nose, left mouth, right mouth (image coordinates)
    det_prob: float
    n_faces: int
    image_wh: tuple[int, int]
    image: object = None        # the upright PIL image that box/landmarks refer to
    rotation: float = 0.0       # degrees (counter-clockwise) applied to the input to make the face upright

    @property
    def rel_size(self) -> float:
        return (self.box[3] - self.box[1]) / max(self.image_wh[1], 1)


MAX_SIDE = 1600   # larger photos are shrunk first: an upside-down 12 MP photo took 9.7 s to search vs 2.0 s at 1600 px,
                  # and every later step crops the face to 112-224 px anyway


def _open(path_or_img):
    from PIL import Image, ImageOps
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    img = ImageOps.exif_transpose(img).convert("RGB")  # honour the phone's orientation tag first (both return a copy)
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return img


def _largest(mtcnn, img):
    boxes, probs, lms = mtcnn.detect(img, landmarks=True)
    if boxes is None or len(boxes) == 0:
        return None
    i = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))  # largest face (PDF 1.5)
    return boxes[i], float(probs[i]), lms[i], len(boxes)


UPRIGHT_CONF = 0.995  # fallback only: MTCNN scores upright faces ~0.999+, but tight crops can dip below (measured)
UPRIGHT_P = 0.9       # orientation head: p(upright) at 0 deg above this skips the other three turns
_orient: dict | None = None


def load_orientation_head() -> dict | None:
    """4-class (0/90/180/270) linear head on CLIP features, trained by eval/train_orientation.py."""
    global _orient
    if _orient is None:
        import json
        try:
            _orient = json.loads(models.ORIENTATION_PATH.read_text(encoding="utf-8"))
        except Exception:
            _orient = {}
    return _orient or None


def upright_scores(crops) -> np.ndarray | None:
    """p(face crop is upright) for each crop, or None without the head or CLIP (caller falls back to confidence)."""
    head = load_orientation_head()
    feats = clip_features(crops) if head and crops else None
    if feats is None:
        return None
    z = ((feats - np.array(head["mean"])) / np.array(head["std"])) @ np.array(head["coef"]).T + np.array(head["intercept"])
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    return p[:, 0]


def square_crop(img, box, margin: float = 0.35):
    x0, y0, x1, y1 = box
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * (1 + margin) / 2
    return img.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))


TURNS = (0, 180, 90, 270, 45, 135, 225, 315)  # 45 deg steps: the leftover tilt is never more than 22.5 deg


def detect(path_or_img) -> FaceObs | None:
    """Largest face, made upright: tries 0 deg first (one detector pass for normal photos), then the other turns in
    45 deg steps, picks the candidate the orientation head rates most upright, then levels the remaining tilt from the
    eye line. MTCNN regresses landmarks as if every face were upright, so landmarks alone cannot tell an inverted face
    from an upright one; 45 deg steps were added because faces exactly between quarter turns were missed (measured)."""
    stack = models.face_stack()
    if stack is None:
        return None
    mtcnn, _ = stack
    from PIL import Image

    def level(img, r):
        """Rotate so the eyes are level (tilted head or camera) and re-detect, twice: one pass from a ~20 deg tilt
        often stops 20-27 deg short because tilted landmarks are less accurate (measured). Candidates are compared
        AFTER this in the fallback path, because a 45 deg tilt lowers confidence enough for a wrong turn to win."""
        total = 0.0
        for _ in range(2):
            lm = r[2]
            roll = math.degrees(math.atan2(lm[1, 1] - lm[0, 1], lm[1, 0] - lm[0, 0]))
            if abs(roll) <= 5:
                break
            lvl = img.rotate(roll, resample=Image.BICUBIC, expand=True)
            r2 = _largest(mtcnn, lvl)
            if not r2:
                break
            img, r, total = lvl, r2, total + roll
        return img, total, r

    src = _open(path_or_img)
    best, fallback = None, False   # best = (score, rotation, image, detection)
    for rot in TURNS:
        if rot == 0:
            img = src
        else:   # multiples of 90 are a lossless transpose; diagonals need interpolation
            img = src.rotate(rot, resample=Image.BICUBIC, expand=True)
        r = _largest(mtcnn, img)
        if not r:
            continue
        s = upright_scores([square_crop(img, r[0])])
        roll = 0.0
        if s is None:            # no orientation head: compare leveled detector confidence instead
            fallback = True
            img, roll, r = level(img, r)
            score = r[1]
        else:
            score = float(s[0])
        if best is None or score > best[0]:
            best = (score, rot + roll, img, r)
        if rot == 0 and score >= (UPRIGHT_CONF if fallback else UPRIGHT_P):
            break
    if best is None:
        return None
    _, rot, img, r = best
    if not fallback:
        img, roll, r = level(img, r)
        rot += roll
    box, prob, lm, n = r
    from facenet_pytorch.models.utils.detect_face import extract_face
    crop = (extract_face(img, box, image_size=160, margin=20) - 127.5) / 128.0  # facenet standardisation, 3x160x160
    return FaceObs(crop, tuple(box), lm, prob, n, img.size, img, round(rot % 360, 1))


# ArcFace's canonical 112x112 positions of the 5 landmarks (InsightFace arcface_dst)
ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
                            dtype=np.float32)


def embed_kind() -> str:
    """Embedding space in use. ArcFace and VGGFace2 vectors are both 512-d but not comparable, so stored duplicates
    are kept per space."""
    return "face_arcface" if models.arcface() is not None else "face"


def _arcface(obs: FaceObs) -> np.ndarray | None:
    import cv2
    sess = models.arcface()
    if sess is None or obs.image is None:
        return None
    M, _ = cv2.estimateAffinePartial2D(np.asarray(obs.landmarks, np.float32), ARCFACE_TEMPLATE, method=cv2.LMEDS)
    if M is None:
        return None
    aligned = cv2.warpAffine(np.asarray(obs.image.convert("RGB")), M, (112, 112), borderValue=0)
    x = ((aligned.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
    e = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    return e / (np.linalg.norm(e) or 1.0)


def embed(path_or_img, obs: FaceObs | None = None) -> np.ndarray | None:
    """512-d L2-normalised embedding of the largest face: ArcFace when available (much better on webcam vs ID-card
    photos), else VGGFace2 FaceNet. None without a face. Pass `obs` when the face was already detected: detection with
    the rotation search is the expensive part (up to 8 MTCNN + 8 CLIP passes)."""
    import torch
    stack = models.face_stack()
    obs = (obs or detect(path_or_img)) if stack else None
    if stack is None or obs is None:
        return None
    if models.arcface() is not None:
        return _arcface(obs)
    if obs.crop_160 is None:
        return None
    _, resnet = stack
    with torch.no_grad():
        e = resnet(obs.crop_160.unsqueeze(0).to(models.device()))[0].float().cpu().numpy()
    return e / (np.linalg.norm(e) or 1.0)


def embed_with_quality(path_or_img) -> tuple[np.ndarray | None, float]:
    """Embedding and face quality of the largest face (for an ID portrait, whose quality gates the face match)."""
    obs = detect(path_or_img)
    if obs is None:
        return None, 0.0
    return embed(path_or_img, obs), face_quality(obs.image, obs)


def face_crop(img, obs: FaceObs, margin: float = 0.35):
    """Square crop around the face with context. Shared by training and inference so they cannot drift."""
    img = obs.image if obs.image is not None else img   # box is in the upright image's coordinates
    return square_crop(img, obs.box, margin)


def clip_features(imgs) -> np.ndarray | None:
    """(n, 1024) pooled CLIP ViT-L/14 features for a list of PIL images, or None if CLIP is unavailable."""
    import torch
    loaded = models.clip_vision()
    if loaded is None:
        return None
    model, proc = loaded
    out = []
    bs = models.batch_size("clip")  # 8 on a 4 GiB laptop GPU, 64 on a Colab T4
    for i in range(0, len(imgs), bs):
        px = proc(images=imgs[i:i + bs], return_tensors="pt")["pixel_values"].to(models.device())
        if models.use_half():
            px = px.half()
        with torch.no_grad():
            out.append(model(pixel_values=px).pooler_output.float().cpu().numpy())
    return np.concatenate(out)


def clip_layer_features(imgs, layers) -> np.ndarray | None:
    """(n, 1024*len(layers)) CLS tokens of the given CLIP hidden layers (the v2 probe's features), or None without CLIP."""
    import torch
    loaded = models.clip_vision()
    if loaded is None:
        return None
    model, proc = loaded
    out = []
    bs = models.batch_size("clip")
    for i in range(0, len(imgs), bs):
        px = proc(images=imgs[i:i + bs], return_tensors="pt")["pixel_values"].to(models.device())
        if models.use_half():
            px = px.half()
        with torch.no_grad():
            hs = model(pixel_values=px, output_hidden_states=True).hidden_states
        out.append(torch.cat([hs[l][:, 0, :] for l in layers], 1).float().cpu().numpy())
    return np.concatenate(out)


def cap_crop(c, cap: int = 160):
    """A crop larger than `cap` px is resized down to it, exactly as in training (colab/feat_faces.py), so sharpness is comparable."""
    from PIL import Image
    return c.resize((cap, cap), Image.LANCZOS) if c.size[0] > cap else c


_probe: dict | None = None


def load_probe() -> dict | None:
    """Linear head trained by colab/train_faces.py (eval/face_probe.json). Absent file => no FACE.IMG.GENERATED check at all
    (we never fall back to a public checkpoint: every one we measured was near chance, see PROGRESS.md)."""
    global _probe
    if _probe is None:
        import json
        try:
            _probe = json.loads(models.FACE_PROBE_PATH.read_text(encoding="utf-8"))
        except Exception:
            _probe = {}
    return _probe or None


def probe_p(feat: np.ndarray, probe: dict) -> np.ndarray:
    z = ((feat - np.array(probe["mean"])) / np.array(probe["std"])) @ np.array(probe["coef"]) + probe["intercept"]
    return 1 / (1 + np.exp(-(probe["platt_a"] * z + probe["platt_b"])))


def probe_features(crop, probe: dict) -> np.ndarray | None:
    """Features the loaded probe was trained on: v2 = multi-layer CLS of the size-capped crop, v1 = pooled CLIP output."""
    if probe.get("version") == "2":
        return clip_layer_features([cap_crop(crop, probe.get("crop_cap", 160))], probe["layers"])
    return clip_features([crop])


def classify_generated(path_or_img, obs: FaceObs | None = None) -> tuple[float, float] | None:
    """Return (p_synthetic, quality) for the face in the image, or None if no face / no probe / no CLIP."""
    probe = load_probe()
    if probe is None:
        return None
    img = obs.image if obs is not None and obs.image is not None else _open(path_or_img)   # no second decode of the photo
    obs = obs or detect(img)
    if obs is None:
        return None
    crop = face_crop(img, obs)
    feats = probe_features(crop, probe)
    if feats is None:
        return None
    p = float(probe_p(feats, probe)[0])
    return p, face_quality(img, obs)


def face_quality(img, obs: FaceObs) -> float:
    """How usable the face is, in [0, 1]: crop sharpness/exposure x face size x detector confidence. Needs no probe or
    CLIP, so the face match can be weighted even when the generated-face check could not run."""
    import cv2
    crop = face_crop(img, obs)
    q = image_quality(cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR)) * min(obs.rel_size / 0.25, 1.0) * min(obs.det_prob, 1.0)
    return float(np.clip(q, 0, 1))


def analyze_face_image(path) -> tuple[list[Check], np.ndarray | None, float]:
    """Checks, embedding and face quality for a still image. Empty checks if there is no face or no model."""
    obs = detect(path)
    if obs is None:
        return [], None, 0.0
    res = classify_generated(path, obs)
    checks: list[Check] = []
    if res is not None:
        p, q = res
        llr, unsure = detector_evidence(p, q)
        checks.append(Check(check_id="FACE.IMG.GENERATED", modality="face", kind="artifact", p_synthetic=p, quality=q,
                            llr_contribution=llr,
                            model_version=f"{models.model_id('clip')}+probe@{(load_probe() or {}).get('version', '?')}",
                            detail={"faces_in_frame": obs.n_faces, "det_prob": obs.det_prob, "inconclusive": unsure}))
    return checks, embed(path, obs), (res[1] if res is not None else face_quality(obs.image, obs))


# ---------------------------------------------------------------- video
def sample_frames(video_path: str | Path, n: int = 16):
    """Uniformly sample n RGB PIL frames (and their timestamps in s). Uses OpenCV; ffmpeg handles odd containers."""
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames, ts = [], []
    if total <= 0:
        cap.release()
        return frames, ts
    for idx in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        if ok:
            frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
            ts.append(idx / fps)
    cap.release()
    return frames, ts


def yaw_proxy(lm: np.ndarray) -> float:
    """Normalised horizontal nose offset from the eye midpoint (about -0.5..0.5). 0 = frontal.
    Positive = nose toward image-right. A coarse proxy, not a calibrated pose angle."""
    left_eye, right_eye, nose = lm[0], lm[1], lm[2]
    eye_dist = max(abs(right_eye[0] - left_eye[0]), 1e-6)
    return float((nose[0] - (left_eye[0] + right_eye[0]) / 2) / eye_dist)


def pitch_proxy(lm: np.ndarray) -> float:
    """Where the nose sits between the eye line (0) and the mouth line (1); about 0.5 frontal. The nose tip stands out
    from the face, so looking up moves it toward the eyes (smaller) and looking down toward the mouth (larger).
    A coarse proxy, not a calibrated pose angle."""
    eyes_y, nose_y, mouth_y = (lm[0][1] + lm[1][1]) / 2, lm[2][1], (lm[3][1] + lm[4][1]) / 2
    return float((nose_y - eyes_y) / max(mouth_y - eyes_y, 1e-6))


YAW_MOVE, PITCH_MOVE = 0.25, 0.12   # shortcut: PITCH_MOVE is set from face geometry, not measured; tune on real recordings


def head_move(yaws: list[float], pitches: list[float] | None = None, mirrored: bool = False) -> str | None:
    """The clearest head movement from the first frames' pose: 'left' / 'right' (the user's own), 'up', 'down', 'none'
    (face seen, no clear move), or None (too few frames with a face to tell). In an un-mirrored frame a turn to the
    user's left moves the nose toward image-right. Pass mirrored=True if the client recorded the mirrored preview."""
    if len(yaws) < 3:
        return None
    base = lambda xs: float(np.median(xs[: max(len(xs) // 4, 1)]))
    dy = max((y - base(yaws) for y in yaws), key=abs)
    dp = max((p - base(pitches) for p in pitches), key=abs) if pitches and len(pitches) == len(yaws) else 0.0
    if abs(dy) < YAW_MOVE and abs(dp) < PITCH_MOVE:
        return "none"
    if abs(dy) / YAW_MOVE >= abs(dp) / PITCH_MOVE:   # the larger move, each measured against its own threshold
        left = dy > 0                                  # image-right nose shift => the user's left
        return ("right" if left else "left") if mirrored else ("left" if left else "right")
    return "up" if dp < 0 else "down"


def analyze_face_video(path, n_frames: int = 16, mirrored: bool = False):
    """Return (checks, head_move, best_face, best_face_quality). Per-frame generated-face score, aggregated by mean/max.
    best_face is the FaceObs of the frame with the best face quality (used for the face match: embed(best.image, best)),
    so it exists even without the probe."""
    frames, ts = sample_frames(path, n_frames)
    ps, qs, yaws, pitches, best, best_q = [], [], [], [], None, -1.0
    for f in frames:
        obs = detect(f)
        if obs is None:
            continue
        yaws.append(yaw_proxy(obs.landmarks))
        pitches.append(pitch_proxy(obs.landmarks))
        res = classify_generated(f, obs)
        q = res[1] if res is not None else face_quality(f, obs)
        if q > best_q:
            best, best_q = obs, q
        if res is None:
            continue
        ps.append(res[0])
        qs.append(q)
    checks: list[Check] = []
    if ps:
        # mean is robust; blend in max so a clearly synthetic stretch is not averaged away (PDF: mean/max of frames)
        agg = 0.7 * float(np.mean(ps)) + 0.3 * float(np.max(ps))
        q = float(np.mean(qs)) * min(len(ps) / max(n_frames, 1) * 1.5, 1.0)
        llr, unsure = detector_evidence(agg, q)
        checks.append(Check(check_id="FACE.VIDEO.TEMPORAL", modality="face_video", kind="artifact", p_synthetic=agg,
                            quality=q, llr_contribution=llr,
                            model_version=f"{models.model_id('clip')}+probe+framemean",
                            detail={"frames_scored": len(ps), "p_mean": float(np.mean(ps)),
                                    "p_max": float(np.max(ps)), "p_std": float(np.std(ps)), "inconclusive": unsure}))
    return checks, head_move(yaws, pitches, mirrored=mirrored), best, max(best_q, 0.0)
