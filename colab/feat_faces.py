"""Face features for the real-vs-generated probe, from PUBLIC datasets only. Runs on Colab:  python colab/feat_faces.py [source ...]

Every image goes through the SAME recipe, real and fake alike, so format/resolution cannot reveal the label:
  short side -> 256 px (never upscaled beyond 256), JPEG round trip (q 75-95)  = "clean"
  + a harsher copy: extra downscale 0.4-0.8x, sometimes blur / sensor noise, JPEG q 20-70   = "deg"
Then MTCNN (largest face, the project's own crop: square, margin 0.35), the crop is capped at 160 px, and frozen CLIP
ViT-L/14 gives the CLS token of several hidden layers (intermediate layers carry more low-level generation cues than the
last). One .npz per source, resumable: a finished source is skipped."""
from __future__ import annotations

import io
import random
import sys
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

OUT = Path("/content/feats/faces")
OUT.mkdir(parents=True, exist_ok=True)
CLIP_ID = "openai/clip-vit-large-patch14"
LAYERS = (8, 12, 16, 20, 24)
N = 2000          # images per source
SIDE, CROP_CAP = 256, 160
EXT = (".jpg", ".jpeg", ".png", ".webp")


# ------------------------------------------------------------------------------------------ sources: name -> (label, loader)
def stream(repo, split="train", keep=None, n=N, seed=0, key="image"):
    from datasets import load_dataset
    ds = load_dataset(repo, split=split, streaming=True).shuffle(seed=seed, buffer_size=6000)
    got = 0
    for ex in ds:
        if keep is not None and not keep(ex):
            continue
        yield ex[key]
        got += 1
        if got >= n:
            return


def stream_spread(repo, split="train", n=N, k=10, seed=0, key="image"):
    """n images spread over k shards: a big global shuffle buffer would first download thousands of large images."""
    from datasets import load_dataset
    ds = load_dataset(repo, split=split, streaming=True)
    nsh = getattr(ds, "n_shards", 1) or 1
    k = min(k, nsh)
    per, got = -(-n // k), 0
    for i in range(k):
        for j, ex in enumerate(ds.shard(num_shards=nsh, index=i * nsh // k).shuffle(seed=seed, buffer_size=40)):
            if j >= per or got >= n:
                break
            yield ex[key]
            got += 1


def from_zip(repo, zname, n=N, seed=0):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo, zname, repo_type="dataset")
    with zipfile.ZipFile(path) as z:
        names = sorted(m for m in z.namelist() if m.lower().endswith(EXT))
        random.Random(seed).shuffle(names)
        for m in names[:n]:
            yield Image.open(io.BytesIO(z.read(m)))


def from_files(repo, n=N, seed=0, workers=8):
    """One file per request: for repos that are plain image folders (DALL-E 2 faces)."""
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download, list_repo_files
    files = sorted(f for f in list_repo_files(repo, repo_type="dataset") if f.lower().endswith(EXT))
    random.Random(seed).shuffle(files)
    with ThreadPoolExecutor(workers) as ex:
        for p in ex.map(lambda f: hf_hub_download(repo, f, repo_type="dataset"), files[:n]):
            yield Image.open(p)


SOURCES = {
    # real photographs
    "celebahq": (0, lambda: stream("korexyz/celeba-hq-256x256")),
    "ffhq": (0, lambda: stream("TheKernel01/140k-Real-and-Fake-Faces", keep=lambda e: e["label"] == 0)),
    "wiki": (0, lambda: from_zip("OpenRL/DeepFakeFace", "wiki.zip")),
    "imdb": (0, lambda: stream("dimzhead/imdb_faces_age_gender_name_256")),
    # generated / manipulated faces
    "stylegan1": (1, lambda: stream("TheKernel01/140k-Real-and-Fake-Faces", keep=lambda e: e["label"] == 1)),
    "stylegan2": (1, lambda: stream_spread("javi22/this-person-does-not-exist-10k")),
    "stylegan2zoo": (1, lambda: stream_spread("gojay/StyleGAN2-Face")),
    "sd_text2img": (1, lambda: from_zip("OpenRL/DeepFakeFace", "text2img.zip")),
    "faceswap": (1, lambda: from_zip("OpenRL/DeepFakeFace", "insight.zip")),
    "inpainting": (1, lambda: from_zip("OpenRL/DeepFakeFace", "inpainting.zip")),
    "dalle2": (1, lambda: from_files("SDbiaseval/dalle2-faces")),
    # ChatGPT image models. Most pictures have no face; MTCNN's found-mask drops those, so draw more.
    # gpt4o_edit / gpt4o_edit_src are each edit's output and its real input photo: same content, only the generation differs.
    "gpt4o_edit": (1, lambda: stream_spread("yufan/GPT4O_Image_I2I", n=3000, key="output_image")),
    "gpt4o_edit_src": (0, lambda: stream_spread("yufan/GPT4O_Image_I2I", n=3000, key="input_image")),
    "gpt4o_t2i": (1, lambda: stream_spread("yufan/GPT4O_Image_T2I", n=3000)),
    "gptimage2": (1, lambda: from_files("Scam-AI/gpt-image-2", n=3000)),   # gated: needs HF_TOKEN with the terms accepted
}


# ------------------------------------------------------------------------------------------ preprocessing
def jpeg(img, q):
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def normalise(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    s = SIDE / min(w, h)
    return img.resize((max(round(w * s), 1), max(round(h * s), 1)), Image.LANCZOS) if s < 1 else img


def clean(img, rng):
    return jpeg(normalise(img), rng.randint(75, 95))


def degraded(img, rng):
    img = normalise(img)
    f = rng.uniform(0.4, 0.8)
    w, h = img.size
    img = img.resize((max(int(w * f), 96), max(int(h * f), 96)), rng.choice([Image.BILINEAR, Image.BICUBIC]))
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.5)))
    if rng.random() < 0.3:
        a = np.asarray(img).astype(np.float32) + np.random.default_rng(rng.randint(0, 2 ** 31)).normal(0, rng.uniform(2, 8), (img.size[1], img.size[0], 3))
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return jpeg(img, rng.randint(20, 70))


def square_crop(img, box, margin=0.35):
    x0, y0, x1, y1 = box
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * (1 + margin) / 2
    return img.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))


def cap_crop(c):
    """Same rule at train and run time: a crop larger than CROP_CAP px is resized down to it (keeps sharpness comparable)."""
    return c.resize((CROP_CAP, CROP_CAP), Image.LANCZOS) if c.size[0] > CROP_CAP else c


class Extractor:
    def __init__(self):
        import torch
        from facenet_pytorch import MTCNN
        from transformers import CLIPImageProcessor, CLIPVisionModel
        self.torch, self.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.mtcnn = MTCNN(keep_all=False, select_largest=True, device=self.dev)
        self.clip = CLIPVisionModel.from_pretrained(CLIP_ID).to(self.dev).half().eval()
        self.proc = CLIPImageProcessor.from_pretrained(CLIP_ID)

    def crops(self, imgs):
        """(crops, found): found[i] is False when MTCNN saw no face. Those rows are dropped when training (the product never scores them)."""
        out, found = [], []
        for im in imgs:
            boxes, _ = self.mtcnn.detect(im)
            if boxes is None or len(boxes) == 0:
                found.append(False)
                out.append(cap_crop(im))
            else:
                b = boxes[int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))]
                found.append(True)
                out.append(cap_crop(square_crop(im, b)))
        return out, np.array(found)

    def feats(self, crops, bs=48):
        torch, res = self.torch, []
        for i in range(0, len(crops), bs):
            px = self.proc(images=crops[i:i + bs], return_tensors="pt")["pixel_values"].to(self.dev).half()
            with torch.no_grad():
                hs = self.clip(pixel_values=px, output_hidden_states=True).hidden_states
            res.append(torch.cat([hs[l][:, 0, :] for l in LAYERS], 1).float().cpu().numpy().astype(np.float16))
        return np.concatenate(res)


def run(name, ext):
    dest = OUT / f"{name}.npz"
    if dest.exists():
        print(f"{name}: done already", flush=True)
        return
    label, loader = SOURCES[name]
    t = time.time()
    clean_imgs, deg_imgs = [], []
    for k, img in enumerate(loader()):
        try:
            r = random.Random(zlib.crc32(f"{name}{k}".encode()))
            clean_imgs.append(clean(img, r))
            deg_imgs.append(degraded(img, r))
        except Exception as e:     # a corrupt file must not kill a 2000-image source
            print(f"  skip {k}: {type(e).__name__}", flush=True)
    t_load = time.time() - t
    cc, ok1 = ext.crops(clean_imgs)
    dc, ok2 = ext.crops(deg_imgs)
    X, Xd = ext.feats(cc), ext.feats(dc)
    np.savez(dest, X=X, Xd=Xd, y=np.full(len(X), label), ok=ok1, okd=ok2)
    print(f"{name}: {len(X)} images label={label} | no face: {int((~ok1).sum())} clean, {int((~ok2).sum())} degraded | load {t_load:.0f}s total {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or list(SOURCES)
    ext = Extractor()
    for s in which:
        try:
            run(s, ext)
        except Exception as e:
            print(f"{s}: FAILED {type(e).__name__}: {str(e)[:150]}", flush=True)
