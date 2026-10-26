# Public datasets for training and evaluating synthetic-identity detection (face, voice, ID documents, video): licences and access

Research date: 2026-10-24. All facts come from pages fetched in this session; anything not fetched is listed under Gaps. HF stats (downloads, sizes) are snapshots from fetch time. "NC" means non-commercial. Several licences below conflict between sources; the conflict is flagged where it occurs, and the dataset's own licence file should be checked before any commercial use.

## 1. Face images: real and generated faces from matched real sources, many modern generators

### Takeaway
No single public dataset gives matched real and fake faces across modern diffusion, FLUX and commercial generators with a commercial-friendly licence. The best matched-source options are DiffusionFace (Zenodo, CC BY 4.0 on the record, but "research use only" in the README) and DiFF (Apache-2.0 repo, but the pristine images are request-form gated). The widest generator coverage, OpenFake (75 generators incl. FLUX.2, Imagen-4), DF40 and Chameleon, is CC BY-NC or academic-only.

### Cited Findings

**Datasets already in use (for reference)**
- OpenRL/DeepFakeFace: 5.07 GB, four zips of 30,000 images each (about 120k total). Fakes come from Stable Diffusion Inpainting (inpainting.zip), InsightFace (insight.zip) and Stable Diffusion v1.5 (text2img.zip). The real images (wiki.zip) are IMDB-WIKI. The card's metadata says apache-2.0 but the page header says openrail, so the licence is inconsistent. The card gives no statement on consent or usage terms for the IMDB-WIKI source images. — [HF card](https://huggingface.co/datasets/OpenRL/DeepFakeFace)
- 34data/140k-real-fake-faces: HF page returned 401 (not verified; see Gaps).
- garystafford/deepfake-audio-detection (voice): CC-BY-4.0, 1,866 FLAC files (933 real, 933 synthetic), 1.16 GB, 16 kHz mono, 2.5 to 13 s chunks. Fake sources are six TTS platforms: Amazon Polly (209), ElevenLabs (173), Hexgrad Kokoro (68), Hume AI (116), Luvvoice (156), Speechify (211). Real audio is from 14 public YouTube recordings. The card says it suits fine-tuning rather than training from scratch, is English-only, was collected December 2024, and has limited acoustic diversity. — [HF card](https://huggingface.co/datasets/garystafford/deepfake-audio-detection)

**General AI-image detection sets (not face-specific)**
- OpenFake (HF `ComplexDataLab/OpenFake`): licence cc-by-nc-4.0 (NC). The `core` subset has 2.45M rows (train 2.3M, val 58.5k, test 91.4k), plus a `reddit` subset of 36.1k rows. The `model` column has 75 distinct values, including flux.2-dev, flux.1-dev, flux.1-schnell, flux-1.1-pro, imagen-4.0, sd-2.1, sd-3.5, sdxl and hidream-i1-full. Real rows come from `laion` or `pexels`. Row release dates run to 2026-01. The page showed no gating notice (card text not captured), and gave no size in GB. — [HF page](https://huggingface.co/datasets/ComplexDataLab/OpenFake)
- GenImage: over 1M fake/real image pairs. Generators are Midjourney, Stable Diffusion v1.4 and v1.5, ADM, GLIDE, Wukong, VQDM and BigGAN. Real images are ImageNet (same 1000 classes). Download is via Baidu Yunpan (code `ztf1`) or Google Drive (added 2024-03-15). There is no official HF release. A "License" file is linked from the repo, but its text was not retrievable. — [GitHub (GenImage-Dataset/GenImage)](https://github.com/GenImage-Dataset/GenImage)
  - HF community mirrors exist with no licence listed: `jzousz/GenImage` (about 11.9k downloads), `shimei123/Genimage`, `e8035669/GenImage`, `andrew-zhu/genimage-dataset`, `bitmind/GenImage_BigGAN`, `bitmind/GenImage_ADM`. — [HF search API](https://huggingface.co/api/datasets?search=GenImage&limit=10)
- DRCT-2M: released on ModelScope only (`BokingChen/DRCT-2M`). The README references Stable Diffusion v1-4, v2 and inpainting folders. The real source is MSCOCO train2017. The README states no size and no licence, and does not mention Hugging Face or Baidu. — [GitHub README (beibuwandeluori/DRCT)](https://github.com/beibuwandeluori/DRCT); [ModelScope](https://modelscope.cn/datasets/BokingChen/DRCT-2M/files). No HF mirror found by a search for "DRCT" ([HF search API](https://huggingface.co/api/datasets?search=DRCT&limit=10)).
- WildFake: 3,694,313 images (1,013,446 real, 2,680,867 fake), fake images collected from the open-source community; AAAI 2025 version is hierarchical by generator type. A third-party paper cites the repo as `github.com/hy-zpg/AIGC-Image-Detection-Dataset`, which I did not verify. Licence not found. — [arXiv 2402.11843](https://arxiv.org/pdf/2402.11843); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/32363)
- Chameleon (AIDE paper's test set): academic research only, "Commercial use in any form is prohibited." No download link; access is by emailing the author (`tattoo.ysl@gmail.com`). Released 2024-12-29. Contains hard AI-generated images collected online that humans mislabel as real. No size stated. — [AIDE GitHub README](https://github.com/shilinyan99/AIDE)

**Face-specific forgery sets**
- DiffusionFace: covers 11 diffusion models and the tasks unconditional generation, text-guided generation, Img2Img, inpainting and diffusion-based face exchange, plus a real-world internet-sourced evaluation set. — [arXiv 2403.18471](https://arxiv.org/abs/2403.18471)
  - Download is open on Zenodo. Part 1 is record 10865300, CC BY 4.0, 49.7 GB in 16 tar files; filenames suggest ADM, DDIM, DDPM, LDM, PNDM, SD v1.5 and v2.1 variants, plus Real, Inpaint, DiffSwap and MM_CelebA folders. — [Zenodo part 1](https://zenodo.org/records/10865300)
  - Part 2 is record 10865065 (not fetched). The GitHub README says "research use only" and offers takedown on request, which conflicts with the CC BY 4.0 on the Zenodo record. — [GitHub (Rapisurazurite/DiffFace)](https://github.com/Rapisurazurite/DiffFace)
  - A secondary site says the real images are MultiModal-CelebA-HQ. The paper abstract does not name them. — [secondary review](https://themoonlight.io/review/diffusionface-towards-a-comprehensive-dataset-for-diffusion-based-face-forgery-analysis)
- DiFF: over 500,000 images, 13 diffusion-based generation methods under 4 conditions, built from 30,000 text and visual prompts. The repo is Apache-2.0 (unclear whether this covers the data). Synthesized images are a direct Google Drive download; pristine images and prompts are available only through a Google Form "to protect privacy". — [GitHub (xaCheng1996/DiFF)](https://github.com/xaCheng1996/DiFF); [arXiv 2401.15859](https://arxiv.org/pdf/2401.15859). A later paper says it followed "the dataset's licensing agreement" when using DiFF, which implies terms beyond the README ([arXiv 2601.13551](https://arxiv.org/pdf/2601.13551)).
- DF40: 40 forgery methods (10 face-swap, 13 reenactment, 12 entire-face synthesis, 5 face-editing). Source domains are FF++ and Celeb-DF for 31 methods, with others using FFHQ, CelebA, UADFV and FVHQ. Licence is CC BY-NC 4.0 (NC). Size is about 93 GB for the processed test set (fakes only) and about 50 GB for the processed train set (FF domain only). Download is via Google Drive and Baidu (password listed). The main download link and the UADFV link are Google Forms. Real FF++ and CDF videos must be fetched separately; training uses the FF domain only, and Celeb-DF is test-only. No HF release. — [GitHub (YZY-stack/DF40)](https://github.com/YZY-stack/DF40)
- FaceForensics++: Deepfakes, Face2Face, FaceSwap, NeuralTextures, plus FaceShifter. Access is via a Google Form, after which a download script link is sent. Data is under the FaceForensics Terms of Use (text not retrieved); code is MIT. — [GitHub (ondyari/FaceForensics)](https://github.com/ondyari/FaceForensics)
- Celeb-DF v2: 5,639 DeepFake videos made from 590 real "Celeb-real" videos, plus 300 YouTube-real videos; 518 test videos listed. Access is by Google Form or Tencent form under "Terms to Use Celeb-DF" (text not retrieved). Source videos are not owned by the authors; removal requests are accepted. — [GitHub (yuezunli/celeb-deepfakeforensics)](https://github.com/yuezunli/celeb-deepfakeforensics)
- SynthForensics (video): v1 has 6,815 videos from five open-source text-to-video models (Wan2.1, SkyReels-V2, Self-Forcing, CogVideoX, MAGI-1), seeded from FF++ and DFD real videos, each in four compression versions. A later version has 20,445 videos from 8 T2V and 7 I2V generators. The arXiv page is CC BY 4.0, which covers the paper only. No dataset URL or dataset licence found; the FF++ and DFD seed videos carry their own restrictions. — [arXiv 2602.04939](https://arxiv.org/abs/2602.04939); [search summary](https://arxiv.org/html/2602.04939v1); [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/139072)

### Inferences
- The matched-real-source property exists in DiffusionFace (MM-CelebA-HQ real next to diffusion-generated variants), DiFF (pristine images and prompts gated), DF40 (FF++/CDF real) and DRCT-2M (MSCOCO). None of these except DiffusionFace and DiFF are face-focused identity images, and DF40/FF++/Celeb-DF are video-frame faces from a narrow set of sources, so a "FF++-vs-everything" shortcut would replace the current IMDB-WIKI one.
- To break the one-real-source-per-generator shortcut, mix at least two independent real sources per generator and two or more generators per real source. A workable mix from this catalogue is DiffusionFace (CelebA-HQ real), OpenFake (LAION and Pexels real, many generators, NC), DF40 (FF++/CDF real, NC) and the existing FFHQ and IMDB-WIKI sets. Then evaluate leave-one-generator-out and leave-one-real-source-out.
- For a commercial product, the genuinely permissive options found are limited to DiffusionFace on Zenodo (CC BY 4.0 on the record, contradicted by its README) and possibly DiFF (Apache-2.0 repo). Everything else with broad generator coverage (OpenFake, DF40, Chameleon, and probably FF++/Celeb-DF/DFDC terms) is NC, academic-only or form-gated. Underlying real-image sources (ImageNet, LAION, IMDB-WIKI, YouTube) carry their own terms; I did not verify them.

### Gaps
- 34data/140k-real-fake-faces HF page returned 401; licence, size and source not verified.
- GenImage licence file text not retrieved; ImageNet's own terms not checked.
- DRCT-2M size, licence and full generator list not verified (README gives none); ModelScope page not fetched.
- WildFake repo, licence and download method not verified.
- DiffusionFace part 2 (Zenodo 10865065) licence and size not fetched; real-source claim rests on a secondary site.
- DiFF generator names, Google Drive size and the Apache-2.0 scope not verified.
- FF++ and Celeb-DF terms-of-use text (commercial-use position) not retrieved; sizes not given on pages fetched.
- SynthForensics release URL and dataset licence not found.
- No dataset found or checked for commercial-API faces (Midjourney, DALL-E, Imagen) with matched real faces beyond GenImage (Midjourney v5 only, ImageNet classes) and OpenFake (imagen-4.0, flux-1.1-pro).
- Chameleon size not stated.

## 2. Rotated or in-the-wild face orientation data (rotation robustness)

### Takeaway
WIDER FACE is on the HF Hub but is CC BY-NC-ND 4.0 and its pose attribute is only typical or atypical, so it does not provide rotation angles. Multi-oriented FDDB, FDDB and AFLW could not be verified in this session.

### Cited Findings
- WIDER FACE (HF `CUHK-CSE/wider_face`): licence CC BY-NC-ND 4.0, so non-commercial and no derivatives. 32,203 images and 393,703 labeled faces, 3.68 GB, splits train 12,880 / val 3,226 / test 16,097. Per-face attributes are pose (typical 0 / atypical 1), occlusion (none, partial, heavy), blur, expression and illumination. Test bounding boxes are not released (prediction submission is required). The viewer is disabled because the repo uses a loading script. — [HF card](https://huggingface.co/datasets/CUHK-CSE/wider_face)
- Multi-Oriented FDDB GitHub URL I tried (`fsiddiqui/MultiOrientedFDDB`) returned 404; the FDDB site (`vis-www.cs.umass.edu/fddb`) did not resolve; the WIDER FACE official site returned a certificate error. — fetch failures, no source

### Inferences
- WIDER FACE's "no derivatives" clause may block distributing rotated copies, though rotating images at test time for internal evaluation is a different use; get legal confirmation before any redistribution.
- Rotation robustness can be tested without a dedicated dataset by applying controlled in-plane rotations (0, 90, 180, 270 degrees and arbitrary angles) to any face test set, including the permissively licensed ones above. This is a standard evaluation technique, not something the sources above state.

### Gaps
- Multi-oriented FDDB, FDDB and AFLW: location, size and licence not verified (fetch errors). AFLW is known to require a request, but this is not sourced here.
- No dataset found that gives labelled in-plane rotation angles for real and generated faces.

## 3. Voice: anti-spoofing, in-the-wild, codec, and augmentation corpora

### Takeaway
ASVspoof 5 (ODC-By), SpoofCeleb (CC-BY-4.0, gated), CodecFake+ (MIT) and In-The-Wild (CC BY-SA on HF) are usable on HF or Zenodo; MLAAD is CC-BY-NC and gated, and WaveFake is CC-BY-SA. MUSAN (CC BY 4.0) and RIRS_NOISES (Apache 2.0) are clean for augmentation.

### Cited Findings
- ASVspoof 2019 LA: hosted at Edinburgh DataShare (handle 10283/3336, DOI 10.7488/ds/2555). The ODC-By licence appears only in a 2019 announcement, not on the record page, so verify. LA is built on VCTK (107 speakers); LA train/dev/eval cover 20/10/48 speakers. The SASV 2022 evaluation plan forbids using the LA evaluation partition for training or development (challenge rule). — [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3336); [SASV 2022 plan](https://arxiv.org/pdf/2201.10283); [announcement](https://www.auditory.org/postings/2019/384.html)
- ASVspoof 5: Zenodo record 14498691, Open Data Commons Attribution v1.0, 142.3 GB total (protocols 20.7 MB; flac_D 3 parts of about 6.6 GB; flac_E 10 parts of about 8.5 GB; flac_T 5 parts of 7.5 GB). Crowdsourced speech from about 2,000 speakers, more than 20 attacks, seven adversarial attacks included for the first time. Direct download. Creating new spoofed data with the ASVspoof 5 protocol requires emailing info@asvspoof.org. HF mirror: `jungjee/asvspoof5` (142 GB, no gating notice, licence not shown on page, defers to LICENSE.txt). — [Zenodo](https://zenodo.org/records/14498691); [HF](https://huggingface.co/datasets/jungjee/asvspoof5)
- In-The-Wild (HF `mueller91/In-The-Wild`): 37.9 hours (17.2 h fake, 20.7 h real), 58 celebrities and politicians, 8.16 GB single zip (`release_in_the_wild.zip`), ungated. HF card licence is CC BY-SA 4.0, but the Fraunhofer project page says Apache 2.0 (conflict). The card does not say how recordings were obtained or whether speakers consented; it is intended as an evaluation set. — [HF card](https://huggingface.co/datasets/mueller91/In-The-Wild); [Fraunhofer page](https://deepfake-demo.aisec.fraunhofer.de/in_the_wild)
- MLAAD (HF `mueller91/MLAAD`): CC-BY-NC 4.0, "strictly for non-commercial academic research use" (NC). Gated: the card asks users to agree to share contact information; requires an HF login. Size category 100K to 1M clips. The HF README metadata lists 8 languages; the paper v9 describes 140 TTS models, 687.4 hours and 51 languages (version mismatch, so pin the version). Fake audio only; the card says to pair it with M-AILABS for real audio (M-AILABS licence not checked). `reference_speaker` field exists only in v8. — [HF README](https://huggingface.co/datasets/mueller91/MLAAD/resolve/main/README.md); [search summary](https://huggingface.co/datasets/mueller91/MLAAD); [paper v9](https://arxiv.org/html/2401.09512v9)
- WaveFake: Zenodo, CC-BY-SA 4.0 on the v1.0.0 and v1.1.0 records. Counts differ by source: 88,600 clips (v1.0.0), 104,885 (v1.1.0/v1.2.0), 117,985 (paper). Real reference audio (LJSpeech, JSUT) is not redistributed. HF mirror exists: `DeepFense/WaveFake` (licence not verified). — [Zenodo v1.2.0](https://zenodo.org/record/5642694); [Zenodo v1.1.0](https://zenodo.org/record/5270336); [paper](https://arxiv.org/pdf/2111.02813); [HF viewer](https://huggingface.co/datasets/DeepFense/WaveFake/viewer/default/train?p=1323)
- CodecFake+ (HF `CodecFake/CodecFake_Plus_Dataset`): licence MIT; 1,424,357 rows, 101 GB. Subsets CoRS and CoSG, uploaded October 2025. Free download as compressed archives (CoRS split into `.part` files to merge; CoSG a single `.tar.xz`), no gating. The card's "Hugging Face Datasets download" section reads "TBD", so use the archive files directly. Preview rows suggest source utterances are VCTK-style IDs (e.g. p225_001); the upstream corpus licence was not checked. — [HF card](https://huggingface.co/datasets/CodecFake/CodecFake_Plus_Dataset); [paper](https://arxiv.org/abs/2501.08238v2)
- SpoofCeleb (HF `jungjee/spoofceleb`): CC-BY-4.0, 134 GB, gated. The card says to expect 2-3 days to process requests and that the team expects an institutional email. Over 2.5M utterances from 1,251 speakers, built from VoxCeleb1 (VoxCeleb's own terms not checked). Project page lists mirrors: `jungjee/titw`, `jungjee/spoofceleb`, `jungjee/asvspoof5`. TTS system count not stated on pages fetched. — [HF card](https://huggingface.co/datasets/jungjee/spoofceleb); [project page](http://www.jungjee.com/spoofceleb); [paper](https://arxiv.org/pdf/2409.17285)
- MUSAN (OpenSLR 17): CC BY 4.0, about 11 GB, `musan.tar.gz` (mirrors: openslr.trmal.net, openslr.elda.org, openslr.magicdatatech.com). — [OpenSLR 17](https://www.openslr.org/17/)
- RIRS_NOISES (OpenSLR 28): Apache 2.0, 1.3 GB, `rirs_noises.zip`; real RIRs and noises from RWCP, REVERB 2014 and AIR, plus simulated RIRs and MUSAN-derived point-source noises; 16 kHz, 16-bit. — [OpenSLR 28](https://www.openslr.org/28/)

### Inferences
- For a commercially usable voice stack, the verified-permissive options are ASVspoof 5 (ODC-By), SpoofCeleb (CC-BY-4.0, but built on VoxCeleb1), CodecFake+ (MIT), garystafford (CC-BY-4.0), MUSAN and RIRS_NOISES. MLAAD (NC) is best used only as an out-of-domain test set, which is also how its card suggests using it.
- Treat ASVspoof 2019 LA and In-The-Wild as the weakest evaluation pairing: In-The-Wild's CC BY-SA vs Apache conflict should be resolved before any redistribution.

### Gaps
- ASVspoof 2021 (LA, DF): not researched or fetched in this session.
- FakeOrReal (FoR): a search did not find it; location and licence unverified.
- HF mirror `SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA` and `.../InTheWild` (the team's current ones) not fetched; licence and size unverified.
- MLAAD gating wording conflicts (contact-info agreement vs login only); M-AILABS licence not checked.
- SpoofCeleb TTS system count and the data's request-form specifics beyond the HF gate not found.
- VoxCeleb1, VCTK, LJSpeech, JSUT upstream licences not checked.
- RIRS_NOISES component licences (RWCP, REVERB, AIR) not checked.

## 4. ID documents

### Takeaway
IDNet is the only large synthetic ID-fraud dataset found; it is open on Zenodo (CC0 on the record fetched, CC BY 4.0 in the paper) but split across many records and about 400 to 490 GB. SIDTD and MIDV-500/2020 are smaller and their licence terms need checking.

### Cited Findings
- IDNet: Zenodo record count and size are 597,900 images (about 400 GB), but arXiv says 837,060 images (about 490 GB), so confirm the version. Covers driver licences from 10 US states and passport/ID cards from 10 European countries (20 document types). Each zip holds the original synthetic document, four fraud patterns (text field replacement, face morphing, portrait substitution, mixed) and metadata. Record 13852263 (v3, 2024-09-29) lists CC0 1.0, open access; part 2 is 49.3 GB (AZE.zip 14.9 GB, SRB.zip 34.4 GB). Portraits are synthetic and supplied by generated.photos (its terms not checked). Funded by US DHS. The arXiv page links CC BY 4.0. No HF release was found on the arXiv page. — [Zenodo v3](https://zenodo.org/records/13852263); [arXiv 2408.01690](https://arxiv.org/abs/2408.01690); [search listing of parts](https://zenodo.org/records/10574012)
- SIDTD: synthetic ID and travel document dataset built from MIDV-2020 bona fide documents, with forged variants. Licence is CC BY-SA, but copies of the paper give version 2.5 or 4.0; the paper says it inherits MIDV-2020's licence. Replication data is listed on b2find. — [arXiv 2401.01858](https://arxiv.org/pdf/2401.01858); [b2find](https://b2find.eudat.eu/dataset/cdf025d8-fa99-5408-a4e3-277c52c85b1f)
- MIDV-500: 500 video clips, 50 document types, at `ftp://smartengines.com/midv-500/`. MIDV-2020: 1,000 video clips, 2,000 scans and 1,000 photos of 1,000 unique mock documents, at `ftp://smartengines.com/midv-2020` and `http://l3i-share.univ-lr.fr`. Source document images are public-domain or openly licensed with attribution; no dataset-level licence file was found. — [MIDV-500 paper](https://arxiv.org/pdf/1807.05786); [MIDV-2020 paper](https://arxiv.org/pdf/2107.00396); [Smart Engines whitepaper](https://smartengines.com/wp-content/uploads/2020/04/datasets-of-id-documents-midv-500.pdf)

### Inferences
- IDNet and SIDTD are synthetic, which avoids real PII, but their forgeries are template-based edits (field replacement, portrait swap, morphing), so a detector trained only on them may not transfer to generative-AI-made IDs. This is a judgment from the fraud-pattern list, not a tested result.

### Gaps
- IDNet: which Zenodo parts and exact total sizes per part; whether any HF mirror exists.
- SIDTD: exact download URL, size and which CC BY-SA version applies.
- MIDV-500/2020: dataset licence terms not located; FMIDV and other ID datasets not researched.
- No dataset found for AI-generated (diffusion) ID photos or full ID cards beyond IDNet's synthetic portraits.

## 5. Video and multimodal

### Takeaway
Most video sets are NC or form-gated: FakeAVCeleb (request form), LAV-DF and AV-Deepfake1M (CC BY-NC 4.0, on HF), AV-Deepfake1M++ (EULA registration, "other" licence). DFDC terms conflict between sources.

### Cited Findings
- FakeAVCeleb: 20,000 videos (500 real, 19,500 fake), 500 subjects, 4 generation methods, with real and cloned audio and fine-grained labels. Data released under the FakeAVCeleb request forms (Google form; link sent after acceptance); code MIT. Rights cleared is "No". — [GitHub (DASH-Lab/FakeAVCeleb)](https://github.com/DASH-Lab/FakeAVCeleb)
- DFDC: full set over 100,000 clips from 3,426 paid actors; access requires a request and acceptance of terms of service (text not found). An OpenDataLab mirror lists Apache 2.0, which conflicts with a presumed NC reading and is unverified. — [DFDC preview paper](https://arxiv.org/pdf/1910.08854); [DFDC paper summary](https://deepfake-demo.aisec.fraunhofer.de/related_work/2006.07397); [OpenDataLab](https://opendatalab.com/OpenDataLab/DFDC)
- AV-Deepfake1M (HF `ControlNet/AV-Deepfake1M`): CC BY-NC 4.0 (NC), gated (accept terms), 404 GB, more than 1M videos from more than 2K subjects, distributed as multi-volume archives (`train.zip.001`, extract with 7z). — [HF card](https://huggingface.co/datasets/ControlNet/AV-Deepfake1M); [arXiv 2311.15308](https://arxiv.org/abs/2311.15308)
- AV-Deepfake1M++ (HF `ControlNet/AV-Deepfake1M-PlusPlus`): licence "other"; gated, requires registration and EULA at `deepfakes1m.github.io/2025/registration`; 1.46 TB; train 1.10M (about 0.30M real, 0.80M fake), validation 0.08M, TestA 0.83M, TestB 0.05M; test labels not public. — [HF card](https://huggingface.co/datasets/ControlNet/AV-Deepfake1M-PlusPlus)
- LAV-DF (HF `ControlNet/LAV-DF`): repo under CC BY-NC 4.0 plus terms and conditions to agree to; download from OneDrive, Google Drive or HF; no request form mentioned; size not stated. — [GitHub (ControlNet/LAV-DF)](https://github.com/ControlNet/LAV-DF)

### Inferences
- Only the AV-Deepfake1M family and LAV-DF are streamable from the HF Hub for Colab, but at 404 GB to 1.46 TB they are not practical to stream whole; sub-sampling is needed.

### Gaps
- DFDC terms-of-service text and the true commercial-use position; official download host.
- FakeAVCeleb total size in GB; LAV-DF size.
- Whether AV-Deepfake1M's CC BY-NC 4.0 and its separate terms conflict.

## 6. Hugging Face Hub availability and download sizes (quick reference)

### Takeaway
Of the datasets verified, these are on the HF Hub: OpenFake, CodecFake+, In-The-Wild, MLAAD, SpoofCeleb, ASVspoof 5, WaveFake (mirror), WIDER FACE, AV-Deepfake1M(++), LAV-DF, and community mirrors of GenImage. Face sets that are not on HF include DiffusionFace and DiFF (Zenodo and Google Drive), DF40 (Google Drive and Baidu), DRCT-2M (ModelScope) and Chameleon (email).

### Cited Findings
Columns: dataset, HF id or location, size, licence, access.
- OpenFake: `ComplexDataLab/OpenFake`; 2.45M core rows (GB not shown); CC BY-NC 4.0; no gating notice seen — [HF](https://huggingface.co/datasets/ComplexDataLab/OpenFake)
- OpenRL/DeepFakeFace: `OpenRL/DeepFakeFace`; 5.07 GB; apache-2.0 vs openrail (conflict) — [HF](https://huggingface.co/datasets/OpenRL/DeepFakeFace)
- GenImage mirrors: `jzousz/GenImage` and others; size not shown; licence not listed — [HF search API](https://huggingface.co/api/datasets?search=GenImage&limit=10)
- WIDER FACE: `CUHK-CSE/wider_face`; 3.68 GB; CC BY-NC-ND 4.0 — [HF](https://huggingface.co/datasets/CUHK-CSE/wider_face)
- In-The-Wild: `mueller91/In-The-Wild`; 8.16 GB; CC BY-SA 4.0 on card; ungated — [HF](https://huggingface.co/datasets/mueller91/In-The-Wild)
- MLAAD: `mueller91/MLAAD`; 100K to 1M clips, GB not shown; CC-BY-NC 4.0; gated — [HF README](https://huggingface.co/datasets/mueller91/MLAAD/resolve/main/README.md)
- ASVspoof 5: `jungjee/asvspoof5` or Zenodo 14498691; 142 GB; ODC-By 1.0 (Zenodo) — [Zenodo](https://zenodo.org/records/14498691)
- SpoofCeleb: `jungjee/spoofceleb`; 134 GB; CC-BY-4.0; gated (2-3 days, institutional email) — [HF](https://huggingface.co/datasets/jungjee/spoofceleb)
- CodecFake+: `CodecFake/CodecFake_Plus_Dataset`; 101 GB; MIT; ungated — [HF](https://huggingface.co/datasets/CodecFake/CodecFake_Plus_Dataset)
- WaveFake mirror: `DeepFense/WaveFake`; size not fetched; licence unverified (Zenodo original CC-BY-SA 4.0) — [HF viewer](https://huggingface.co/datasets/DeepFense/WaveFake/viewer/default/train?p=1323)
- garystafford/deepfake-audio-detection: 1.16 GB; CC-BY-4.0 — [HF](https://huggingface.co/datasets/garystafford/deepfake-audio-detection)
- AV-Deepfake1M: `ControlNet/AV-Deepfake1M`; 404 GB; CC BY-NC 4.0; gated — [HF](https://huggingface.co/datasets/ControlNet/AV-Deepfake1M)
- AV-Deepfake1M++: `ControlNet/AV-Deepfake1M-PlusPlus`; 1.46 TB; "other"; EULA — [HF](https://huggingface.co/datasets/ControlNet/AV-Deepfake1M-PlusPlus)
- LAV-DF: `ControlNet/LAV-DF`; size not stated; CC BY-NC 4.0 — [GitHub](https://github.com/ControlNet/LAV-DF)
- Off-HF sources: DiffusionFace on Zenodo 10865300 and 10865065 ([part 1](https://zenodo.org/records/10865300)); DF40 on Google Drive and Baidu ([GitHub](https://github.com/YZY-stack/DF40)); DRCT-2M on ModelScope ([GitHub](https://github.com/beibuwandeluori/DRCT)); IDNet on Zenodo ([record](https://zenodo.org/records/13852263)); MUSAN and RIRS_NOISES on OpenSLR ([17](https://www.openslr.org/17/), [28](https://www.openslr.org/28/))

### Inferences
- Easiest Colab streaming candidates are OpenFake (`load_dataset` with streaming), In-The-Wild (8 GB), WIDER FACE (3.7 GB, but a loading script) and WaveFake. The others are large archives better downloaded to Drive or fetched in parts. Streaming support was not tested here.
- Anything over about 100 GB (ASVspoof 5, SpoofCeleb, CodecFake+, DF40 test, IDNet, AV-Deepfake1M) needs partial download or a subset plan.

### Gaps
- HF viewer and streaming were not tested for any dataset; several viewers errored (In-The-Wild, DeepFakeFace, ASVspoof 5).
- The team's current HF mirrors `SpeechAntiSpoofingBenchmarks/*` and `34data/140k-real-fake-faces` were not verified.
- OpenFake size in GB, gating and the dataset card's limitations section were not captured.
