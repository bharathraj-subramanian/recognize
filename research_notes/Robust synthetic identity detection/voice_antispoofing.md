# Voice anti-spoofing (audio deepfake detection) robust to noise, codecs and real-world conditions

Research status: about 20 tool calls. Primary papers were fetched where possible; several claims come from search-engine summaries of papers and are flagged "(secondary)". Official ASVspoof 5 per-team tables are only in figures, so exact top-team EERs are a gap. The coordinator asked for a verified-so-far file; all unverified items are in Gaps. Current as of October 2026. Papers dated before 2025 are labelled "older".

## 1. Best systems on ASVspoof 5, In-the-Wild, MLAAD and related benchmarks (SSL front-ends + AASIST, Nes2Net, SLS, XLSR-Mamba), with codec/noise results

### Takeaway
Large SSL front-ends (XLS-R, WavLM, wav2vec2) dominate every open-condition ranking. The back-end matters less than the front-end size, the training data and the augmentation. The official ASVspoof 5 report says performance degrades under neural codecs (Encodec is the hardest condition) and adversarial attacks. The best published In-the-Wild numbers (0.73 to about 7% EER) come from ASVspoof 2019 or mixed training plus a big SSL front-end. The public Gustking checkpoint's In-the-Wild drop is consistent with an ASVspoof 2019-only fine-tune.

### Cited Findings
**ASVspoof 5 official overview (2026)**
- The ASVspoof 5 evaluation overview covers 53 teams. Its abstract says "performance degrades under adversarial attacks and the application of neural encoding/compression schemes", and it includes a calibration study. — [arXiv 2601.03944](https://arxiv.org/abs/2601.03944)
- Track 1 closed condition: T32 had the lowest minDCF and EER, T24 the lowest Cllr and actDCF, and 27 teams beat the best baseline (B02, AASIST). Exact values are only in figures. — [arXiv 2601.03944 HTML](https://arxiv.org/html/2601.03944v3)
- Closed condition used no SSL front-ends (restricted training data). In the open condition wav2vec2 and WavLM front-ends dominated, usually with lightweight back-ends (MLP, LCNN). — [arXiv 2601.03944 HTML](https://arxiv.org/html/2601.03944v3)
- Codec difficulty order in Track 1: Encodec and Encodec+MP3 hardest, then 8 kHz DSP codecs, then 16 kHz DSP codecs. T32 (closed) scored minDCF 0.35 on Encodec versus 0.55 for the second-best system. In the open condition the top 3 systems scored below 0.2 minDCF on Encodec. — [arXiv 2601.03944 HTML](https://arxiv.org/html/2601.03944v3)
- Adversarial attacks: Malafide raised minDCF substantially for attack A18, and Malacopula hurt A27 and A30. The concatenative MaryTTS attack A19 stayed the hardest in the closed condition. — [arXiv 2601.03944 HTML](https://arxiv.org/html/2601.03944v3)
- Cross-dataset (Table IV): four top systems reached 3.3 to 4.3% EER on the ASVspoof 5 subset but exceeded 10% EER on the other subsets, except T43 on In-the-Wild (6.85%). — [arXiv 2601.03944 HTML](https://arxiv.org/html/2601.03944v3)
- Earlier ASVspoof 5 system papers (2024): Fraunhofer SIT reported open-condition minDCF 0.174 with a large SSL front-end and closed-condition minDCF 0.589. They found heavy augmentation helped non-SSL front-ends but hurt SSL ones in their setting. — [search summary of arXiv entry, secondary](https://publica.fraunhofer.de/handle/publica/478961) (page itself not fetched)
- BUT (Brno) used ResNet18 in the closed condition and SSL front-ends with MHFA pooling in the open condition. — [arXiv 2408.11152](https://arxiv.org/pdf/2408.11152)

**Back-end comparison on In-the-Wild (older, Nes2Net paper, arXiv 2504.05657 v2, Oct 2025)**
- Table VII, In-the-Wild EER %, best (mean of 3 runs). The training set is ASVspoof 2019. The front-end is listed as wav2vec 2.0 for the baselines, and the paper's table does not state the Nes2Net front-end for In-the-Wild.
  - Nes2Net-X 5.52 (6.60)
  - Nes2Net 5.80 (7.06)
  - LSR+LSA 5.54 (with extra augmentation) / 5.92
  - Mamba 6.71
  - SLS 7.46 (8.87)
  - TCM 7.79
  - Conformer 8.42
  - MoE 9.17
  - RawNet&AASIST 10.46
  — [Nes2Net HTML v2](https://arxiv.org/html/2504.05657v2)
- ASVspoof 5, WavLM front-end, MUSAN+RIR augmentation (RawBoost not used). Params, MMACs, CLLR, minDCF, EER:

  | Back-end | Params | MMACs | CLLR | minDCF | EER % |
  |---|---|---|---|---|---|
  | AASIST (re-implemented) | 447k | 707.65 | 0.9587 | 0.1645 | 6.08 |
  | Nes2Net | 511k | 58.11 | 0.7912 | 0.1568 | 6.13 |
  | Nes2Net-X | 511k | 91.35 | 0.7344 | 0.1535 | 5.92 |

  Nes2Net's advantage is mainly compute (about 12x fewer MACs than AASIST) and CLLR/minDCF, not EER. SLS has 23.4M params versus 1.9M for Mamba. — [Nes2Net HTML v2](https://arxiv.org/html/2504.05657v2)
- SLS (XLS-R + sensitive layer selection), ACM MM 2024, older: 1.92% EER on ASVspoof 2021 DF and 7.46% on In-the-Wild. — [search summary of ACM paper DOI 10.1145/3664647.3681345](https://unpaywall.org/10.1145%2F3664647.3681345)
- XLSR-Mamba (Xiao & Das), older (Nov 2024): dual-column bidirectional Mamba on wav2vec 2.0, code at github.com/swagshaw/XLSR-Mamba. — [arXiv 2411.10027](https://arxiv.org/html/2411.10027v2) (EERs not retrieved)
- Fake-Mamba: 0.97%, 1.74% and 5.85% EER on ASVspoof 21 LA, 21 DF and In-the-Wild, code at github.com/xuanxixi/Fake-Mamba. — [search summary, secondary](https://arxiv.org/pdf/2601.20510); not independently verified.
- Fraunhofer SIT, ICTAI 2025: XLS-R 2B front-end with a "GF" back-end reached 0.73% EER on In-the-Wild, with training-set composition and large front-ends identified as key. Only the abstract-level snippet was seen. — [search summary, secondary](https://www.athene-center.de/en/research/publications/real-world-audio-deepfake-detection-using-ssl-base-4837)

**Production-like system closest to our setup (XLS-R 300M, trained on ASVspoof 2019 LA), arXiv 2507.01750 (2025)**
- Front-end comparison, average EER over their test sets (Table II): XLS-R 300M 4.26%, XLS-R 1B 3.60% (about 3x the parameters), XLSR-53 7.14%, WavLM Large 7.26%, Whisper Medium encoder 11.34%.
- Chosen model: XLS-R 300M, a small MLP head (Linear 512-64-2) with temporal average pooling, 0.3 to 3.4 kHz bandpass preprocessing, 3.5 s training segments, evaluation in 3.5 s windows with a 0.5 s step.
- Training on ASVspoof 2019 LA only, In-the-Wild EER by augmentation: none 5.78, AWGN 6.57, RawBoost 4.29, RawBoost+proprietary 2.12. ASVspoof 5 test EER for the same configs: 10.90, 10.65, 11.87, 19.26. Note that AWGN made In-the-Wild worse (5.78 to 6.57) in this setup.
- Final model (config R: ASVspoof 2019 LA plus proprietary data, with AWGN, RIR and RawBoost): average EER 2.61%, ASVspoof 5 test 4.48%, In-the-Wild 3.19%, M-AILABS/MLAAD 4.42%, ASVspoof 2021 DF hidden 5.06%, LA hidden 7.82%.
  — [arXiv 2507.01750](https://arxiv.org/html/2507.01750)

**Other benchmark facts**
- In-the-Wild: 58 celebrities and politicians, 37.9 h total (17.2 h fake, 20.7 h real), from online videos. Introduced in Müller et al., Interspeech 2022, which re-implemented 12 architectures and concluded generalization was overestimated. — [arXiv 2203.16263](https://arxiv.org/pdf/2203.16263); [dataset listing](https://catalogue.yorvoice.york.ac.uk/catalogue/PE76BJ48)
- MLAAD v9 (17 Jan 2026): 140 TTS models, 51 languages, 687.4 h (a catalogue entry says 678.3 h and 78 architectures, so the sources disagree). Training on ASVspoof19 gives the best SSL-W2V2 result on ASVspoof21-DF, Fake-or-Real, In-the-Wild and MLAAD, while training on MLAAD is best on ASVspoof19, 21-LA, Voc.v and WaveFake. — [arXiv 2401.09512 v9](https://arxiv.org/html/2401.09512v9) (the training-matrix result is from a search summary of an older version)
- Unmasking Deepfakes (arXiv 2501.05545): wav2vec2/XLS-R + ResNet34 trained end-to-end on ASVspoof 5. Fusion gave 2.58 to 2.71% eval EER (Table 12 and Table 8 disagree in the paper). Single-model EER was 8.34% with no augmentation. — [arXiv 2501.05545 v2](https://arxiv.org/html/2501.05545v2)
- Codecfake (older, 2024): codec-trained detectors outperform vocoder-trained ones; unseen-codec generalization remains hard. — [arXiv 2405.04880](https://arxiv.org/pdf/2405.04880)

### Inferences
- The In-the-Wild gap is mainly a training-data and augmentation story. Our 0.942 clean AUC is plausible for a 300M XLS-R fine-tuned on ASVspoof 2019 only. The papers above show 3 to 7% EER on In-the-Wild after RawBoost or a more diverse training set.
- The garystafford set (a lab-style set of TTS/voice-conversion clones, unlike ASVspoof) at 0.414 AUC under noise suggests the detector's decision shifts toward "fake" or "real" for all noisy clips, so AUC falls below chance when noise acts as a spoof-correlated shortcut. This is unverified. A per-class score-shift check (mean score of real versus fake before and after noise) would confirm it.
- A 300M XLS-R with a light head is a reasonable T4 target. Going to XLS-R 1B gives only about 0.7 points average EER in 2507.01750 at 3x cost, so it is not worth it on a free T4.
- Nes2Net is a compute saver (about 58 to 91 MMACs versus 707 for AASIST), not an accuracy breakthrough on ASVspoof 5 (EER 5.92 versus 6.08). Swapping the head is lower priority than fixing the data.

### Gaps
- Exact minDCF/EER per top team in ASVspoof 5 Track 1 (values only in figures of the overview paper). The tail of the overview page (last 21k characters) was not read.
- Codec-by-codec EER for the best ASVspoof 5 open systems was not found in text.
- Nes2Net front-end used for In-the-Wild numbers, and any Nes2Net/SLS/XLSR-Mamba EER under additive noise, were not found.
- XLSR-Mamba EER figures were not retrieved (abstract not fetched).
- AUDDT benchmark (arXiv 2509.21597, github.com/MuSAELab/AUDDT) looks directly relevant (unified benchmark with a W2V-AASIST baseline), but its PDF text was unreadable and its results were not extracted.
- No published measurement of white-noise at 10 dB on In-the-Wild for these systems was found.

## 2. Augmentation recipes that improve noise/codec robustness, with measured gains

### Takeaway
RawBoost is the best-supported cheap recipe, and compression augmentation helps on codec-heavy test sets, but evidence is mixed and setup-dependent. The most solid measured gain on our training regime (XLS-R 300M, ASVspoof 2019 LA only) is: RawBoost lowers In-the-Wild EER (5.78 to 4.29), plain AWGN alone does not, and AWGN+RIR+RawBoost lowers ASVspoof 5 EER from 7.68 to 3.57. Encodec augmentation had almost no effect.

### Cited Findings
- RawBoost (Tak et al., 2022, older) improved a raw end-to-end baseline by 27% relative on ASVspoof 2021 LA and needs no extra noise or impulse-response data. — [arXiv 2111.04433](https://arxiv.org/pdf/2111.04433)
- ASVspoof 5, XLS-R 53 + ResNet34, EER dev/eval: none 3.20/8.34, compression (CC) 2.86/6.15, RawBoost (RR) 5.56/6.11, CC+RR 3.51/6.14, MaskedSpec Bands + CC 1.36/4.53, MaskedFeature Gauss + CC 1.38/5.22. Compression and RawBoost each gave about 25% relative gain on eval, and the combination added nothing over either alone; spectrogram-style masking of SSL input added a further gain. — [arXiv 2501.05545 v2](https://arxiv.org/html/2501.05545v2)
- Same paper: ASVspoof 5+ (pretraining the front-end on ASVspoof 5 with compression) with MSB+CC gave eval EER 4.44. Note: that paper restricted itself to a small, diverse set of codecs and bitrates for compute reasons. — [arXiv 2501.05545 v2](https://arxiv.org/html/2501.05545v2) and [summary of the same paper](https://arxiv.org/pdf/2501.05545)
- ASVspoof 5 test EER, XLS-R 300M trained on ASVspoof 2019 LA (Table VI): none 7.68, Encodec aug 7.58, AWGN+RIR+RawBoost 3.57, adding resampling 4.98. — [arXiv 2507.01750](https://arxiv.org/html/2507.01750)
- In the same paper, RawBoost raised ASVspoof 5 test EER (10.90 to 11.87) while improving In-the-Wild (5.78 to 4.29). Adding proprietary MP3/M4A-compressed real speech plus 28-vocoder fakes raised ASVspoof 5 EER to 19.26 for config E, then the final recipe fixed that with a teacher model and AWGN+RIR+RawBoost (4.48). The authors attribute the ASVspoof 5 failure to real (bona fide) audio that was codec-compressed, since the model was near-perfect on every attack. — [arXiv 2507.01750](https://arxiv.org/html/2507.01750)
- Nes2Net's ASVspoof 5 recipe used MUSAN and RIR augmentation, WavLM front-end (EER 5.92 to 6.13). RawBoost was Algo4 (series 1+2+3) for ASVspoof 2019/2021 runs. — [Nes2Net HTML v2](https://arxiv.org/html/2504.05657v2)
- Fraunhofer SIT (2024, secondary): heavy augmentation helped non-SSL front-ends but hurt SSL ones. — [search summary](https://publica.fraunhofer.de/handle/publica/478961)
- WeDefense toolkit lists RawBoost25 and codec simulation as built-in augmentations, with calibration utilities. — [WeDefense summary, secondary](https://arxiv.org/html/2601.15240v1), repo [github.com/zlin0/wedefense](https://github.com/zlin0/wedefense)
- Codecfake: training on codec-resynthesised audio lowers EER on in-distribution codecs but unseen codecs remain a problem. — [arXiv 2405.04880](https://arxiv.org/pdf/2405.04880)

### Inferences
- For our fine-tune, a recipe grounded in the measured evidence: RawBoost (series 1+2+3 style) + MUSAN/RIR/AWGN at a spread of SNRs + a small diverse codec set applied to both real and fake clips with equal probability. Applying codecs to only one class creates a shortcut (the 2507.01750 ASVspoof 5 failure is that shortcut seen from the test side).
- Randomise SNR from roughly 0 to 30 dB with several noise types (white, babble, MUSAN music/noise), not only white noise. The additive-noise collapse on garystafford suggests the model is not seeing diversity at 10 dB.
- Because SSL front-ends can be hurt by very heavy augmentation (Fraunhofer, secondary), apply each augmentation with moderate probability (for example 0.5 overall) and keep a clean-only validation set to guard against regressions.
- A 0.3 to 3.4 kHz bandpass (telephony band) was used by 2507.01750 and may help codec robustness, but it was not ablated in isolation in that paper, so treat it as a hypothesis for our 16 kHz production audio.
- Since Encodec augmentation added little, do not spend scarce CPU budget on neural codecs; DSP codecs in the user's list (AAC, MP3, Opus, mu-law, a-law, Vorbis) match what the ASVspoof 5 report says are the lesser difficulty classes.

### Gaps
- No controlled ablation of codec augmentation with bitrate sweeps (the search found none).
- Measured gain of MUSAN+RIR alone versus RawBoost alone on In-the-Wild was not found (only the combined configs).
- No source measuring how much augmentation reduces the specific noise/Opus failure on garystafford-style data.
- Effect sizes above are from different training sets and model sizes, so are not directly comparable across papers.

## 3. Public pretrained checkpoints (Hugging Face, GitHub): licences, sizes, out-of-domain performance

### Takeaway
Few downloadable checkpoints have credible out-of-domain numbers. The Gustking model has an Apache-2.0 licence but no stated training data or limitations. Research-grade checkpoints exist in the Nes2Net, DeepFense, WeDefense and AUDDT ecosystems, but most are trained on ASVspoof 2019 or CtrSVDD, and some require accepting the XLS-R-2B licence.

### Cited Findings
- Gustking/wav2vec2-large-xlsr-deepfake-audio-classification: Apache-2.0, about 0.3B params (F32 safetensors), base facebook/wav2vec2-xls-r-300m via an intermediate gender-recognition fine-tune, no training dataset stated, no limitations section. Reported: ASVspoof2019 eval subset accuracy 0.9286, precision 0.9999, recall 0.9205, F1 0.9363, EER 0.0401. About 10k downloads last month. — [model card](https://huggingface.co/Gustking/wav2vec2-large-xlsr-deepfake-audio-classification)
- Nes2Net official repo: Apache-2.0, checkpoints are WavLM_Nes2Net, WavLM_Nes2Net_X and WavLM_Nes2Net_X_SeLU, trained on CtrSVDD (singing-voice deepfakes, EER 2.0 to 2.7%). Hosted on Google Drive, with a Hugging Face mirror announced in March 2026 (nielsr/nes2net-checkpoints). The README says speech datasets (ASVspoof 19/21, In-the-Wild, ASVspoof 5) are in separate repos. — [GitHub](https://github.com/Liu-Tianchi/Nes2Net)
- DeepFense (Hugging Face org "DeepFense"): many trained checkpoints (for example ASV19 and CodecFake) with a CLI to list and download. Each repo has best_model.pth and config.yaml. The 01Yassine/AugAll_SpeechModel repo (wav2vec2 XLS-R-2B + AASIST) is gated and needs accepting the XLS-R-2B licence and the DeepFense framework; input 16 kHz mono, 64600 samples. — [DeepFense HF docs](https://deepfense.readthedocs.io/en/latest/07_huggingface_hub/); [AugAll model](https://huggingface.co/01Yassine/AugAll_SpeechModel)
- AUDDT benchmark toolkit (MuSAELab) provides a W2V-AASIST baseline (XLSR-300M + AASIST, fine-tuned only on ASVspoof 2019 train) whose weights are said to be public. — [search summary of arXiv 2509.21597](https://arxiv.org/pdf/2509.21597), repo [github.com/MuSAELab/AUDDT](https://github.com/MuSAELab/AUDDT)
- lab260/AASIST3 is marked outdated and not the weights used in the paper (replacement: lab260/Spectra-AASIST3). — [HF](https://huggingface.co/lab260/AASIST3)
- WeDefense (github.com/zlin0/wedefense) offers pretrained models, TorchScript export, RawBoost and codec augmentation, calibration; which backbones/datasets are covered was not confirmed. — [WeDefense summary](https://arxiv.org/html/2601.15240v1)
- XLSR-Mamba code: [github.com/swagshaw/XLSR-Mamba](https://github.com/swagshaw/XLSR-Mamba); Fake-Mamba code: [github.com/xuanxixi/Fake-Mamba](https://github.com/xuanxixi/Fake-Mamba) (search summaries; licences and checkpoints not checked).
- In-the-Wild dataset is on Hugging Face as mueller91/In-The-Wild. — [HF dataset](https://huggingface.co/datasets/mueller91/In-The-Wild)

### Inferences
- Gustking's EER 4.0% on its own ASVspoof2019 subset, high precision and lower recall, matches our observation that clean ASVspoof2019 is strong but other domains are not; the model card gives no basis to expect In-the-Wild robustness.
- The most reproducible route for us is not a download but the recipe in 2507.01750 (XLS-R 300M + small head + RawBoost + AWGN/RIR), which is the same backbone family as our production model. A pretrained W2V-AASIST (AUDDT) is a useful comparison baseline.
- Licence caution: the XLS-R base model is Apache-2.0 per Hugging Face convention (not re-verified here), but any gated XLS-R-2B derivatives carry extra terms. In-the-Wild and ASVspoof data licences were not checked.

### Gaps
- Licences of ASVspoof 2019/5, MLAAD, In-the-Wild datasets and of WeDefense/DeepFense/AUDDT code were not verified.
- Which datasets WeDefense's released checkpoints were trained on.
- Parameter counts/VRAM for DeepFense checkpoints and their out-of-domain numbers.
- No verified, widely-used HF checkpoint trained with codec+noise augmentation and reporting In-the-Wild EER was found.

## 4. Making augmentation fast on a 2-CPU Colab T4

### Takeaway
The sourced evidence here is thin. The key verified fact is that torchaudio's in-memory codec path (AudioEffector in torchaudio.io) was deprecated in 2.8 and removed in 2.9, so new Colab images may break existing augmentation code. The speed-up strategies below are engineering inferences, not benchmarked.

### Cited Findings
- torchaudio.io.AudioEffector is documented as deprecated in 2.8 and to be removed in 2.9, as part of moving TorchAudio into a maintenance phase. The 2.9 docs say APIs deprecated in 2.8 were removed, and decoding/encoding is being consolidated into TorchCodec. — [AudioEffector 2.8 docs](https://docs.pytorch.org/audio/2.8/generated/torchaudio.io.AudioEffector.html); [torchaudio 2.9 docs](https://docs.pytorch.org/audio/2.9.0/_sources/torchaudio.rst.txt); [maintenance issue](https://github.com/pytorch/audio/issues/3902)
- Since torchaudio 2.1, functional.apply_codec writes temporary files; AudioEffector (FFmpeg binding) is the in-memory option. Tutorial examples show 8-bit mu-law, G.722 and Vorbis codecs. — [torchaudio 2.1 release notes](https://newreleases.io/project/github/pytorch/audio/release/v2.1.0); [tutorial](https://pytorch.org/audio/main/tutorials/audio_data_augmentation_tutorial.html)
- SpeechBrain has a codec augmentation wrapper built on torchaudio's codec augmentation; its source notes a limit of 16 samples per batch with FFmpeg2 (not verified against torchaudio). — [SpeechBrain source](https://speechbrain.readthedocs.io/en/v1.0.3/_modules/speechbrain/augment/codec.html)
- WeDefense advertises built-in RawBoost and codec simulation. — [WeDefense summary](https://arxiv.org/html/2601.15240v1)
- 2507.01750 used 3.5 s training segments, i.e. short crops reduce the cost of every augmentation. — [arXiv 2507.01750](https://arxiv.org/html/2507.01750)

### Inferences
- Pre-render once, train many epochs: encode each training clip with each codec (AAC, MP3, Opus at 2 to 3 bitrates, mu-law, a-law, Vorbis) one time into a cached tensor/FLAC set (at 3.5 s and 16 kHz, 100k clips is only tens of GB at 16-bit, probably less if cropped), then sample a random variant per step. This turns the 5 clips/s ffmpeg-bound pipeline into a disk/GPU-bound one. Unmeasured.
- Move the cheap augmentations to GPU: additive noise at a sampled SNR, RIR convolution (FFT conv), gain, band-pass, and RawBoost-style filtering are all tensor operations, so they can run batched on the T4 while the DataLoader only reads cached audio.
- Keep only the truly CPU-bound step (ffmpeg codecs) out of the training loop, or limit it to a small random fraction of each batch run in 2 worker processes with a persistent ffmpeg pipe instead of spawning one process per clip.
- Crop to 3.5 s before applying codecs to cut ffmpeg time proportionally.
- Pin torchaudio below 2.9 or use TorchCodec/ffmpeg subprocess if you rely on AudioEffector. Check the Colab image's torchaudio version before the run.
- Use fp16 and gradient checkpointing on XLS-R 300M for a 16 GB T4, and consider freezing the CNN feature encoder (standard practice, not verified from a source here).

### Gaps
- No benchmark of ffmpeg versus torchaudio codec throughput per clip on 2 cores was found.
- No source for GPU-resident MP3/Opus/AAC encoding; all of these appear to be CPU codecs.
- Whether torch-audiomentations or audiomentations support the same codecs on GPU was not checked.
- Exact VRAM and throughput for XLS-R 300M fine-tuning on a T4 were not found in sources.

## 5. Known evaluation pitfalls: silence shortcut, speaker overlap, calibration

### Takeaway
ASVspoof 2019 LA has a documented silence-duration shortcut: models trained on it partly learn leading-silence length, so clean EER overstates real-world skill. Calibration is a separate, documented failure in ASVspoof 5: several top systems had well-ranked scores but actDCF near 1.0. Real-world sets (In-the-Wild) also generalize worse than lab sets across the board.

### Cited Findings
- Müller et al., ASVspoof 2021 workshop: leading and trailing silence is longer for bona fide than spoofed clips in ASVspoof 2019 LA. A classifier using only leading-silence duration reached about 85% accuracy and 15.1% EER. Trimming silence moved RawNet2 EER from 3.6% to 15.5%. — [arXiv 2106.12914](https://arxiv.org/pdf/2106.12914); [ISCA](https://www.isca-archive.org/asvspoof_2021/muller21_asvspoof.html)
- A follow-up on a balanced ASVspoof 2019 LA subset reported performance drops after removing silent regions of 15.1% for LFCC-LCNN, 69.8% for RawNet2 and 30.1% for Wav2Vec2-ResNet18 (the metric differs from the original paper, so do not compare the two 15.1% figures). — [Kocaeli University listing](https://avesis.kocaeli.edu.tr/yayin/33bf8c4a-ab88-4227-88b7-35bfd53191be/impact-of-silent-regions-on-spoofed-speech-detection-a-deep-learning-based-analysis)
- In-the-Wild was built to expose generalization gaps; Müller et al. concluded that real-world generalization of many models was overestimated. — [arXiv 2203.16263](https://arxiv.org/pdf/2203.16263)
- ASVspoof 5 calibration study: T45 had the lowest minDCF but poor Cllr and actDCF because it output probability-like scores in [0,1]. A logit transform improved its calibration markedly. T27 used logistic-regression calibration and sat close to the oracle PAV curve (Cllr 0.2). All other teams with actDCF of 1.0 also produced probability-like scores. — [arXiv 2601.03944 HTML](https://arxiv.org/html/2601.03944v3)
- Authentic-audio compression as a failure mode: on ASVspoof 5 test, 2507.01750 found the model near-perfect on all attacks and poor only on bona fide audio that had gone through (sometimes extreme) codec compression. — [arXiv 2507.01750](https://arxiv.org/html/2507.01750)
- Evaluation protocol detail: the 2507.01750 final model reports 2.62% EER at an uncalibrated 0.5 threshold versus 2.61% average EER, a useful sign that threshold transfer was checked. — [arXiv 2507.01750](https://arxiv.org/html/2507.01750)
- Nes2Net evaluates on the full duration of test samples (not truncated to 4 s); duration handling differs across papers, so EER comparisons are not always like for like. — [Nes2Net HTML v2](https://arxiv.org/html/2504.05657v2)

### Inferences
- Add a "silence-normalised" evaluation: trim leading/trailing silence (or pad bona fide and spoof clips to equal silence) before testing and report clean AUC on the trimmed set. If our fine-tune leans on silence, the garystafford/noise failures partly make sense, because added noise masks silence and removes the cue.
- Use random leading/trailing silence trimming or padding as an augmentation during fine-tuning to remove the shortcut.
- Report threshold-free AUC/EER and also calibrated metrics (Cllr, accuracy at a fixed threshold) per condition. A model can keep ranking ability and still be unusable at a fixed threshold under noise; fit a calibration (logistic regression on logits) per deployment condition or on a noisy dev mix.
- AUC below 0.5 (garystafford under noise) means the score order flipped, not just shifted. This is worth diagnosing before training changes: compare score distributions of real versus fake, clean versus noisy.
- Speaker overlap between ASVspoof 2019 LA train and dev/eval is controlled by the challenge (disjoint speakers on eval); the user's "unseen speakers" split already addresses this. I found no source quantifying speaker-overlap leakage in other sets, so keep a speaker-disjoint split for any custom data.

### Gaps
- No source quantifying speaker-overlap leakage in ASVspoof 2019/5 or In-the-Wild splits.
- Whether the garystafford dataset has a similar silence or loudness shortcut was not researched (no source found).
- Whether In-the-Wild has its own duration/loudness shortcuts was not found.
- No source on recommended calibration methods specific to noisy conditions beyond the ASVspoof 5 study.
