---
license: apache-2.0
language:
  - th
  - en
  - ar
pipeline_tag: text-to-speech
library_name: onnx
tags:
  - text-to-speech
  - thai
  - arabic
  - onnx
  - onnxruntime-web
  - distillation
---

<p align="center">
  <img src="https://huggingface.co/thasaladev/rangsiman-moss-tts/resolve/main/assets/banner.png" alt="Rangsiman MOSS TTS: Thai, English and Arabic text-to-speech in one small ONNX model" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/thasaladev/rangsiman-moss-tts/tree/v0.3-preview"><img alt="version: v0.3 preview" src="https://img.shields.io/badge/version-v0.3%20preview-2E6B46?style=flat-square"></a>
  <a href="#license"><img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-2E6B46?style=flat-square"></a>
  <a href="#voices"><img alt="languages: th · en · ar" src="https://img.shields.io/badge/languages-th%20%C2%B7%20en%20%C2%B7%20ar-57534E?style=flat-square"></a>
  <a href="#files"><img alt="ONNX: 24–94 MB" src="https://img.shields.io/badge/ONNX-24%E2%80%9394%20MB-57534E?style=flat-square&logo=onnx&logoColor=white"></a>
  <a href="#evaluation"><img alt="Thai CER: 0.20" src="https://img.shields.io/badge/Thai%20CER-0.20-F26A1B?style=flat-square"></a>
</p>
<p align="center">
  <a href="https://thasala-dev.github.io/rangsiman-tts/moss/"><img alt="Project page: Listen" src="https://img.shields.io/badge/Project%20page-Listen-2E6B46?style=flat-square"></a>
  <a href="https://github.com/thasala-dev/rangsiman-moss-tts"><img alt="GitHub: Code" src="https://img.shields.io/badge/GitHub-Code-57534E?style=flat-square&logo=github&logoColor=white"></a>
  <a href="https://huggingface.co/thasaladev/rangsiman-tts"><img alt="Sister model: Rangsiman TTS" src="https://img.shields.io/badge/Sister%20model-Rangsiman%20TTS-F26A1B?style=flat-square&logo=huggingface&logoColor=white"></a>
</p>

# Rangsiman MOSS TTS

Lightweight multilingual text-to-speech for **Thai, English and Arabic**, including Thai sentences that mix in English or Arabic words. It ships as a single 24–29 MB ONNX graph that runs on ONNX Runtime for CPU, Web (WASM / WebGPU), Android, iOS and desktop. The license is Apache-2.0.

| | |
|---|---|
| **Version** | 0.3-preview (step 220,000) |
| **Languages** | Thai (primary), English, Arabic |
| **Voices** | 6 preset synthetic voices, no voice cloning |
| **Parameters** | 23.3 M at inference |
| **Sample rate** | 24 kHz mono |
| **Model size** | 24.2 MB (w8) · 28.9 MB (int8) · 47.3 MB (fp16) · 93.7 MB (fp32) |
| **CPU speed** | Real-time factor 0.023 with int8 on 4 threads (Apple M4 Pro) |
| **License** | Apache-2.0 |

> **Preview status.** On held-out sentences, Thai has a character error rate of 0.20, against 0.09 for the teacher model. Thai is usable but not yet as clear as the teacher, and proper nouns and English words inside Thai sentences are the weakest part. English and short Arabic phrases are clear. The earlier release is still available under the `v0.2-preview` tag.

## What's new in v0.3

- **Thai is read from pronunciations.** Thai words found in a 61,515-word lexicon (`th_lexicon.tsv`) go to the model as phones and tones. Unknown words fall back to letters.
- **Held-out Thai CER fell from 0.36 to 0.20.** Arabic improved from 0.45 to 0.41, and English held steady at 0.20.
- **New lexicon file.** `th_lexicon.tsv` ships with the model. The reference script loads it from the model folder, so the pronunciations always match the model.

## Listen

Rendered by the v0.3 checkpoint (step 220,000) at default settings. Only the sentences were chosen; no takes were cherry-picked. More voices are on the [project page](https://thasala-dev.github.io/rangsiman-tts/moss/#listen).

| Voice | Language | Text | Audio |
|---|---|---|---|
| kawin | th | สวัสดีครับ วันนี้เราจะมาทดสอบระบบสังเคราะห์เสียงภาษาไทย | <audio controls preload="none" src="https://huggingface.co/thasaladev/rangsiman-moss-tts/resolve/main/samples/kawin_th_01.wav"></audio> |
| phupha | th | มหาวิทยาลัยวลัยลักษณ์ จังหวัดนครศรีธรรมราช | <audio controls preload="none" src="https://huggingface.co/thasaladev/rangsiman-moss-tts/resolve/main/samples/phupha_th_02.wav"></audio> |
| rin | th | ราคา 1,299 บาท วันที่ 10 ธันวาคม 2569 | <audio controls preload="none" src="https://huggingface.co/thasaladev/rangsiman-moss-tts/resolve/main/samples/rin_th_05.wav"></audio> |
| mint | th + en | วันนี้เราจะมาคุยเรื่อง Artificial Intelligence กันนะ | <audio controls preload="none" src="https://huggingface.co/thasaladev/rangsiman-moss-tts/resolve/main/samples/mint_th_06.wav"></audio> |
| korn | th + en + ar | วันนี้เราจะพูดถึงคำว่า Tawhid หรือ التوحيد กันนะ | <audio controls preload="none" src="https://huggingface.co/thasaladev/rangsiman-moss-tts/resolve/main/samples/korn_mix_01.wav"></audio> |
| kanya | en | Today we are going to talk about Artificial Intelligence. | <audio controls preload="none" src="https://huggingface.co/thasaladev/rangsiman-moss-tts/resolve/main/samples/kanya_en_01.wav"></audio> |
| kanya | ar | السلام عليكم ورحمة الله وبركاته | <audio controls preload="none" src="https://huggingface.co/thasaladev/rangsiman-moss-tts/resolve/main/samples/kanya_ar_01.wav"></audio> |

## Quick start (Python)

The text frontend handles normalization, Thai word segmentation, numbers, the pronunciation lexicon and per-token language ids. For now it is available in Python from the GitHub repository; a JavaScript port is planned.

```bash
git clone https://github.com/thasala-dev/rangsiman-moss-tts && cd rangsiman-moss-tts
pip install onnxruntime numpy soundfile pythainlp
huggingface-cli download thasaladev/rangsiman-moss-tts --local-dir models/rangsiman-moss-tts
python inference/python/synthesize.py --model-dir models/rangsiman-moss-tts \
    --text "สวัสดีครับ วันนี้เราจะคุยเรื่อง AI กัน" --speaker kawin --out hello.wav
```

Useful options:
- `--model model.w8.onnx` picks another file (see the Files section).
- `--lang en` or `--lang ar` sets the main language of the text.
- `--speed 1.1` speaks faster.

To pin a release, pass `--revision v0.3-preview` to `huggingface-cli download`.

## Voices

The voice is selected with `speaker_id`. The model has no reference-audio input, so voice cloning is not possible.

| speaker_id | Name | Style |
|---|---|---|
| 0 | rin (ริน) | Female, soft and calm |
| 1 | mint (มินต์) | Female, bright presenter |
| 2 | kanya (กัญญา) | Female, mature and warm |
| 3 | kawin (กวิน) | Male, warm |
| 4 | korn (กร) | Male, young and upbeat |
| 5 | phupha (ภูผา) | Male, deep newsreader |

All six voices are synthetic. They were designed from text descriptions with [MOSS-VoiceGenerator](https://huggingface.co/OpenMOSS-Team/MOSS-VoiceGenerator), and no real person's voice was recorded or cloned. Example audio is in `samples/`.

## Files

| File | Recommended for | Size |
|---|---|---|
| `model.w8.onnx` | Best quality per MB; browser WASM. Weights are int8 and compute is float, so set `session.disable_quant_qdq=1` | 24.2 MB |
| `model.int8.onnx` | Fastest on native CPU (Python, Android, iOS, desktop) | 28.9 MB |
| `model.fp16.onnx` | WebGPU and GPU | 47.3 MB |
| `model.onnx` | fp32 reference | 93.7 MB |
| `th_lexicon.tsv` | Thai word-to-pronunciation lexicon (61,515 words) | 2.6 MB |
| `symbols.json`, `speakers.json`, `config.json`, `abbreviations.json` | Frontend tables and model metadata | < 0.1 MB |

## ONNX interface

| Input | Shape | Type | Description |
|---|---|---|---|
| `input_ids` | [1, T] | int64 | Frontend symbol ids from `symbols.json`. Ids 158–202 are Thai phones and tones |
| `lang_ids` | [1, T] | int64 | Language of each token: 0 = th, 1 = en, 2 = ar |
| `scales` | [2] | float32 | (noise_scale, length_scale). Speed is 1 / length_scale. Default (0.667, 1.0) |
| `speaker_id` | [1] | int64 | 0–5, see Voices |

Output: `audio`, shape [1, S], float32, 24 kHz mono.

## Evaluation

Metric: character error rate (CER), lower is better. Transcripts come from Whisper large-v3-turbo. The test set is 89 held-out sentences never used in training, each read by one voice.

| Model | Thai (65) | English (17) | Arabic (7) |
|---|---|---|---|
| v0.1 | 0.40 | 0.16 | 0.37 |
| v0.2 | 0.36 | 0.21 | 0.45 |
| **v0.3 (this release)** | **0.20** | **0.20** | **0.41** |
| Teacher (accepted training clips) | ≤ 0.12 | ≤ 0.06 | ≤ 0.12 |

The Arabic set is small, so its scores vary between checkpoints.

**Quantized files.** These scores use an 11-sentence quick set read by all six voices. The set is deliberately harder than the held-out set (numbers, dates, proper nouns), so the scores are higher.

| File | Thai | English | Arabic |
|---|---|---|---|
| `model.onnx` (fp32) | 0.26 | 0.32 | 0.32 |
| `model.w8.onnx` | 0.26 | 0.32 | 0.25 |
| `model.fp16.onnx` | 0.30 | 0.31 | 0.37 |
| `model.int8.onnx` | 0.32 | 0.33 | 0.36 |

`model.w8.onnx` keeps fp32 quality. `model.int8.onnx` gives up some Thai clarity for speed.

**Speed.** Real-time factor on CPU (Apple M4 Pro), lower is faster:

| File | 1 thread | 4 threads |
|---|---|---|
| `model.int8.onnx` | 0.070 | 0.023 |
| `model.w8.onnx` | 0.218 | 0.059 |
| `model.fp16.onnx` | 0.224 | 0.065 |

## Training

- **Approach.** This is knowledge distillation. A large teacher model generated all of the training audio, and a small student learned to reproduce it.
- **Teacher.** [MOSS-TTS-Local-Transformer-v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5) (Apache-2.0).
- **Data.** The teacher read, in the six voices:
  - Common Voice sentences (CC0)
  - number, date and code-switch templates written for this project

  Each clip was transcribed with Whisper and kept only if it matched the text. That left 13.05 h: Thai 10.45 h, English 1.34 h, Arabic 1.25 h.
- **Student.** A non-autoregressive VITS-family model:
  - text encoder with per-token language embeddings
  - duration predictor
  - normalizing flow
  - HiFi-GAN + iSTFT decoder
  - six-entry speaker table
- **Thai pronunciation.** The lexicon was generated with [TLTK](https://pypi.org/project/tltk/) (BSD-3-Clause, Chulalongkorn University) from the PyThaiNLP word list and the training text. During training, 10% of known words were kept as letters, so the model can still read words that are not in the lexicon.
- **Schedule.**
  - v0.1: 100k steps on 5.4 h
  - v0.2: 60k more steps on 13 h
  - v0.3: 60k more steps on the same 13 h, with the symbol table grown from 158 to 203 for Thai phones

## Limitations

- Thai proper nouns, such as place and university names, are often misread. So are English words written in Thai script.
- Numbers are usually read correctly, but month names are often wrong.
- Sentence-final particles follow the text, not the voice. Write ค่ะ or ครับ yourself.
- Arabic training data is limited to 1.25 h.

## License

The model weights are released under **Apache-2.0**; see `LICENSE` and `NOTICE`. Every input to the weights is Apache-2.0, MIT, BSD-3-Clause or CC0:
- the MOSS teacher, codec and VoiceGenerator
- Common Voice sentences
- the project templates
- the TLTK-generated lexicon (see `LICENSE-TLTK.txt`)

The full audit is in [`docs/LICENSE_AUDIT.md`](https://github.com/thasala-dev/rangsiman-moss-tts/blob/main/docs/LICENSE_AUDIT.md).

Known residual risks:
- The teacher's own training data is outside this project's control.
- A synthetic voice could resemble a real person by chance.
- The TLTK 1.11 package declares BSD-3-Clause but still includes an older GPL-3.0 license file. This release follows the declared license.

This summary is an engineering review, not legal advice.

## Intended use

The model is intended for applications such as reading text aloud, accessibility and voice interfaces. Do not use it to impersonate real people or to deceive listeners.

## Citation

```bibtex
@misc{rangsiman_moss_tts_2026,
  title        = {Rangsiman MOSS TTS: a lightweight Thai, English and Arabic text-to-speech model distilled from MOSS-TTS},
  author       = {thasaladev},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/thasaladev/rangsiman-moss-tts}}
}
```

Rangsiman MOSS TTS is an independent community project. It is not affiliated with or endorsed by OpenMOSS.
