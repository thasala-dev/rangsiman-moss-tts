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

# Rangsiman MOSS TTS

> **v0.2-preview: an experimental release.** English and short Arabic phrases are already clear. Thai is only partly intelligible: the held-out character error rate is 0.36, against 0.09 for the teacher. v0.3, which reads Thai from pronunciations instead of letters, is in training and already does better (see Evaluation).

Lightweight text-to-speech for **Thai (primary), English and Arabic**, including Thai sentences that contain English or Arabic words. One ONNX graph of about 24–29 MB runs on ONNX Runtime for CPU, Web (WASM / WebGPU), Android, iOS and desktop.

Rangsiman MOSS TTS is a sister project of [Rangsiman TTS](https://thasala-dev.github.io/rangsiman-tts/). Code and training pipeline: [github.com/thasala-dev/rangsiman-moss-tts](https://github.com/thasala-dev/rangsiman-moss-tts).

## Voices

Six preset voices, selected with `speaker_id`. There is **no voice cloning**: the model has no reference-audio input.

| speaker_id | name | style |
|---|---|---|
| 0 | rin (ริน) | female, soft and calm |
| 1 | mint (มินต์) | female, bright presenter |
| 2 | kanya (กัญญา) | female, mature and warm |
| 3 | kawin (กวิน) | male, warm |
| 4 | korn (กร) | male, young and upbeat |
| 5 | phupha (ภูผา) | male, deep newsreader |

All six voices are synthetic. They were designed from text descriptions with [MOSS-VoiceGenerator](https://huggingface.co/OpenMOSS-Team/MOSS-VoiceGenerator), and no real person's voice was recorded or cloned. Listen in `samples/`.

## Files

| file | for | size |
|---|---|---|
| `model.int8.onnx` | native CPU (Python, Android, iOS, desktop) | 28.8 MB |
| `model.w8.onnx` | browser WASM: int8 weights, float compute (set `session.disable_quant_qdq=1`) | 24.2 MB |
| `model.fp16.onnx` | WebGPU / GPU | 47.3 MB |
| `model.onnx` | fp32 reference | 93.7 MB |
| `symbols.json`, `speakers.json`, `config.json`, `abbreviations.json` | frontend tables | < 0.1 MB |

## Usage (Python)

The text frontend (normalization, Thai word segmentation, numbers, per-token language ids) currently exists only in Python, in the GitHub repository. A JavaScript port is planned.

```bash
git clone https://github.com/thasala-dev/rangsiman-moss-tts && cd rangsiman-moss-tts
pip install onnxruntime numpy soundfile pythainlp
huggingface-cli download thasaladev/rangsiman-moss-tts --local-dir models/rangsiman-moss-tts
python inference/python/synthesize.py --model-dir models/rangsiman-moss-tts \
    --text "สวัสดีครับ วันนี้เราจะคุยเรื่อง AI กัน" --speaker kawin --out hello.wav
```

## ONNX interface

| input | shape | type | meaning |
|---|---|---|---|
| `input_ids` | [1, T] | int64 | frontend symbol ids (`symbols.json`) |
| `lang_ids` | [1, T] | int64 | 0 = th, 1 = en, 2 = ar, per token |
| `scales` | [2] | float32 | (noise_scale, length_scale); speed = 1 / length_scale; default (0.667, 1.0) |
| `speaker_id` | [1] | int64 | 0–5, see Voices |

Output: `audio` [1, S] float32, 24 kHz mono.

## How it is built

- **Teacher:** [MOSS-TTS-Local-Transformer-v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5) (Apache-2.0).
- **Data:** the teacher read Common Voice CC0 sentences and project-written number, date and code-switch templates in the six voices. Every clip was transcribed with Whisper and kept only if it matched the text. v0.2 trained on 13.05 h: Thai 10.45 h, English 1.34 h, Arabic 1.25 h.
- **Student:** VITS-family, non-autoregressive. It has a text encoder with per-token language embedding, a duration predictor, a normalizing flow, a HiFi-GAN + iSTFT decoder and a 6-entry speaker table, with 23.3 M parameters at inference. It was trained for 100k steps on 5.4 h of data, then 60k more steps on 13 h.

## Evaluation

Whisper large-v3-turbo character error rate (CER, lower is better) on 89 held-out sentences that were never used in training. Each sentence is read in one voice.

| | Thai (65) | English (17) | Arabic (7) |
|---|---|---|---|
| v0.1 | 0.40 | 0.16 | 0.37 |
| **v0.2 (this release)** | **0.36** | **0.21** | **0.45** |
| v0.3 at 5k steps (in training) | 0.27 | 0.18 | 0.50 |
| teacher (accepted training clips) | ≤ 0.12 | ≤ 0.06 | ≤ 0.12 |

The Arabic set is small, so its numbers move a lot between checkpoints. On an 11-sentence quick set, int8, w8 and fp16 stay within the noise of fp32.

CPU speed with `model.int8.onnx` on an Apple M4 Pro (real-time factor, lower is faster): 0.07 on 1 thread and 0.024 on 4 threads. With `model.w8.onnx` it is 0.22 on 1 thread and 0.06 on 4 threads.

## Known limitations

- Thai is only partly intelligible, especially for proper nouns and transliterated English words.
- Numbers are read correctly most of the time, but month names are often wrong.
- Sentence-final particles follow the text, not the voice: write ค่ะ or ครับ yourself.
- Arabic has little training data, only 1.25 h.

## License

Apache-2.0 (see `LICENSE` and `NOTICE`). All inputs to the weights are Apache-2.0, MIT or CC0: the MOSS teacher, codec and VoiceGenerator, Common Voice sentences, and project templates. The audit is in `docs/LICENSE_AUDIT.md` in the GitHub repository. Remaining risks:

- The teacher's own training data is outside our control.
- A synthetic voice could resemble a real person by chance.

This is an engineering check, not legal advice.

## Intended use

Do not use the model to impersonate real people or to deceive. Rangsiman MOSS TTS is a community project. It is not affiliated with or endorsed by OpenMOSS.
