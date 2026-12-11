---
# DRAFT model card for https://huggingface.co/thasaladev/rangsiman-moss-tts
# Not published. license is set only after the dependency audit (spec: never claim
# "fully unrestricted commercial use" before every model/dataset/library is verified).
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

> **Status: in development — no released weights yet.** Numbers below marked *target* are design goals, not measurements of a trained model.

Lightweight text-to-speech for **Thai (primary), English and Arabic**, including Thai sentences that contain English or Arabic words. One ONNX graph runs on ONNX Runtime for CPU, Web (WASM / WebGPU), Android, iOS and desktop.

A sister project of [Rangsiman TTS](https://thasala-dev.github.io/rangsiman-tts/).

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

All voices are synthetic, designed from text descriptions with [MOSS-VoiceGenerator](https://huggingface.co/OpenMOSS-Team/MOSS-VoiceGenerator). No real person's voice was recorded or cloned.

## How it is built

- **Teacher:** [MOSS-TTS-Local-Transformer-v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5) (Apache-2.0), which speaks 31 languages including Thai.
- **Data:** the teacher reads sentences from Common Voice's CC0 sentence collection plus project-written number/date/code-switch templates in the six voices. Every clip is transcribed with Whisper and kept only if it matches the text.
- **Student:** a non-autoregressive VITS-family model (text encoder with per-token language embedding, duration predictor, normalizing flow, HiFi-GAN + iSTFT decoder) with a 6-entry speaker table. Exported as a single ONNX graph (opset 17).
- **Frontend:** Thai word segmentation (PyThaiNLP newmm), number/date/currency/abbreviation verbalization for th/en/ar, per-token language ids.

## ONNX interface

| input | shape | type | meaning |
|---|---|---|---|
| `input_ids` | [1, T] | int64 | frontend symbol ids |
| `lang_ids` | [1, T] | int64 | 0 = th, 1 = en, 2 = ar per token |
| `scales` | [2] | float32 | (noise_scale, length_scale); speed = 1 / length_scale |
| `speaker_id` | [1] | int64 | 0–5, see Voices |

Output `audio` [1, S] float32, 24 kHz mono.

| build | for | size (*target*) |
|---|---|---|
| `model.int8.onnx` | native CPU (Python, Android, iOS, desktop) | ~29 MB |
| `model.w8.onnx` | browser WASM (int8 weights, float compute) | ~24 MB |
| `model.fp16.onnx` | WebGPU / GPU | ~47 MB |

## Evaluation

*Pending training.* Will report Whisper CER per language and voice, MOS-style listening notes, RTF and peak RAM on CPU / WASM / mobile.

## License

*To be decided after the audit.* Components checked so far are permissive (MOSS-TTS v1.5, MOSS-Audio-Tokenizer, MOSS-VoiceGenerator: Apache-2.0; Common Voice sentences: CC0; PyThaiNLP: Apache-2.0, word list CC0). See `docs/DATASET_REGISTRY.md` in the source repository.

## Limitations and intended use

Do not use the model to impersonate real people or to deceive. Long or rare Thai proper nouns may be mispronounced.

Rangsiman MOSS TTS is a community project, not affiliated with or endorsed by OpenMOSS.
