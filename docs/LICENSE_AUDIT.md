# License audit — Rangsiman MOSS TTS weights (v0.1 / v0.2)

Checked 2026-12-15. Model licenses were read from the Hugging Face API (`cardData.license`) and from the local model cards and LICENSE files. Corpus licenses come from `data/text/corpus.jsonl` (written by `scripts/build_text_corpus.py`).

## What goes into the released weights

| Item | Role | License | Source checked | Status |
|---|---|---|---|---|
| MOSS-TTS-Local-Transformer-v1.5 | teacher: makes all training audio | Apache-2.0 | HF API, local README, GitHub repo LICENSE (`third_party/MOSS-TTS`) | ✅ |
| MOSS-Audio-Tokenizer-v2 | teacher codec (decodes the teacher audio) | Apache-2.0 | HF API, local LICENSE file | ✅ |
| MOSS-VoiceGenerator | designed the 6 synthetic voices (not real people) | Apache-2.0 | HF API, local README | ✅ |
| Common Voice sentence collector (th 11,000 / en 6,000 / ar 6,000) | training text | CC0-1.0 | corpus metadata | ✅ |
| Project templates: Thai numbers (1,500) and code-switch (1,500) | training text | Apache-2.0 (our own) | `build_text_corpus.py` | ✅ |
| Our code (`mosslite`, `scripts`) | model, training, frontend | Apache-2.0 | repo LICENSE | ✅ |

## Used only during data work (not shipped, no license passes into the weights)

| Item | Role | License | Status |
|---|---|---|---|
| Whisper large-v3-turbo | filtering and evaluation | MIT | ✅ |
| speechbrain/spkrec-ecapa-voxceleb | voice similarity scoring when the voices were chosen | Apache-2.0 | ✅ |

## Shipped with the runtime

| Item | License | Status |
|---|---|---|
| ONNX Runtime / onnxruntime-web | MIT | ✅ |
| Thai word list for the JS word segmenter (`words_th.txt`) | CC0 (per the PyThaiNLP corpus notes) | ⚠️ confirm the exact upstream file and its license before bundling |
| PyThaiNLP (Python reference frontend only) | Apache-2.0 | ✅ |

## Not used

No recorded human speech datasets were used: no Common Voice audio, no TSync, no Porjai, no unnamed HF Thai TTS sets. The ❌ and ⚠️ entries in `DATASET_REGISTRY.md` were not used for v0.1 or v0.2.

## Recommendation

- Release the weights under **Apache-2.0**. Every input above is Apache-2.0, MIT or CC0.
- Add a NOTICE file that credits the OpenMOSS models (teacher, codec, VoiceGenerator) and Common Voice. It should also say the project is not affiliated with OpenMOSS.

## Remaining risks (say these in the model card; do not claim "fully unrestricted")

1. **Teacher training data is outside our control.** The Apache-2.0 license on the MOSS weights covers using them and their outputs. It does not say how OpenMOSS sourced their own training audio.
2. **Synthetic voices.** The six voices were designed from text descriptions with VoiceGenerator. If a voice turns out to sound like a real person, that is a residual likeness risk. Keep the no-impersonation clause.
3. **Thai word list for JS.** Confirm it before the frontend ships (see the ⚠️ row above).
4. This is an engineering check, not legal advice.
