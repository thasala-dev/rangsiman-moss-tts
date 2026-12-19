# License audit — Rangsiman MOSS TTS weights (v0.1 / v0.2 / v0.3)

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
| Thai pronunciation lexicon `th_lexicon.tsv` (v0.3+) | training input and shipped runtime table (61,515 words → TLTK IPA) | see the two rows below | `scripts/build_th_lexicon.py` | ✅ / ⚠️ |
| ↳ TLTK 1.11 `th2ipa` (Chulalongkorn University) | generated the pronunciations | BSD-3-Clause | PyPI metadata and `LICENSE.txt` in the wheel (checked 2026-12-19) | ✅ (see risk 4) |
| ↳ word list: PyThaiNLP `thai_words()` + Thai words in our CC0/Apache training text | which words get an entry | CC0 (per the PyThaiNLP corpus notes) / as the corpus | corpus metadata | ⚠️ same open check as `words_th.txt` below |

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
| `th_lexicon.tsv` (v0.3+, in the model download) | BSD-3-Clause notice for TLTK kept in NOTICE | ✅ / ⚠️ (see above) |

## Not used

No recorded human speech datasets were used: no Common Voice audio, no TSync, no Porjai, no unnamed HF Thai TTS sets. The ❌ and ⚠️ entries in `DATASET_REGISTRY.md` were not used for v0.1, v0.2 or v0.3.

## Recommendation

- Release the weights under **Apache-2.0**. Every input above is Apache-2.0, MIT or CC0.
- Add a NOTICE file that credits the OpenMOSS models (teacher, codec, VoiceGenerator) and Common Voice. It should also say the project is not affiliated with OpenMOSS.

## Remaining risks (say these in the model card; do not claim "fully unrestricted")

1. **Teacher training data is outside our control.** The Apache-2.0 license on the MOSS weights covers using them and their outputs. It does not say how OpenMOSS sourced their own training audio.
2. **Synthetic voices.** The six voices were designed from text descriptions with VoiceGenerator. If a voice turns out to sound like a real person, that is a residual likeness risk. Keep the no-impersonation clause.
3. **Thai word lists.** Confirm the PyThaiNLP word list license (used for the JS segmenter and for choosing lexicon words).
4. **TLTK license files.** The TLTK 1.11 wheel declares BSD-3-Clause and its description says the license changed from GPL to BSD-3 at version 1.2.2, but the wheel still also contains a `LICENSE-gpl.txt` (GPL-3.0). We read BSD-3 as the current license; ask the authors to remove the old file or confirm in writing before claiming more.
5. This is an engineering check, not legal advice.
