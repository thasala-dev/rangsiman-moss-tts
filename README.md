# Rangsiman MOSS TTS

Lightweight Thai / English / Arabic TTS for ONNX Runtime (Web, Android, iOS, desktop). No voice cloning. Target size under 100 MB.

- Release (planned): https://huggingface.co/thasaladev/rangsiman-moss-tts — draft card in `release/README.md`, upload with `scripts/publish_hf.py` (dry run unless `--yes`)
- Project page: section "Side B" on https://thasala-dev.github.io/rangsiman-tts/ (source: `../Rangsiman TTS/docs/index.html`, `#moss`)
- Voices: rin, mint, kanya, kawin, korn, phupha (`voices/selected/voices.json`, `docs/VOICE_DESIGN.md`)

| Path | What |
|---|---|
| `docs/PHASE1_RESEARCH.md` | Phase 1 research and baseline findings. **Start here.** |
| `docs/DATASET_REGISTRY.md` | Dataset and component license registry |
| `scripts/bench_teacher.py` | Teacher (MOSS-TTS-Nano ONNX) benchmark: RTF, RAM, disk |
| `scripts/asr_eval.py` | Whisper-based CER intelligibility eval |
| `baseline/` | Teacher baseline WAVs and `teacher_results.json` |
| `third_party/MOSS-TTS-Nano` | Upstream clone (Apache-2.0), commit `dc75ef9` |
| `models/` | Downloaded teacher and codec ONNX (not for redistribution in this repo) |

Key finding: MOSS-TTS-Nano does **not** support Thai (CER ≈ 0.93), but **MOSS-TTS-v1.5 (8B) / Local-Transformer-v1.5 (4B)** do (early check CER 0.089). They are the teacher for all three languages. See the correction box at the top of the report.

| More paths | What |
|---|---|
| `docs/STUDENT_DESIGN.md` | Student architecture, measured size/RTF/RAM per size, package budget, data plan |
| `mosslite/model/` | Student model (VITS-family, iSTFT decoder, language-id per token, no speaker conditioning) |
| `scripts/train.py`, `scripts/export_onnx.py`, `scripts/bench_student.py` | Train, export (FP32/FP16/INT8), benchmark |
| `mosslite/frontend/` | Text frontend: normalizer, script segmenter, grapheme tokenizer (th/en/ar) |
| `assets/frontend/` | Frontend data (symbols, abbreviations) shared with the JS/mobile runtimes |
| `tests/` | `pytest tests/` |
| `scripts/bench_teacher_v15.py` | Local v1.5 teacher check (needs `.venv-teacher`) |

## Setup notes

Not in git (large or regenerable): teacher models (`hf download OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5`, `OpenMOSS-Team/MOSS-Audio-Tokenizer-v2`), venvs, training runs, generated data. Upstream code is cloned into `third_party/`:

- `git clone https://github.com/OpenMOSS/MOSS-TTS third_party/MOSS-TTS` at `6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0`
- `git clone https://github.com/OpenMOSS/MOSS-TTS-Nano third_party/MOSS-TTS-Nano` at `dc75ef90620157bc73cd2950614c79b4eba3ee01`

## License

Code in this repository: Apache-2.0 (see `LICENSE`). Text corpus rows carry their own source license (`data/text/corpus.jsonl`, CC0 / Apache-2.0). The license of the trained model weights is decided separately after the dependency audit (`docs/DATASET_REGISTRY.md`).
