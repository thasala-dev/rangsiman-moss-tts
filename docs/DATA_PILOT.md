# Data generation pilot — 2026-12-11

120 sentences from `data/text/corpus.jsonl` (train/val split), 6 voices (each sentence assigned to one voice), 2 candidates per sentence, MOSS-TTS-Local-Transformer-v1.5 on M4 Pro (LM on MPS bf16, codec on CPU, reference codes encoded once per voice). Filter: Whisper large-v3-turbo, number-aware CER, code-switch CER on primary script only; thresholds th 0.12 / en 0.06 / ar 0.12, 5–25 chars/s, ≤ 20 s.

## Acceptance (best of 2 candidates)

| lang / category | accepted | median best CER |
|---|---|---|
| en / Common Voice | 29/30 = **97%** | 0.000 |
| th / numbers (templates) | 6/7 = 86% | 0.000 |
| th / code-switch (templates) | 4/5 = 80% | 0.040 |
| ar / Common Voice | 20/33 = 61% | 0.077 |
| th / Common Voice | 22/45 = **49%** | 0.103 |
| **all** | **81/120 = 68%** | |

By voice: mint 81%, korn 73%, kawin 69%, rin 68%, kanya 62%, phupha 50% (16–26 sentences each, so noisy).

Rejections: 36 by CER, 3 by speed/length. Many Thai/Arabic rejections sit just above the threshold (CER 0.12–0.13) and include Whisper's own errors on proper nouns (ญาญ่า, อุรุมฉี, บูตส์) and on fully-vowelled Arabic; some are real teacher mistakes (ภูเขาไฟ → "ผู้เขาไฟ").

## Throughput

- Teacher: RTF ≈ 2.9 steady state, 4.2 including long/runaway samples (generation 1.2 h for 120 sentences × 2).
- Yield: **0.11 h accepted audio per ~1.3 h of machine time** → ~12 h of Mac time per accepted hour.
- Target ~30 h accepted → **~350 h (~2 weeks) on this Mac**. Not practical; options below.

## Options for the full run

1. **Cloud GPU** (recommended): codec and LM both on CUDA (the MPS codec bug does not apply), batched generation. Throughput must be measured on the GPU before committing to a budget.
2. Local, smaller: ~15 h accepted (~1 week continuous on the Mac).
3. Improve yield either way: 3 candidates for Thai Common Voice, Thai threshold 0.15, and skip sentences with rare proper nouns.
