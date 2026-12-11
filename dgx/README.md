# Data generation on DGX Spark

DGX Spark (GB10): one Blackwell GPU, 128 GB unified memory, ARM64 CPU. Memory bandwidth is close to the M4 Pro, so a **single** stream is not much faster than on the Mac; the gain comes from **batching** (`--batch-size`), several workers sharing the GPU, and the audio codec running on the GPU (on the Mac it had to run on CPU).

## Resources (estimated from model sizes, not yet measured on the Spark)

| item | size |
|---|---|
| teacher LM (4.55B, bf16) | ~9 GB GPU memory |
| audio codec v2 (2.12B, fp32) | ~8.5 GB |
| Whisper large-v3-turbo (filter, CPU) | ~2 GB RAM |
| batch activations / KV | +5–10 GB per worker |
| **per worker** | **~20–30 GB** → 2–4 workers fit in 128 GB |
| disk: models | ~20 GB |
| disk: data (2 candidates, full corpus) | ~13 GB wav, ~4–5 GB kept; +~20 GB training feature cache |

## Steps

1. **Copy the project from the Mac** (code, corpus, voices; not models or venvs):
   ```bash
   rsync -av --exclude models --exclude '.venv*' --exclude third_party/MOSS-TTS-Nano \
     --exclude data/distill --exclude runs --exclude onnx_out --exclude node_modules \
     "Rangsiman MOSS/" <spark>:rangsiman-moss/
   ```
2. **Setup** (on the Spark, in the project folder). Pick the NVIDIA PyTorch container tag that NVIDIA lists for DGX Spark:
   ```bash
   NGC_IMAGE=nvcr.io/nvidia/pytorch:<tag>-py3 bash dgx/setup.sh
   ```
   This prints the GPU name, installs pinned deps (`dgx/requirements-teacher.txt`), downloads the models and runs `dgx/check_codec.py`. The codec roundtrip must transcribe as the reference sentence ("Hello, and welcome. Today I will guide you…").
3. **Measure first** (≈ 30–60 min): `docker exec -it rangsiman-moss bash dgx/bench.sh` → RTF for batch 1/8/16/32.
4. **Full run**, resumable (re-run the same command after any stop):
   ```bash
   docker exec -d rangsiman-moss bash -lc 'WORKERS=2 BATCH=16 bash dgx/run_gen.sh'
   ```
   Progress: `data/distill/logs/gen_shard*.log`; result summary: `data/distill/logs/filter.log`.
5. **Bring back** `data/distill/{wavs,train.jsonl,val.jsonl,asr_scores.jsonl}` (or train on the Spark too).

## Notes

- `scripts/gen_dataset.py` uses `--device cuda` automatically when `nvidia-smi` exists; the codec goes to the GPU (only MPS forces CPU).
- Voices: `voices/selected/voices.json` (rin, mint, kanya, kawin, korn, phupha); each sentence goes to one voice by a stable hash, so shards can be split any way and resumed.
- Whisper filtering runs on the ARM CPU via faster-whisper (int8). The pip CTranslate2 build for ARM64 may not include CUDA, so the CPU path is the safe default; if it is too slow, run the filter after generation finishes.
- Pilot on the Mac: 68 % of sentences accepted (EN 97 %, AR 61 %, TH 49 %) — see `docs/DATA_PILOT.md`.
