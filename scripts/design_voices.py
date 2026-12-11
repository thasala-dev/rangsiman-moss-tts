"""Design synthetic reference voices with MOSS-VoiceGenerator (no real person's
voice is involved). Writes voices/candidates/<id>_s<seed>.wav + meta.json.

    .venv-teacher/bin/python scripts/design_voices.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "voice_candidates.json"))
    ap.add_argument("--model", default=str(ROOT / "models" / "MOSS-VoiceGenerator"))
    ap.add_argument("--codec", default=str(ROOT / "models" / "MOSS-Audio-Tokenizer"))
    ap.add_argument("--out-dir", default=str(ROOT / "voices" / "candidates"))
    # MPS hits a PyTorch index_fill assert inside VoiceGenerator.generate; CPU fp32 is faster than real time anyway
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32", choices=["bf16", "fp32"])
    ap.add_argument("--only", default=None)
    ap.add_argument("--seeds", default=None, help="comma-separated, overrides config")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    proc_kw = dict(trust_remote_code=True, normalize_inputs=True)
    if Path(args.codec).exists():
        proc_kw["codec_path"] = args.codec
    try:
        processor = AutoProcessor.from_pretrained(args.model, **proc_kw)
    except TypeError:
        proc_kw.pop("codec_path", None)
        processor = AutoProcessor.from_pretrained(args.model, **proc_kw)
    # MOSS audio codec gives wrong codes/audio on MPS (verified: roundtrip unintelligible) -> keep on CPU
    processor.audio_tokenizer = processor.audio_tokenizer.to("cpu" if args.device == "mps" else args.device)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, attn_implementation="sdpa",
                                      torch_dtype=dtype).to(args.device).eval()
    sr = int(processor.model_config.sampling_rate)

    meta = []
    for c in cfg["candidates"]:
        if args.only and c["id"] not in args.only.split(","):
            continue
        seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else cfg["seeds"]
        for seed in seeds:
            torch.manual_seed(seed)
            batch = processor([[processor.build_user_message(text=cfg["reference_text"],
                                                             instruction=c["instruction"])]], mode="generation")
            t0 = time.perf_counter()
            with torch.no_grad():
                outputs = model.generate(input_ids=batch["input_ids"].to(args.device),
                                         attention_mask=batch["attention_mask"].to(args.device),
                                         audio_temperature=1.5, audio_top_p=0.6, audio_top_k=50,
                                         audio_repetition_penalty=1.1)
            try:
                msg = [m for m in processor.decode(outputs) if m is not None][0]
            except Exception as e:  # malformed generation (e.g. unterminated audio span) -> skip seed
                print(f"skip {c['id']} seed {seed}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                continue
            audio = msg.audio_codes_list[0].float().cpu().numpy()
            audio = audio.T if audio.ndim == 2 else audio
            path = out / f"{c['id']}_s{seed}.wav"
            sf.write(path, audio, sr)
            rec = dict(id=f"{c['id']}_s{seed}", voice=c["id"], seed=seed, instruction=c["instruction"],
                       text=cfg["reference_text"], lang="en", wav=str(path),
                       audio_s=round(len(audio) / sr, 2), wall_s=round(time.perf_counter() - t0, 1))
            meta.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    old = json.loads((out / "meta.json").read_text())["rows"] if (out / "meta.json").exists() else []
    ids = {r["id"] for r in meta}
    meta = [r for r in old if r["id"] not in ids] + meta
    (out / "meta.json").write_text(json.dumps(dict(model="MOSS-VoiceGenerator", sample_rate=sr, rows=meta),
                                              ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
