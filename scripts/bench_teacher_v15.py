"""Check MOSS-TTS-Local-Transformer-v1.5 (4B, claims Thai) on the same test
sentences used for the Nano baseline. Runs on Apple MPS (or CUDA/CPU).

Usage (separate venv: torch 2.9.1 + transformers 5.0.0):
    .venv-teacher/bin/python scripts/bench_teacher_v15.py
    .venv/bin/python scripts/asr_eval.py baseline/teacher_v15_results.json --wav-dir baseline/teacher_v15_wavs
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sentences import SENTENCES  # noqa: E402

LANG_TAG = {"th": "Thai", "en": "English", "ar": "Arabic"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "MOSS-TTS-Local-Transformer-v1.5"))
    ap.add_argument("--codec", default=str(ROOT / "models" / "MOSS-Audio-Tokenizer-v2"))
    ap.add_argument("--out-dir", default=str(ROOT / "baseline" / "teacher_v15_wavs"))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--reference", default=None, help="optional reference wav (voice cloning)")
    ap.add_argument("--no-lang-tag", action="store_true")
    ap.add_argument("--only", default=None, help="comma-separated ids")
    args = ap.parse_args()

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, codec_path=args.codec)
    # MOSS audio codec gives wrong codes/audio on MPS (verified: roundtrip unintelligible) -> keep on CPU
    processor.audio_tokenizer = processor.audio_tokenizer.to("cpu" if args.device == "mps" else args.device)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True,
                                      attn_implementation="sdpa", torch_dtype=dtype).to(args.device)
    model.eval()
    load_s = time.perf_counter() - t0
    sr = int(processor.model_config.sampling_rate)

    rows = []
    sentences = [s for s in SENTENCES if not args.only or s[0] in args.only.split(",")]
    for sid, lang, text in sentences:
        torch.manual_seed(args.seed)
        kw = {} if args.no_lang_tag else {"language": LANG_TAG[lang]}
        if args.reference:
            kw["reference"] = [args.reference]
        batch = processor([[processor.build_user_message(text=text, **kw)]], mode="generation")
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                input_ids=batch["input_ids"].to(args.device),
                attention_mask=batch["attention_mask"].to(args.device),
                max_new_tokens=1024, do_sample=True,
                audio_temperature=1.7, audio_top_p=0.8, audio_top_k=25,
                audio_repetition_penalty=1.0)
            msgs = [m for m in processor.decode(outputs) if m is not None]
        wall = time.perf_counter() - t0
        audio = msgs[0].audio_codes_list[0].float().cpu().numpy()  # [channels, samples]
        audio = audio.T if audio.ndim == 2 else audio
        sf.write(out_dir / f"{sid}.wav", audio, sr)
        dur = audio.shape[0] / sr
        rows.append(dict(id=sid, lang=lang, text=text, audio_s=round(dur, 2),
                         wall_s=round(wall, 2), rtf=round(wall / max(dur, 1e-6), 3)))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = dict(model=Path(args.model).name, device=args.device, dtype=args.dtype,
                   lang_tag=not args.no_lang_tag, reference=args.reference,
                   load_s=round(load_s, 1), peak_rss_mb=round((r if sys.platform == "darwin" else r * 1024) / 1e6),
                   sample_rate=sr, rows=rows)
    (out_dir.parent / f"{out_dir.name.replace('_wavs', '')}_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
