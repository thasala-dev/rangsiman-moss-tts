"""Phase 2 baseline: run the MOSS-TTS-Nano ONNX teacher on Thai/English/Arabic
test sentences and record latency, RTF, peak RSS and the model's disk footprint.

Usage (from the project root):
    .venv/bin/python scripts/bench_teacher.py --threads 4 --voice Junhao
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import resource
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "MOSS-TTS-Nano"
sys.path.insert(0, str(UPSTREAM))

from onnx_tts_runtime import OnnxTtsRuntime  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sentences import SENTENCES  # noqa: E402


def dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "models"))
    ap.add_argument("--out-dir", default=str(ROOT / "baseline" / "teacher_wavs"))
    ap.add_argument("--voice", default="Junhao")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def maxrss() -> int:  # bytes on macOS, KiB on Linux
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r if sys.platform == 'darwin' else r * 1024

    rss0 = maxrss()
    t0 = time.perf_counter()
    rt = OnnxTtsRuntime(model_dir=args.model_dir, thread_count=args.threads,
                        max_new_frames=375, do_sample=True, sample_mode="fixed",
                        execution_provider="cpu")
    load_s = time.perf_counter() - t0
    rss_after_load = maxrss()

    rows = []
    for sid, lang, text in SENTENCES:
        t0 = time.perf_counter()
        res = rt.synthesize(text=text, voice=args.voice,
                            output_audio_path=str(out_dir / f"{sid}.wav"),
                            sample_mode="fixed", do_sample=True, streaming=False,
                            enable_wetext=False, enable_normalize_tts_text=True,
                            seed=args.seed)
        wall = time.perf_counter() - t0
        info = sf.info(str(out_dir / f"{sid}.wav"))
        sr, dur = info.samplerate, info.frames / info.samplerate
        frames = int(res["audio_token_ids"].shape[0])
        rows.append(dict(id=sid, lang=lang, text=text,
                         n_text_tokens=int(sum(len(c.get("text_token_ids", [])) for c in res["chunk_results"]))
                         if isinstance(res.get("chunk_results"), list) and res["chunk_results"]
                         and isinstance(res["chunk_results"][0], dict) else None,
                         frames=frames, audio_s=round(dur, 2), wall_s=round(wall, 2),
                         rtf=round(wall / dur, 3) if dur > 0 else None,
                         hit_max_frames=frames >= 375))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    summary = dict(
        voice=args.voice, threads=args.threads, load_s=round(load_s, 2),
        maxrss_before_load_mb=round(rss0 / 1e6), maxrss_after_load_mb=round(rss_after_load / 1e6),
        peak_rss_mb=round(maxrss() / 1e6), channels=info.channels,
        disk_tts_mb=round(dir_size_mb(Path(args.model_dir) / "MOSS-TTS-Nano-100M-ONNX")),
        disk_codec_mb=round(dir_size_mb(Path(args.model_dir) / "MOSS-Audio-Tokenizer-Nano-ONNX")),
        sample_rate=sr,
        rows=rows,
    )
    (ROOT / "baseline" / "teacher_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
