"""Benchmark exported student ONNX files: disk size, RTF and peak RAM on CPU.
Each (file, threads) runs in a fresh subprocess so peak RSS is per-model.

    .venv/bin/python scripts/bench_student.py onnx_out/*/model*.onnx --threads 1 4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = r"""
import json, resource, sys, time
import numpy as np, onnxruntime as ort
path, threads, target_s = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
t0 = time.perf_counter(); s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"]); load = time.perf_counter() - t0
rng = np.random.default_rng(0)
T = 60                                   # ~ one Thai sentence of graphemes
ids = rng.integers(5, 150, (1, T)).astype(np.int64); langs = np.zeros_like(ids)
sr = 24000
# untrained duration predictor -> ~1 frame/token; length_scale stretches to target length
ls = target_s * sr / 256 / T
feeds = {"input_ids": ids, "lang_ids": langs, "scales": np.array([0.667, ls], np.float32)}
s.run(None, feeds)                       # warm-up
times = []
for _ in range(5):
    t0 = time.perf_counter(); a = s.run(None, feeds)[0]; times.append(time.perf_counter() - t0)
dur = a.shape[1] / sr
r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps(dict(audio_s=round(dur, 2), latency_s=round(float(np.median(times)), 4),
      rtf=round(float(np.median(times)) / dur, 4), load_s=round(load, 2),
      peak_rss_mb=round((r if sys.platform == "darwin" else r * 1024) / 1e6))))
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--out", default=str(ROOT / "benchmark" / "student_onnx_bench.json"))
    args = ap.parse_args()
    rows = []
    for m in args.models:
        for th in args.threads:
            p = subprocess.run([sys.executable, "-c", CHILD, m, str(th), str(args.seconds)],
                               capture_output=True, text=True)
            if p.returncode != 0:
                rows.append(dict(model=m, threads=th, error=p.stderr.strip().splitlines()[-1][:200]))
            else:
                rows.append(dict(model=m, threads=th, size_mb=round(Path(m).stat().st_size / 1e6, 1),
                                 **json.loads(p.stdout.strip().splitlines()[-1])))
            print(json.dumps(rows[-1]), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
