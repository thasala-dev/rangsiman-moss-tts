"""Synthesize speech with a released Rangsiman MOSS TTS ONNX model.

    python inference/python/synthesize.py --model-dir <hf download> --text "สวัสดีครับ" --speaker kawin --out out.wav

Needs onnxruntime, numpy, soundfile and this repository's `mosslite` package (the text frontend).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosslite.frontend import symbols as S  # noqa: E402
from mosslite.frontend.frontend import TextFrontend  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model", default="model.int8.onnx", help="model.int8.onnx | model.w8.onnx | model.fp16.onnx | model.onnx")
    ap.add_argument("--text", required=True)
    ap.add_argument("--lang", default="th", choices=S.LANGS, help="main language of the text")
    ap.add_argument("--speaker", default="kawin")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.667)
    ap.add_argument("--out", default="out.wav")
    a = ap.parse_args()

    d = Path(a.model_dir)
    cfg = json.loads((d / "config.json").read_text())
    speakers = json.loads((d / "speakers.json").read_text())
    th_g2p = cfg["n_symbols"] > S.N_SYMBOLS_V1  # v0.3+: Thai words are read through the pronunciation lexicon
    lex = d / "th_lexicon.tsv"  # the lexicon the model was trained with; falls back to the repository copy
    fe = TextFrontend(th_g2p=th_g2p, th_lexicon_path=str(lex) if lex.exists() else None)
    f = fe(a.text, a.lang)
    if max(f.ids) >= cfg["n_symbols"]:
        sys.exit("frontend symbol table is newer than this model")

    opts = ort.SessionOptions()
    if "w8" in a.model:
        opts.add_session_config_entry("session.disable_quant_qdq", "1")  # int8 download, float compute
    sess = ort.InferenceSession(str(d / a.model), opts, providers=["CPUExecutionProvider"])
    audio = sess.run(None, {
        "input_ids": np.array([f.ids], np.int64),
        "lang_ids": np.array([f.langs], np.int64),
        "scales": np.array([a.noise, 1.0 / a.speed], np.float32),
        "speaker_id": np.array([speakers[a.speaker]], np.int64),
    })[0][0]
    sf.write(a.out, audio, cfg["sample_rate"])
    print(f"{a.out}: {len(audio) / cfg['sample_rate']:.2f} s, speaker {a.speaker}")


if __name__ == "__main__":
    main()
