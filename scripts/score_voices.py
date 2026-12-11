"""Score cloned voices: intelligibility (Whisper CER) + identity (ECAPA speaker
similarity of every clip to the reference, per language).

    .venv/bin/python scripts/score_voices.py voices/clones/*/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jiwer
import numpy as np
import torch
import torchaudio
from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_eval import norm  # noqa: E402


def load_16k(path: str) -> torch.Tensor:
    import soundfile as sf
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.mean(1))
    return torchaudio.functional.resample(wav, sr, 16000) if sr != 16000 else wav


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("voice_dirs", nargs="+")
    ap.add_argument("--asr", default="large-v3-turbo")
    ap.add_argument("--out", default=str(ROOT / "voices" / "clones" / "summary.json"))
    args = ap.parse_args()

    from speechbrain.inference.speaker import EncoderClassifier
    spk = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                         savedir=str(ROOT / "models" / "spkrec-ecapa-voxceleb"))
    asr = WhisperModel(args.asr, device="cpu", compute_type="int8")

    def emb(path):
        with torch.no_grad():
            e = spk.encode_batch(load_16k(path).unsqueeze(0)).squeeze()
        return torch.nn.functional.normalize(e, dim=0)

    summary = []
    for d in args.voice_dirs:
        d = Path(d)
        res = json.loads((d / "results.json").read_text())
        ref_e = emb(res["reference"])
        for r in res["rows"]:
            wav = str(d / f"{r['id']}.wav")
            segs, _ = asr.transcribe(wav, language=r["lang"], beam_size=5, condition_on_previous_text=False)
            hyp = "".join(s.text for s in segs).strip()
            r["asr_text"] = hyp
            r["cer"] = round(jiwer.cer(norm(r["text"], r["lang"]), norm(hyp, r["lang"]) or "∅"), 3)
            r["spk_sim"] = round(float(torch.dot(ref_e, emb(wav))), 3)
            r["chars_per_s"] = round(len(norm(r["text"])) / max(r["audio_s"], 1e-3), 1)
        (d / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))

        def agg(key, lang=None):
            v = [r[key] for r in res["rows"] if lang is None
                 or (r["lang"] == lang and not r["id"].startswith("mix")) or (lang == "mix" and r["id"].startswith("mix"))]
            return round(float(np.mean(v)), 3) if v else None

        row = dict(voice=res["voice"],
                   cer_th=agg("cer", "th"), cer_en=agg("cer", "en"), cer_ar=agg("cer", "ar"), cer_mix=agg("cer", "mix"),
                   sim_th=agg("spk_sim", "th"), sim_en=agg("spk_sim", "en"), sim_ar=agg("spk_sim", "ar"),
                   sim_min=round(min(r["spk_sim"] for r in res["rows"]), 3),
                   rtf_mps=agg("rtf"))
        summary.append(row)
        print(json.dumps(row), flush=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
