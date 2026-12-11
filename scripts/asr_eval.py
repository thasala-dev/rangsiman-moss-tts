"""Intelligibility check: transcribe generated WAVs with Whisper and compute CER
against the input text (per language). Used for baseline + later student evals.

Usage:
    .venv/bin/python scripts/asr_eval.py baseline/teacher_results.json --model large-v3-turbo
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import jiwer
from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parents[1]


def norm(s: str, lang: str | None = None) -> str:
    """Comparison form. With lang, digits/abbreviations are first verbalized by
    our own frontend, so Whisper's "1,299" matches the spoken words and vice versa."""
    if lang:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from mosslite.frontend.normalize import normalize
        s = "".join(r.text for r in normalize(s, primary=lang))
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"[ً-ْٰ]", "", s)  # Arabic harakat
    s = re.sub(r"[^\w]", "", s)  # drop punctuation + whitespace (Thai has no spaces)
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results_json")
    ap.add_argument("--wav-dir", default=None)
    ap.add_argument("--model", default="large-v3-turbo")
    args = ap.parse_args()

    res_path = Path(args.results_json)
    data = json.loads(res_path.read_text())
    wav_dir = Path(args.wav_dir) if args.wav_dir else res_path.parent / "teacher_wavs"
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    for row in data["rows"]:
        segs, info = model.transcribe(str(wav_dir / f"{row['id']}.wav"),
                                      language=row["lang"], beam_size=5,
                                      condition_on_previous_text=False)
        hyp = "".join(s.text for s in segs).strip()
        row["asr_text"] = hyp
        row["cer"] = round(jiwer.cer(norm(row["text"]), norm(hyp) or "∅"), 3)
        print(f"{row['id']:7} CER={row['cer']:<6} | {hyp[:90]}", flush=True)

    by_lang: dict[str, list[float]] = {}
    for r in data["rows"]:
        key = "mix" if r["id"].startswith("mix") else r["lang"]
        by_lang.setdefault(key, []).append(r["cer"])
    data["asr_model"] = args.model
    data["mean_cer"] = {k: round(sum(v) / len(v), 3) for k, v in by_lang.items()}
    res_path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print("mean CER:", data["mean_cer"])


if __name__ == "__main__":
    main()
