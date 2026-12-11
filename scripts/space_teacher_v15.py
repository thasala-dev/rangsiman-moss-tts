"""Early check of MOSS-TTS-v1.5 (8B) via the official public HF Space, while the
local weights download. Only the generic spec test sentences are sent.

    .venv/bin/python scripts/space_teacher_v15.py
    .venv/bin/python scripts/asr_eval.py baseline/teacher_v15space_results.json --wav-dir baseline/teacher_v15space_wavs
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import soundfile as sf
from gradio_client import Client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sentences import SENTENCES  # noqa: E402

LANG_TAG = {"th": "Thai", "en": "English", "ar": "Arabic"}


def main() -> None:
    out_dir = ROOT / "baseline" / "teacher_v15space_wavs"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = Client("OpenMOSS-Team/MOSS-TTS-v1.5", verbose=False)
    rows = []
    for sid, lang, text in SENTENCES:
        for attempt in range(3):
            try:
                t0 = time.perf_counter()
                audio_path, status = client.predict(
                    text=text, reference_audio=None, mode_with_reference="Clone",
                    duration_control_enabled=False, duration_tokens=1,
                    language_tag=LANG_TAG[lang], temperature=1.7, top_p=0.8, top_k=25,
                    repetition_penalty=1.0, max_new_tokens=4096, api_name="/run_inference")
                break
            except Exception as e:  # queue / quota hiccups
                print(f"{sid}: attempt {attempt + 1} failed: {e}", flush=True)
                time.sleep(10)
        else:
            continue
        wall = time.perf_counter() - t0
        dst = out_dir / f"{sid}.wav"
        data, sr = sf.read(audio_path)
        sf.write(dst, data, sr)
        rows.append(dict(id=sid, lang=lang, text=text, audio_s=round(len(data) / sr, 2),
                         wall_s=round(wall, 1), status=str(status)[:200]))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    (ROOT / "baseline" / "teacher_v15space_results.json").write_text(json.dumps(
        dict(model="MOSS-TTS-v1.5 (8B) via HF Space", sample_rate=sr, rows=rows),
        ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
