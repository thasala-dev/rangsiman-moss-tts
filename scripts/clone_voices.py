"""Clone each designed reference voice into the th/en/ar test sentences with
MOSS-TTS-Local-Transformer-v1.5 (model loaded once).

    .venv-teacher/bin/python scripts/clone_voices.py voices/candidates/f_warm_s11.wav voices/candidates/m_warm_s22.wav
Output: voices/clones/<voice>/<sentence>.wav and voices/clones/<voice>/results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoModel, AutoProcessor

import _audio_compat  # noqa: F401,E402  (soundfile-based torchaudio.load)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sentences import SENTENCES  # noqa: E402

LANG_TAG = {"th": "Thai", "en": "English", "ar": "Arabic"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("references", nargs="+")
    ap.add_argument("--model", default=str(ROOT / "models" / "MOSS-TTS-Local-Transformer-v1.5"))
    ap.add_argument("--codec", default=str(ROOT / "models" / "MOSS-Audio-Tokenizer-v2"))
    ap.add_argument("--out-root", default=str(ROOT / "voices" / "clones"))
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--only", default=None, help="comma-separated sentence ids")
    ap.add_argument("--texts", default=None, help="JSON {id: text} overriding sentence text (e.g. normalized)")
    ap.add_argument("--names", default=None, help="comma-separated output names (default: reference file stem)")
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, codec_path=args.codec)
    # MOSS audio codec gives wrong codes/audio on MPS (verified: roundtrip unintelligible) -> keep on CPU
    processor.audio_tokenizer = processor.audio_tokenizer.to("cpu" if args.device == "mps" else args.device)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, attn_implementation="sdpa",
                                      torch_dtype=torch.bfloat16).to(args.device).eval()
    sr = int(processor.model_config.sampling_rate)
    sentences = [s for s in SENTENCES if not args.only or s[0] in args.only.split(",")]
    if args.texts:
        over = json.loads(Path(args.texts).read_text())
        sentences = [(sid, lang, over.get(sid, text)) for sid, lang, text in sentences]
    names = args.names.split(",") if args.names else [Path(r).stem for r in args.references]

    for ref, voice in zip(args.references, names):
        out = Path(args.out_root) / voice
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for sid, lang, text in sentences:
            torch.manual_seed(args.seed)
            msg = processor.build_user_message(text=text, reference=[str(Path(ref).resolve())],
                                               language=LANG_TAG[lang])
            batch = processor([[msg]], mode="generation")
            t0 = time.perf_counter()
            with torch.no_grad():
                outputs = model.generate(input_ids=batch["input_ids"].to(args.device),
                                         attention_mask=batch["attention_mask"].to(args.device),
                                         max_new_tokens=1024, do_sample=True, audio_temperature=1.7,
                                         audio_top_p=0.8, audio_top_k=25, audio_repetition_penalty=1.0)
                m = [x for x in processor.decode(outputs) if x is not None][0]
            wall = time.perf_counter() - t0
            audio = m.audio_codes_list[0].float().cpu().numpy()
            audio = audio.T if audio.ndim == 2 else audio
            sf.write(out / f"{sid}.wav", audio, sr)
            dur = len(audio) / sr
            rows.append(dict(id=sid, lang=lang, text=text, audio_s=round(dur, 2), wall_s=round(wall, 1),
                             rtf=round(wall / max(dur, 1e-6), 2)))
            print(voice, json.dumps(rows[-1], ensure_ascii=False), flush=True)
        (out / "results.json").write_text(json.dumps(dict(voice=voice, reference=ref, sample_rate=sr, rows=rows),
                                                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
