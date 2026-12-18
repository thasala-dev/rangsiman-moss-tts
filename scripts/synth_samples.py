"""Render listening samples from a training checkpoint: every voice x the quick-check sentences.

    python3 scripts/synth_samples.py --ckpt runs/v0.1/G_5000.pt --out runs/v0.1/samples/5000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from mosslite import audio as A  # noqa: E402
from mosslite.frontend import symbols as SYM  # noqa: E402
from mosslite.frontend.frontend import TextFrontend  # noqa: E402
from mosslite.model.vits import ModelConfig, Synthesizer  # noqa: E402
from test_sentences import SENTENCES  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--noise", type=float, default=0.667)
    ap.add_argument("--speakers", default="", help="comma list; default all")
    ap.add_argument("--filelist", default="", help="jsonl (text, lang, speaker, id): one sample per row "
                                                    "in its own voice, instead of every voice x quick-check set")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = ModelConfig(**ck["config"])
    net = Synthesizer(cfg)
    net.load_state_dict(ck["model"])
    net.eval().to(args.device)
    fe = TextFrontend(th_g2p=cfg.n_symbols > SYM.N_SYMBOLS_V1)
    speakers = cfg.speakers or ["default"]
    wanted = [s for s in args.speakers.split(",") if s] or speakers
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    if args.filelist:
        rows = [json.loads(l) for l in open(args.filelist, encoding="utf-8") if l.strip()]
        jobs = [(r["speaker"], r.get("id") or Path(r["wav"]).stem.split("__")[0], r["lang"], r["text"]) for r in rows]
    else:
        jobs = [(spk, sent_id, lang, text) for spk in wanted for sent_id, lang, text in SENTENCES]
    torch.manual_seed(0)
    with torch.no_grad():
        for spk, sent_id, lang, text in jobs:
            sid = torch.tensor([speakers.index(spk)], device=args.device) if cfg.n_speakers > 1 else None
            f = fe(text, lang)
            x = torch.tensor([f.ids], device=args.device)
            langs = torch.tensor([f.langs], device=args.device)
            audio, _ = net.infer(x, torch.tensor([x.size(1)], device=args.device), langs,
                                 noise_scale=args.noise, sid=sid, max_frames=2000)
            wav = audio.squeeze().clamp(-1, 1).cpu().numpy()
            name = f"{spk}_{sent_id}.wav"
            sf.write(out / name, wav, A.SR)
            index.append(dict(file=name, speaker=spk, id=sent_id, lang=lang, text=text,
                              seconds=round(len(wav) / A.SR, 2)))
    (out / "index.json").write_text(json.dumps(dict(ckpt=args.ckpt, step=ck.get("step"), items=index),
                                               ensure_ascii=False, indent=1))
    print(f"{len(index)} samples -> {out} (step {ck.get('step')})")


if __name__ == "__main__":
    main()
