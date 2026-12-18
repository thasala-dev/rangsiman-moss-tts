"""Train the student.

    .venv/bin/python scripts/train.py --filelist data/train.jsonl --size s --out runs/s_v1
    .venv/bin/python scripts/train.py --filelist data/train.jsonl --resume runs/s_v1/last.pt --out runs/s_v1

Losses (VITS): mel L1 x45, KL, duration MSE (log domain), adversarial + feature matching.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # aten::vdot (spectral norm) missing on MPS
import torch  # noqa: E402
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from configs.sizes import SIZES  # noqa: E402
from mosslite.frontend import symbols as SYM  # noqa: E402
from mosslite.frontend.frontend import TextFrontend  # noqa: E402
from mosslite import audio as A  # noqa: E402
from mosslite.data import BucketSampler, TTSDataset, collate  # noqa: E402
from mosslite.model import commons  # noqa: E402
from mosslite.model.discriminators import (MultiPeriodDiscriminator, discriminator_loss,  # noqa: E402
                                           feature_loss, generator_loss, kl_loss)
from mosslite.model.vits import ModelConfig, Synthesizer  # noqa: E402


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save(path: Path, net_g, net_d, opt_g, opt_d, step, cfg):
    torch.save(dict(model=net_g.state_dict(), disc=net_d.state_dict(), opt_g=opt_g.state_dict(),
                    opt_d=opt_d.state_dict(), step=step, config=cfg.to_dict()), path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filelist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="s", choices=list(SIZES))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-from", default=None, help="older checkpoint to warm-start from (smaller symbol table ok)")
    ap.add_argument("--th-g2p", action="store_true", help="new run: Thai lexicon phones as input")
    ap.add_argument("--g2p-dropout", type=float, default=0.1, help="chance a known Thai word stays graphemes")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-decay", type=float, default=0.999875, help="per epoch")
    ap.add_argument("--steps", type=int, default=500_000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--c-mel", type=float, default=45.0)
    ap.add_argument("--c-kl", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--speakers-json", default=str(ROOT / "voices" / "selected" / "voices.json"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    init = None
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        cfg = ModelConfig(**ck["config"])
    elif args.init_from:
        # warm start from an older checkpoint whose symbol table is a prefix of the current one
        # (append-only rule): copy every weight, grow the text embedding, fresh optimizers
        init = torch.load(args.init_from, map_location="cpu")
        ck, cfg = None, ModelConfig(**{**init["config"], "n_symbols": len(SYM.SYMBOLS)})
    else:
        ck, cfg = None, ModelConfig(**SIZES[args.size])
        if args.th_g2p:
            cfg.n_symbols = len(SYM.SYMBOLS)
    th_g2p = cfg.n_symbols > SYM.N_SYMBOLS_V1
    fe = TextFrontend(th_g2p=th_g2p, g2p_dropout=args.g2p_dropout if th_g2p else 0.0)
    print(f"n_symbols {cfg.n_symbols}, thai g2p {th_g2p}, g2p dropout {fe.g2p_dropout}", flush=True)

    if not cfg.speakers and Path(args.speakers_json).exists():
        # official speaker_id order (what users/runtimes see), not alphabetical
        cfg.speakers = [v["name"] for v in sorted(json.loads(Path(args.speakers_json).read_text())["voices"],
                                                  key=lambda v: v["speaker_id"])]
        cfg.n_speakers = len(cfg.speakers)
    ds = TTSDataset(args.filelist, frontend=fe, cache_dir=str(out / "feature_cache"), speakers=cfg.speakers or None)
    if not cfg.speakers:  # new run: fix the speaker table from the data
        cfg.speakers = ds.speakers
        cfg.n_speakers = len(ds.speakers)
    assert cfg.speakers == ds.speakers, f"speaker table mismatch {cfg.speakers} vs {ds.speakers}"
    print(f"speakers ({cfg.n_speakers}): {cfg.speakers}", flush=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    dl = DataLoader(ds, batch_sampler=BucketSampler(ds, args.batch_size, args.seed), collate_fn=collate,
                    num_workers=args.workers, persistent_workers=args.workers > 0)

    net_g = Synthesizer(cfg).to(dev)
    net_d = MultiPeriodDiscriminator().to(dev)
    opt_g = torch.optim.AdamW(net_g.parameters(), args.lr, betas=(0.8, 0.99), eps=1e-9)
    opt_d = torch.optim.AdamW(net_d.parameters(), args.lr, betas=(0.8, 0.99), eps=1e-9)
    step = 0
    if init:
        sd = init["model"]
        emb = net_g.state_dict()["enc_p.emb.weight"].clone()
        emb[: sd["enc_p.emb.weight"].size(0)] = sd["enc_p.emb.weight"]
        net_g.load_state_dict({**sd, "enc_p.emb.weight": emb})
        net_d.load_state_dict(init["disc"])
        step = init["step"]
        print(f"init from {args.init_from} (step {step}), embedding {sd['enc_p.emb.weight'].size(0)} -> "
              f"{emb.size(0)} symbols", flush=True)
    if ck:
        net_g.load_state_dict(ck["model"]); net_d.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        step = ck["step"]
    epoch_start = step // max(len(dl), 1)
    sch_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, args.lr_decay, last_epoch=-1)
    sch_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, args.lr_decay, last_epoch=-1)
    for _ in range(epoch_start):
        sch_g.step(); sch_d.step()

    seg = cfg.segment_frames
    hop = net_g.hop_length
    log = open(out / "train_log.jsonl", "a")
    t_last = time.time()
    net_g.train(); net_d.train()
    while step < args.steps:
        for ids, x_len, langs, spec, y_len, wav, sid in dl:
            ids, x_len, langs, sid = ids.to(dev), x_len.to(dev), langs.to(dev), sid.to(dev)
            spec, y_len, wav = spec.to(dev), y_len.to(dev), wav.to(dev)

            y_hat, l_dur, attn, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = \
                net_g(ids, x_len, langs, spec, y_len, sid=sid)
            mel = A.spec_to_mel(spec)
            y_mel = commons.slice_segments(mel, ids_slice, seg)
            y_hat_mel = A.mel_spec(y_hat.squeeze(1))
            y = commons.slice_segments(wav, ids_slice * hop, seg * hop)
            n = min(y_hat_mel.size(-1), y_mel.size(-1))

            # discriminator
            y_d_r, y_d_g, _, _ = net_d(y, y_hat.detach())
            loss_d = discriminator_loss(y_d_r, y_d_g)
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            gn_d = torch.nn.utils.clip_grad_norm_(net_d.parameters(), 1000.0)
            opt_d.step()

            # generator
            _, y_d_g, fmap_r, fmap_g = net_d(y, y_hat)
            loss_mel = torch.nn.functional.l1_loss(y_mel[..., :n], y_hat_mel[..., :n]) * args.c_mel
            loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * args.c_kl
            loss_fm = feature_loss(fmap_r, fmap_g)
            loss_gen = generator_loss(y_d_g)
            loss_g = loss_gen + loss_fm + loss_mel + l_dur + loss_kl
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            gn_g = torch.nn.utils.clip_grad_norm_(net_g.parameters(), 1000.0)
            opt_g.step()
            step += 1

            if step % args.log_every == 0 or step == 1:
                rec = dict(step=step, loss_d=loss_d.item(), loss_gen=loss_gen.item(), loss_fm=loss_fm.item(),
                           loss_mel=loss_mel.item(), loss_dur=l_dur.item(), loss_kl=loss_kl.item(),
                           grad_g=float(gn_g), grad_d=float(gn_d), lr=opt_g.param_groups[0]["lr"],
                           sec_per_step=round((time.time() - t_last) / (args.log_every if step > 1 else 1), 3))
                t_last = time.time()
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                if not all(math.isfinite(v) for v in rec.values() if isinstance(v, float)):
                    raise RuntimeError("non-finite loss")
            if step % args.save_every == 0:
                save(out / f"G_{step}.pt", net_g, net_d, opt_g, opt_d, step, cfg)
                save(out / "last.pt", net_g, net_d, opt_g, opt_d, step, cfg)
            if step >= args.steps:
                break
        sch_g.step(); sch_d.step()
    save(out / "last.pt", net_g, net_d, opt_g, opt_d, step, cfg)


if __name__ == "__main__":
    main()
