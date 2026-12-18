"""Generate the distillation dataset with MOSS-TTS-Local-Transformer-v1.5, cloning
one or more synthetic reference voices, then keep only clips that pass ASR checks.
Each sentence is assigned to exactly one voice (stable hash of its id), so N voices
cost the same teacher time as one.

Adaptive candidates: every sentence gets ONE take first; a second take (up to
--candidates) is generated only if Whisper rejected all earlier takes. Run the
generator and the watching filter side by side:

    .venv-teacher/bin/python scripts/gen_dataset.py --batch-size 4          # teacher (MPS/CUDA)
    .venv/bin/python scripts/gen_dataset.py --filter-only --watch           # Whisper, scores as clips appear

Resumable: existing candidate wavs are skipped. Output:
    data/distill/wavs/<id>__<voice>_c<k>.wav  candidates (24 kHz mono)
    data/distill/train.jsonl / val.jsonl      accepted clips {"wav","text","lang","speaker",...}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ["OUT_DIR"]).resolve() if os.environ.get("OUT_DIR") else ROOT / "data" / "distill"
LANG_TAG = {"th": "Thai", "en": "English", "ar": "Arabic"}
# max CER to accept (Whisper's own Thai/Arabic errors are higher than English)
CER_MAX = {"th": 0.12, "en": 0.06, "ar": 0.12}
CPS_RANGE = (5.0, 25.0)   # normalized chars per second
SCRIPT_RE = {"th": r"[^\u0E00-\u0E7F]", "ar": r"[^\u0600-\u06FF]", "en": r"[^a-z]"}


def parse_voices(spec: str) -> dict[str, str]:
    """'name=path,name=path' (or a single path -> name from file stem)."""
    out = {}
    for item in spec.split(","):
        name, _, path = item.rpartition("=")
        out[name or Path(path).stem] = str(Path(path).resolve())
    return out


def voice_for(rid: str, names: list[str]) -> str:
    return names[zlib.crc32(rid.encode()) % len(names)]


def codeswitch_cer(ref: str, hyp: str, lang: str) -> float:
    """For mixed-language sentences Whisper (forced to the primary language)
    transliterates the foreign words, so plain CER is meaningless. Score only the
    primary-script characters and ignore insertions (the transliterations)."""
    import re
    import jiwer
    r, h = re.sub(SCRIPT_RE[lang], "", ref), re.sub(SCRIPT_RE[lang], "", hyp)
    if not r:
        return 0.0
    o = jiwer.process_characters(r, h or "∅")
    return (o.substitutions + o.deletions) / len(r)


def accepted(s: dict, r: dict) -> bool:
    return (s["cer"] <= CER_MAX[r["lang"]] and CPS_RANGE[0] <= s["cps"] <= CPS_RANGE[1]
            and s["audio_s"] <= 20)


def load_scores(rows_by_id: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    p = OUT / "asr_scores.jsonl"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            s = json.loads(line)
            out.setdefault(s["id"], []).append(s)
    return out


def existing_takes(wav_dir: Path) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for w in wav_dir.glob("*.wav"):
        rid, rest = w.stem.split("__")
        out.setdefault(rid, set()).add(int(rest.rsplit("_c", 1)[1]))
    return out


def to_device(module, device: str, retries: int = 30):
    """Move a module tensor by tensor, retrying transient CUDA OOMs. On the shared
    DGX Spark (unified memory) a whole-module .to() intermittently fails with
    'out of memory' even with 40+ GB free; per-tensor moves with retry succeed."""
    import torch
    if device in ("cpu", "mps"):
        return module.to(device)
    for t in list(module.parameters()) + list(module.buffers()):
        for attempt in range(retries):
            try:
                t.data = t.data.to(device)
                break
            except Exception as e:  # torch.AcceleratorError / OutOfMemoryError
                if "out of memory" not in str(e) or attempt == retries - 1:
                    raise
                torch.cuda.empty_cache()
                time.sleep(2)
    return module


def generate(args) -> None:
    import librosa
    import torch
    from transformers import AutoModel, AutoProcessor

    import _audio_compat  # noqa: F401  (soundfile-based torchaudio.load)

    rows = [json.loads(l) for l in open(ROOT / "data" / "text" / "corpus.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["split"] in ("train", "val")]
    if args.langs:
        rows = [r for r in rows if r["lang"] in args.langs.split(",")]
    rows = rows[args.shard::args.num_shards]
    if args.limit:
        rows = rows[: args.limit]
    wav_dir = OUT / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, codec_path=args.codec)
    # MOSS audio codec gives wrong codes/audio on MPS (verified: roundtrip unintelligible) -> keep on CPU
    processor.audio_tokenizer = to_device(processor.audio_tokenizer, "cpu" if args.device == "mps" else args.device)
    model = to_device(AutoModel.from_pretrained(args.model, trust_remote_code=True, attn_implementation="sdpa",
                                                torch_dtype=torch.bfloat16), args.device).eval()
    sr = int(processor.model_config.sampling_rate)
    if args.voices:
        voices = parse_voices(args.voices)
    else:
        sel = json.loads((ROOT / "voices" / "selected" / "voices.json").read_text())["voices"]
        sel = sorted(sel, key=lambda v: v["speaker_id"])
        voices = {v["name"]: str(ROOT / "voices" / "selected" / f"{v['name']}.wav") for v in sel}
    names = list(voices)  # speaker_id order -> assignment independent of the names themselves
    print("voices:", names, flush=True)
    # Encode each reference ONCE: passing a path re-runs the (CPU) codec on the
    # 12-17 s reference for every sentence, which dominated generation time.
    n_vq = int(processor.model_config.n_vq)
    ref_codes = {name: processor.encode_audios_from_path([path], n_vq=n_vq)[0] for name, path in voices.items()}
    log = open(OUT / f"gen_log_shard{args.shard}.jsonl", "a", encoding="utf-8")

    rows_by_id = {r["id"]: r for r in rows}
    order = {r["id"]: i for i, r in enumerate(rows)}
    done_flag = OUT / f"gen_done_shard{args.shard}"
    done_flag.unlink(missing_ok=True)
    t_start, audio_total, n_done, waited = time.time(), 0.0, 0, 0

    def next_jobs():
        """Retries (all takes scored, none accepted) first, then the next wave of new sentences."""
        takes, scores = existing_takes(wav_dir), load_scores(rows_by_id)
        retries, pending_scores = [], 0
        for rid, ks in takes.items():
            if rid not in rows_by_id:
                continue
            sc = scores.get(rid, [])
            if len(sc) < len(ks):
                pending_scores += 1
                continue
            if not any(accepted(x, rows_by_id[rid]) for x in sc) and max(ks) + 1 < args.candidates:
                retries.append((rows_by_id[rid], max(ks) + 1))
        new = [(r, 0) for r in rows if r["id"] not in takes]
        new = new[: args.wave]
        jobs = sorted(retries, key=lambda j: order[j[0]["id"]]) + new
        jobs = [(r, k, voice_for(r["id"], names)) for r, k in jobs]
        jobs = [(r, k, v, wav_dir / f"{r['id']}__{v}_c{k}.wav") for r, k, v in jobs]
        jobs.sort(key=lambda j: len(j[0]["teacher_text"]))  # little padding inside a batch
        return jobs, pending_scores

    while True:
        jobs, pending = next_jobs()
        if not jobs:
            if pending and waited < args.wait_filter:  # retries depend on scores not written yet
                time.sleep(60)
                waited += 60
                continue
            break
        waited = 0
        print(f"wave: {len(jobs)} takes (pending scores {pending}), batch size {args.batch_size}", flush=True)
        for b0 in range(0, len(jobs), args.batch_size):
            chunk = jobs[b0:b0 + args.batch_size]
            torch.manual_seed(zlib.crc32("|".join(f"{r['id']}/{k}" for r, k, _, _ in chunk).encode()))
            convs = [[processor.build_user_message(text=r["teacher_text"], reference=[ref_codes[v]],
                                                   language=LANG_TAG[r["lang"]])] for r, k, v, _ in chunk]
            batch = processor(convs, mode="generation")
            max_new = min(1024, 40 + 3 * max(len(r["teacher_text"]) for r, *_ in chunk))
            with torch.no_grad():
                outputs = model.generate(input_ids=batch["input_ids"].to(args.device),
                                         attention_mask=batch["attention_mask"].to(args.device),
                                         max_new_tokens=max_new, do_sample=True, audio_temperature=1.7,
                                         audio_top_p=0.8, audio_top_k=25, audio_repetition_penalty=1.0)
                try:
                    decoded = processor.decode(outputs)
                except Exception as e:  # one malformed row can break batch decode -> write placeholders below
                    print(f"decode failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
                    decoded = [None] * len(chunk)
            for (r, k, voice, path), m in zip(chunk, decoded):
                if m is None or not m.audio_codes_list:
                    audio = np.zeros(2400, np.float32)  # 0.1 s silence: scored as rejected -> retried
                else:
                    audio = m.audio_codes_list[0].float().cpu().numpy()
                    audio = audio.mean(0) if audio.ndim == 2 else audio
                    if sr != 24000:
                        audio = librosa.resample(audio, orig_sr=sr, target_sr=24000, res_type="soxr_hq")
                part = path.with_name(path.name + ".part")
                sf.write(part, audio, 24000, subtype="PCM_16", format="WAV")
                os.replace(part, path)  # filter never sees half-written files
                audio_total += len(audio) / 24000
                log.write(json.dumps(dict(id=r["id"], k=k, speaker=voice, audio_s=round(len(audio) / 24000, 2),
                                          t=round(time.time(), 1))) + "\n")
            log.flush()
            n_done += len(chunk)
            el = time.time() - t_start
            print(f"[{n_done}] audio {audio_total / 3600:.3f} h in {el / 3600:.3f} h "
                  f"(RTF {el / max(audio_total, 1e-6):.3f})", flush=True)
    done_flag.write_text(str(time.time()))
    print("generation finished", flush=True)


def filter_only(args) -> None:
    import jiwer
    from faster_whisper import WhisperModel
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from asr_eval import norm

    rows = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data" / "text" / "corpus.jsonl", encoding="utf-8")}
    if args.asr_backend == "hf":  # transformers on GPU (CTranslate2 has no CUDA build for ARM64 / DGX Spark)
        asr = HFWhisper(args.asr_hf, args.beam)
    else:
        asr = WhisperModel(args.asr, device="cpu", compute_type="int8", cpu_threads=args.asr_threads)
    scores_path = OUT / "asr_scores.jsonl"
    done = set()
    if scores_path.exists():
        done = {json.loads(l)["wav"] for l in open(scores_path, encoding="utf-8")}
    while True:
        new = score_new(args, asr, rows, scores_path, done, norm, jiwer)
        if new or not args.watch:
            write_lists(rows, scores_path)
        if not args.watch:
            return
        flags = [OUT / f"gen_done_shard{i}" for i in range(args.num_shards)]
        if new == 0 and all(f.exists() for f in flags):
            print("generation finished and all clips scored", flush=True)
            return
        if new == 0:
            time.sleep(30)


class HFWhisper:
    """Same model (Whisper large-v3-turbo) via transformers on CUDA, with the
    faster-whisper transcribe() interface used below."""

    def __init__(self, name: str, beam: int):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.proc = WhisperProcessor.from_pretrained(name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float16)
        self.model = to_device(self.model, "cuda").eval()
        self.beam = beam

    def transcribe(self, pcm, language: str, **_):
        feats = self.proc(pcm, sampling_rate=16000, return_tensors="pt").input_features
        with self.torch.no_grad():
            ids = self.model.generate(feats.to("cuda", self.torch.float16), language=language, task="transcribe",
                                      num_beams=self.beam, max_new_tokens=440)
        text = self.proc.batch_decode(ids, skip_special_tokens=True)[0]

        class Seg:
            pass
        seg = Seg()
        seg.text = text
        return [seg], None


def score_new(args, asr, rows, scores_path, done, norm, jiwer) -> int:
    n = 0
    with open(scores_path, "a", encoding="utf-8") as f:
        for wav in sorted((OUT / "wavs").glob("*.wav")):
            if wav.name in done:
                continue
            rid, voice = wav.stem.rsplit("_c", 1)[0].split("__")
            r = rows[rid]
            # decode ourselves (16 kHz float array): avoids faster-whisper's PyAV reader,
            # which breaks with some PyAV versions (e.g. in the NVIDIA/vLLM container)
            import librosa
            pcm, wsr = sf.read(str(wav), dtype="float32")
            pcm = librosa.resample(pcm, orig_sr=wsr, target_sr=16000) if wsr != 16000 else pcm
            segs, _ = asr.transcribe(pcm, language=r["lang"], beam_size=args.beam,
                                     condition_on_previous_text=False)
            hyp = "".join(s.text for s in segs).strip()
            ref = norm(r["teacher_text"], r["lang"])
            info = sf.info(str(wav))
            hyp_n = norm(hyp, r["lang"])
            mixed = len(r.get("langs_present", [r["lang"]])) > 1
            cer = codeswitch_cer(ref, hyp_n, r["lang"]) if mixed else jiwer.cer(ref, hyp_n or "∅")
            f.write(json.dumps(dict(wav=wav.name, id=rid, speaker=voice, mixed=mixed, cer=round(cer, 4),
                                    audio_s=round(info.duration, 2), cps=round(len(ref) / max(info.duration, 1e-3), 1),
                                    asr=hyp), ensure_ascii=False) + "\n")
            f.flush()
            done.add(wav.name)
            n += 1
            if n % 50 == 0:
                print(f"scored {len(done)} clips", flush=True)
    return n


def write_lists(rows, scores_path) -> None:
    """Choose the best accepted take per sentence -> train.jsonl / val.jsonl."""
    if not scores_path.exists():
        return
    best: dict[str, dict] = {}
    for l in open(scores_path, encoding="utf-8"):
        s = json.loads(l)
        if accepted(s, rows[s["id"]]) and (s["id"] not in best or s["cer"] < best[s["id"]]["cer"]):
            best[s["id"]] = s
    counts = {}
    for split in ("train", "val"):
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for rid, s in sorted(best.items()):
                r = rows[rid]
                if r["split"] != split:
                    continue
                f.write(json.dumps(dict(wav=f"wavs/{s['wav']}", text=r["raw"], lang=r["lang"], speaker=s["speaker"],
                                        cer=s["cer"],
                                        category=r["category"], source=r["source"], license=r["license"]),
                                   ensure_ascii=False) + "\n")
                counts[split] = counts.get(split, 0) + 1
    total = len({json.loads(l)["id"] for l in open(scores_path, encoding="utf-8")})
    hours = sum(s["audio_s"] for s in best.values()) / 3600
    summary = dict(sentences_scored=total, accepted=len(best), accept_rate=round(len(best) / max(total, 1), 3),
                   accepted_hours=round(hours, 2), **counts)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", default=None,
                    help="name=path[,name=path...]; default: every voice in voices/selected/voices.json")
    ap.add_argument("--model", default=str(ROOT / "models" / "MOSS-TTS-Local-Transformer-v1.5"))
    ap.add_argument("--codec", default=str(ROOT / "models" / "MOSS-Audio-Tokenizer-v2"))
    ap.add_argument("--device", default="cuda" if __import__("shutil").which("nvidia-smi") else "mps")
    ap.add_argument("--candidates", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=1, help="sentences per generate() call (GPU: 8-32)")
    ap.add_argument("--wave", type=int, default=600, help="sentences per balanced wave")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--langs", default="", help="comma list, e.g. 'th': generate only these corpus languages")
    ap.add_argument("--filter-only", action="store_true")
    ap.add_argument("--asr", default="large-v3-turbo")
    ap.add_argument("--beam", type=int, default=1, help="Whisper beam size (1 = greedy, ~2-3x faster than 5)")
    ap.add_argument("--asr-threads", type=int, default=6)
    ap.add_argument("--asr-backend", choices=["ct2", "hf"], default="ct2",
                    help="ct2 = faster-whisper on CPU; hf = transformers on GPU (DGX Spark)")
    ap.add_argument("--asr-hf", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--watch", action="store_true", help="filter: keep scoring until generation is done")
    ap.add_argument("--wait-filter", type=int, default=3600, help="generator: max seconds to wait for scores")
    args = ap.parse_args()
    filter_only(args) if args.filter_only else generate(args)


if __name__ == "__main__":
    main()
