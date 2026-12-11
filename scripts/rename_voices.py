"""Rename preset voices everywhere (speaker_id order never changes).

    .venv/bin/python scripts/rename_voices.py old=new[:ชื่อไทย:Display] ... [--data-only]

Updates voices/selected/<name>.wav, voices.json, voices/samples/<id>_<name>.wav,
and generated data: data/distill/wavs/<id>__<voice>_c<k>.wav plus the "wav"/
"speaker" fields in asr_scores.jsonl, train.jsonl, val.jsonl.
Do NOT run --data while gen_dataset.py is still writing (it would regenerate).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEL = ROOT / "voices" / "selected"
DATA = ROOT / "data" / "distill"


def parse(specs):
    out = {}
    for s in specs:
        old, new = s.split("=", 1)
        parts = new.split(":")
        out[old] = dict(name=parts[0], th=parts[1] if len(parts) > 1 else None,
                        en=parts[2] if len(parts) > 2 else parts[0].capitalize())
    return out


def rename_voices(m):
    j = json.loads((SEL / "voices.json").read_text())
    for v in j["voices"]:
        if v["name"] not in m:
            continue
        old, new = v["name"], m[v["name"]]
        (SEL / f"{old}.wav").rename(SEL / f"{new['name']}.wav")
        s = ROOT / "voices" / "samples" / f"{v['speaker_id']}_{old}.wav"
        if s.exists():
            s.rename(s.with_name(f"{v['speaker_id']}_{new['name']}.wav"))
        v["name"], v["display_name"] = new["name"], new["en"]
        if new["th"]:
            v["display_name_th"] = new["th"]
        v.setdefault("previous_names", []).append(old)
    (SEL / "voices.json").write_text(json.dumps(j, ensure_ascii=False, indent=2))
    for v in j["voices"]:
        print(v["speaker_id"], v["name"], v.get("display_name_th"), v.get("style"))


def rename_data(m):
    names = {k: v["name"] for k, v in m.items()}

    def new_wav(w):
        rid, rest = w.split("__")
        voice, k = rest.rsplit("_c", 1)
        return f"{rid}__{names.get(voice, voice)}_c{k}"

    n = 0
    for w in (DATA / "wavs").glob("*.wav") if (DATA / "wavs").exists() else []:
        nw = new_wav(w.name)
        if nw != w.name:
            w.rename(w.with_name(nw))
            n += 1
    for f in ("asr_scores.jsonl", "train.jsonl", "val.jsonl"):
        p = DATA / f
        if not p.exists():
            continue
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            r["wav"] = str(Path(r["wav"]).with_name(new_wav(Path(r["wav"]).name)))
            if "speaker" in r:
                r["speaker"] = names.get(r["speaker"], r["speaker"])
            rows.append(json.dumps(r, ensure_ascii=False))
        p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"renamed {n} wavs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--voices-only", action="store_true")
    a = ap.parse_args()
    m = parse(a.pairs)
    if not a.data_only:
        rename_voices(m)
    if not a.voices_only:
        rename_data(m)


if __name__ == "__main__":
    main()
