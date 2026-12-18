"""Build assets/frontend/th_lexicon.tsv: Thai word -> syllables in TLTK IPA (tone digits 1-5).

TLTK (BSD-3-Clause) pins old numpy/scikit-learn, so run this in its own venv, not the training venv:

    uv venv -p 3.11 /tmp/g2penv && uv pip install --python /tmp/g2penv/bin/python tltk "numpy<2" pandas requests gensim
    .venv/bin/python scripts/build_th_lexicon.py --words-only > /tmp/th_words.txt
    /tmp/g2penv/bin/python scripts/build_th_lexicon.py --g2p /tmp/th_words.txt

Words = PyThaiNLP word list (CC0) + every Thai word in data/text/corpus.jsonl (newmm segmentation).
Entries TLTK cannot convert, or whose output does not tokenize into the symbol table, are left out:
the frontend falls back to graphemes for them.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "frontend" / "th_lexicon.tsv"


def words_only() -> None:
    sys.path.insert(0, str(ROOT))
    import pythainlp.corpus as C
    from mosslite.frontend.frontend import _thai_words
    from mosslite.frontend.normalize import normalize
    words = {w for w in C.thai_words() if re.fullmatch("[ก-๙]+", w)}
    for line in open(ROOT / "data" / "text" / "corpus.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["lang"] != "th":
            continue
        for run in normalize(r["raw"], primary="th"):
            if run.lang == "th":
                words.update(w.strip() for w in _thai_words(run.text) if re.fullmatch("[ก-๙]+", w.strip()))
    print("\n".join(sorted(words)))


def _init():
    global tltk
    import tltk  # noqa: F401


def _g2p(w: str):
    try:
        return w, tltk.nlp.th2ipa(w).replace("<s/>", " ").strip()
    except Exception:  # noqa: BLE001  TLTK raises on some malformed spellings
        return w, None


def g2p(words_file: str) -> None:
    import multiprocessing as mp
    sys.path.insert(0, str(ROOT))
    from mosslite.frontend.symbols import ipa_to_phones
    words = [w for w in Path(words_file).read_text(encoding="utf-8").split("\n") if w]
    kept = dropped = 0
    with mp.Pool(initializer=_init) as pool, open(OUT, "w", encoding="utf-8") as f:
        for w, ipa in pool.imap(_g2p, words, chunksize=200):
            ipa = re.sub(r"[+\- ]+", ".", ipa or "").strip(".")
            if not ipa or ipa_to_phones(ipa) is None:
                dropped += 1
                continue
            f.write(f"{w}\t{ipa}\n")
            kept += 1
    print(f"{kept} entries -> {OUT} ({dropped} dropped)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--words-only", action="store_true")
    ap.add_argument("--g2p", metavar="WORDS_TXT")
    a = ap.parse_args()
    words_only() if a.words_only else g2p(a.g2p)
