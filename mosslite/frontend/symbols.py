"""Symbol inventory shared by the Python reference frontend, the model and the
JS/mobile runtimes (exported to assets/frontend/symbols.json).

Model input is graphemes (and, for Thai words in the lexicon, pronunciation phones) + a per-symbol language id.
Changing this table invalidates trained checkpoints: append only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

LANGS = ["th", "en", "ar"]
LANG2ID = {l: i for i, l in enumerate(LANGS)}

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
SPACE = " "          # phrase-level space (pause opportunity)
WB = "|"             # word boundary inside Thai runs (Thai has no spaces)
PUNCT = list(",.!?;:-\"'")

THAI = [chr(c) for c in range(0x0E01, 0x0E3B)] + [chr(c) for c in range(0x0E40, 0x0E4F)]
LATIN = [chr(c) for c in range(ord("a"), ord("z") + 1)]
ARABIC = ([chr(c) for c in range(0x0621, 0x063B)]
          + [chr(c) for c in range(0x0641, 0x0653)]
          + ["ٰ"])

# v2 (appended): Thai pronunciation tokens from the lexicon (TLTK IPA). A Thai word found in
# assets/frontend/th_lexicon.tsv is fed as phones; unknown words fall back to the graphemes above.
TH_CONS = ["p", "pʰ", "b", "t", "tʰ", "d", "k", "kʰ", "c", "cʰ", "ʔ", "m", "n", "ŋ", "r", "l", "j", "w",
           "s", "f", "h"]
TH_VOWELS = [v + l for v in ["a", "i", "u", "o", "e", "ɛ", "ɯ", "ɤ", "ᴐ"] for l in ("", "ː")]
TH_TONES = ["1", "2", "3", "4", "5"]   # TLTK: 1 mid, 2 low, 3 falling, 4 high, 5 rising
TH_PHONE_PREFIX = "/"                  # "/k", "/aː", "/1": never collides with graphemes
SYL = "/."                             # syllable boundary inside a Thai word
TH_PHONES = [TH_PHONE_PREFIX + p for p in TH_CONS + TH_VOWELS + TH_TONES] + [SYL]

SYMBOLS: list[str] = [PAD, BOS, EOS, SPACE, WB] + PUNCT + THAI + LATIN + ARABIC + TH_PHONES
assert len(SYMBOLS) == len(set(SYMBOLS)), "duplicate symbols"
SYM2ID = {s: i for i, s in enumerate(SYMBOLS)}
PAD_ID, BOS_ID, EOS_ID = SYM2ID[PAD], SYM2ID[BOS], SYM2ID[EOS]
N_SYMBOLS_V1 = 158  # graphemes only (v0.1 / v0.2 checkpoints)

_PHONE_RE = re.compile(r"[ptkc]ʰ|[aiuoeɛɯɤᴐ]ː?|[bdʔmnŋrljwsfh]|[ptkc]|[1-5]")


def ipa_to_phones(ipa: str) -> list[str] | None:
    """'sa2.wat2.diː1' -> ['/s','/a','/2','/.','/w',...]; None if anything is left unparsed."""
    out: list[str] = []
    for i, syl in enumerate(ipa.split(".")):
        toks = _PHONE_RE.findall(syl)
        if not toks or "".join(toks) != syl or not syl[-1].isdigit():
            return None
        if i:
            out.append(SYL)
        out.extend(TH_PHONE_PREFIX + t for t in toks)
    return out


def export_json(path: str | Path) -> None:
    Path(path).write_text(json.dumps(
        {"version": 2, "symbols": SYMBOLS, "langs": LANGS,
         "pad": PAD, "bos": BOS, "eos": EOS, "space": SPACE, "word_boundary": WB},
        ensure_ascii=False, indent=1))
