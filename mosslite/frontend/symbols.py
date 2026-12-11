"""Symbol inventory shared by the Python reference frontend, the model and the
JS/mobile runtimes (exported to assets/frontend/symbols.json).

Model input is graphemes + a per-symbol language id. There are no speaker ids.
Changing this table invalidates trained checkpoints: append only.
"""
from __future__ import annotations

import json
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

SYMBOLS: list[str] = [PAD, BOS, EOS, SPACE, WB] + PUNCT + THAI + LATIN + ARABIC
assert len(SYMBOLS) == len(set(SYMBOLS)), "duplicate symbols"
SYM2ID = {s: i for i, s in enumerate(SYMBOLS)}
PAD_ID, BOS_ID, EOS_ID = SYM2ID[PAD], SYM2ID[BOS], SYM2ID[EOS]


def export_json(path: str | Path) -> None:
    Path(path).write_text(json.dumps(
        {"version": 1, "symbols": SYMBOLS, "langs": LANGS,
         "pad": PAD, "bos": BOS, "eos": EOS, "space": SPACE, "word_boundary": WB},
        ensure_ascii=False, indent=1))
