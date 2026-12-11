"""Build the text side of the distillation dataset.

Sources (all usable commercially):
  - Common Voice sentence-collector (CC0) for th / en / ar
  - Programmatic templates written for this project: Thai numbers/dates/currency,
    Thai + English/Arabic code-switching (project-owned, Apache-2.0)

Each output line keeps the raw text AND the frontend-normalized text. The
teacher must read the normalized text so that audio and the student's input
symbols agree (e.g. "1,299" is spoken exactly as our runtime will verbalize it).

    .venv/bin/python scripts/build_text_corpus.py --th 11000 --en 6000 --ar 6000 --mix 1500 --num 1500
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mosslite.frontend.normalize import normalize  # noqa: E402

RAW = ROOT / "data" / "text" / "raw"
OUT = ROOT / "data" / "text"

LIMITS = {"th": (12, 110), "en": (25, 160), "ar": (20, 140)}
SCRIPT = {"th": re.compile(r"[฀-๿]"), "ar": re.compile(r"[؀-ۿ]"), "en": re.compile(r"[A-Za-z]")}


def script_ratio(s: str, lang: str) -> float:
    letters = [c for c in s if c.isalpha()]
    return sum(1 for c in letters if SCRIPT[lang].match(c)) / max(len(letters), 1)


def load_profanity() -> set[str]:
    try:
        from pythainlp.corpus import thai_profanity  # type: ignore
        return set(thai_profanity())
    except Exception:
        p = Path(sys.prefix) / "lib"
        hits = list(p.glob("python3*/site-packages/pythainlp/corpus/profanity_th.txt"))
        return set(hits[0].read_text(encoding="utf-8").split()) if hits else set()


def clean_candidates(lang: str, profanity: set[str]) -> list[str]:
    lo, hi = LIMITS[lang]
    seen, out = set(), []
    for line in (RAW / f"cv_sentence_collector_{lang}.txt").read_text(encoding="utf-8").splitlines():
        s = unicodedata.normalize("NFC", line).strip()
        if not (lo <= len(s) <= hi) or s in seen:
            continue
        if script_ratio(s, lang) < 0.97:
            continue
        if re.search(r"[<>{}\[\]@#|_\\/=*~^]|https?:", s):
            continue
        if lang == "th" and any(w in s for w in profanity if len(w) > 2):
            continue
        seen.add(s)
        out.append(s)
    return out


def greedy_coverage(sents: list[str], n: int, seed: int) -> list[str]:
    """Pick n sentences, greedily favouring unseen character bigrams (rough
    phonetic coverage), with randomness so we don't over-pick long sentences."""
    rng = random.Random(seed)
    pool = sents[:]
    rng.shuffle(pool)
    pool = pool[: max(n * 4, n)]
    covered: Counter = Counter()
    chosen = []
    bigrams = [set(s[i:i + 2] for i in range(len(s) - 1)) for s in pool]
    alive = list(range(len(pool)))
    while alive and len(chosen) < n:
        sample = rng.sample(alive, min(200, len(alive)))
        best = max(sample, key=lambda i: sum(1.0 / (1 + covered[b]) for b in bigrams[i]) / (len(pool[i]) ** 0.5))
        chosen.append(pool[best])
        covered.update(bigrams[best])
        alive.remove(best)
    return chosen


# ----------------------------------------------------- project templates
TH_MONTHS = ["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน", "กรกฎาคม", "สิงหาคม",
             "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม"]
NUM_TEMPLATES = [
    "ราคา {money} บาท",
    "สินค้าชิ้นนี้ลดราคาเหลือ {money} บาท จากเดิม {money2} บาท",
    "วันที่ {d} {month} {be} เป็นวันสำคัญของเรา",
    "การประชุมจะเริ่มเวลา {hh}:{mm} น. ที่ห้อง {room}",
    "กรุณาติดต่อหมายเลข 0{p1}-{p2}-{p3} ในเวลาทำการ",
    "อุณหภูมิวันนี้อยู่ที่ {t} องศาเซลเซียส",
    "ยอดขายเพิ่มขึ้น {pct}% เมื่อเทียบกับปีที่แล้ว",
    "ระยะทางจากที่นี่ไปถึงสนามบินประมาณ {km} กม.",
    "บ้านเลขที่ {room}/{d} ถนนราชดำเนิน",
    "ประชากรของจังหวัดนี้มีประมาณ {big} คน",
    "พ.ศ. {be} ตรงกับ ค.ศ. {ce}",
    "นักเรียนชั้น ม.{grade} จำนวน {small} คน เข้าร่วมกิจกรรม",
    "รถไฟเที่ยวที่ {small} ออกเวลา {hh}.{mm} น.",
    "อัตราแลกเปลี่ยนวันนี้อยู่ที่ {rate} บาทต่อดอลลาร์",
]
CS_FRAMES = [
    "วันนี้เราจะมาคุยเรื่อง {X} กันนะ",
    "ถ้าพูดถึง {X} หลายคนอาจจะยังไม่เข้าใจ",
    "ขั้นตอนต่อไปคือการตั้งค่า {X} ให้ถูกต้อง",
    "ช่วยอธิบายคำว่า {X} ให้ฟังหน่อยได้ไหม",
    "ทีมของเรากำลังพัฒนาระบบ {X} อยู่ครับ",
    "คุณเคยใช้ {X} มาก่อนหรือเปล่า",
    "{X} คือหัวข้อที่น่าสนใจมากในปีนี้",
    "ผมอ่านบทความเกี่ยวกับ {X} เมื่อวานนี้",
    "อย่าลืมบันทึกไฟล์ก่อนปิด {X} นะคะ",
    "เราจะเริ่มเรียนเรื่อง {X} ในบทที่สาม",
]
EN_TERMS = ["Artificial Intelligence", "Machine Learning", "Deep Learning", "neural network", "cloud computing",
            "Python", "JavaScript", "database", "API", "GPU", "smartphone", "Bluetooth", "Wi-Fi", "password",
            "email", "website", "online meeting", "dashboard", "deadline", "feedback", "Microsoft Excel",
            "Google Maps", "YouTube", "Facebook", "LINE", "Zoom", "update", "download", "upload", "server",
            "software", "hardware", "startup", "marketing", "content creator", "streaming", "podcast",
            "cybersecurity", "blockchain", "data science", "user interface", "chatbot", "VTuber",
            "text to speech", "open source", "Hugging Face", "ONNX Runtime", "WebGPU", "Android", "iOS"]
AR_TERMS = ["التوحيد", "السلام عليكم", "الحمد لله", "إن شاء الله", "ما شاء الله", "بسم الله", "جزاك الله خيرا",
            "رمضان كريم", "عيد مبارك", "القرآن الكريم", "الصلاة", "الزكاة", "الحج", "السنة", "الإيمان",
            "الإحسان", "التقوى", "الصبر", "الشكر", "العلم", "الأخلاق", "الرحمة", "المسجد", "الدعاء"]
TRANSLIT = ["Tawhid", "Assalamualaikum", "Alhamdulillah", "Insya Allah", "Ramadan", "Hadith", "Sunnah",
            "Wudu", "Zakat", "Hajj", "Imam", "Halal"]


def templates_numbers(n: int, rng: random.Random) -> list[str]:
    out = []
    for _ in range(n):
        t = rng.choice(NUM_TEMPLATES)
        be = rng.randint(2480, 2575)
        out.append(t.format(
            money=f"{rng.choice([rng.randint(5, 999), rng.randint(1000, 99999)]):,}",
            money2=f"{rng.randint(1000, 150000):,}", d=rng.randint(1, 28), month=rng.choice(TH_MONTHS),
            be=be, ce=be - 543, hh=f"{rng.randint(6, 22):02d}", mm=rng.choice(["00", "15", "30", "45", "05", "50"]),
            room=rng.randint(100, 999), p1=rng.choice([2, 81, 89, 92, 63, 95]), p2=f"{rng.randint(100, 999)}",
            p3=f"{rng.randint(1000, 9999)}", t=rng.choice([f"{rng.randint(18, 40)}", f"{rng.randint(18, 40)}.{rng.randint(1, 9)}"]),
            pct=rng.randint(1, 95), km=rng.randint(2, 900), big=f"{rng.randint(10_000, 9_000_000):,}",
            grade=rng.randint(1, 6), small=rng.randint(2, 99), rate=f"{rng.randint(30, 38)}.{rng.randint(10, 99)}"))
    return out


def templates_codeswitch(n: int, rng: random.Random) -> list[str]:
    out = set()
    while len(out) < n:
        frame = rng.choice(CS_FRAMES)
        r = rng.random()
        x = rng.choice(EN_TERMS) if r < 0.55 else rng.choice(AR_TERMS) if r < 0.8 else \
            f"{rng.choice(TRANSLIT)} หรือ {rng.choice(AR_TERMS)}"
        out.add(frame.format(X=x))
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--th", type=int, default=11000)
    ap.add_argument("--en", type=int, default=6000)
    ap.add_argument("--ar", type=int, default=6000)
    ap.add_argument("--mix", type=int, default=1500)
    ap.add_argument("--num", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    prof = load_profanity()

    rows = []
    stats = {}
    for lang, n in (("th", args.th), ("en", args.en), ("ar", args.ar)):
        cands = clean_candidates(lang, prof)
        picked = greedy_coverage(cands, n, args.seed)
        stats[lang] = dict(source="Common Voice sentence-collector", license="CC0-1.0",
                           candidates_after_filter=len(cands), selected=len(picked))
        rows += [dict(lang=lang, category="cv", source="cv_sentence_collector", license="CC0-1.0", raw=s)
                 for s in picked]
    num = templates_numbers(args.num, rng)
    mix = templates_codeswitch(args.mix, rng)
    rows += [dict(lang="th", category="numbers", source="project_template", license="Apache-2.0", raw=s) for s in num]
    rows += [dict(lang="th", category="codeswitch", source="project_template", license="Apache-2.0", raw=s) for s in mix]
    stats["numbers"] = dict(source="project templates", license="Apache-2.0", selected=len(num))
    stats["codeswitch"] = dict(source="project templates", license="Apache-2.0", selected=len(mix))

    for i, r in enumerate(rows):
        runs = normalize(r["raw"], primary=r["lang"])
        r["id"] = f"{r['lang']}_{r['category']}_{i:06d}"
        r["teacher_text"] = re.sub(r"\s+", " ", "".join(x.text for x in runs)).strip()
        r["langs_present"] = sorted({x.lang for x in runs})

    # Hold out evaluation text that never enters training (spec §19: split train/val/test)
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["split"] = "test" if i % 100 == 0 else "val" if i % 100 == 1 else "train"

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "corpus.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chars = Counter()
    for r in rows:
        chars[r["lang"]] += len(r["teacher_text"])
    stats["total_rows"] = len(rows)
    stats["est_hours_at_14_chars_per_s"] = {k: round(v / 14 / 3600, 1) for k, v in chars.items()}
    stats["splits"] = dict(Counter(r["split"] for r in rows))
    (OUT / "corpus_manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
