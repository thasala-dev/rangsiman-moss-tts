# Voice design — เสียงของ Rangsiman MOSS TTS

วันที่ 2026-12-11 · ไม่มีเสียงคนจริงเกี่ยวข้อง (สังเคราะห์ทั้งหมด, Apache-2.0 ทั้ง chain)

## Pipeline

1. **ออกแบบเสียง** — MOSS-VoiceGenerator (1.7B, Apache-2.0) สร้างคลิปภาษาอังกฤษจากคำบรรยาย ([configs/voice_candidates.json](../configs/voice_candidates.json)) → `voices/candidates/<voice>_s<seed>.wav` (6 แบบ × 2 seed) — [scripts/design_voices.py](../scripts/design_voices.py)
2. **Clone ข้ามภาษา** — MOSS-TTS-Local-Transformer-v1.5 (4B) ใช้คลิปนั้นเป็น reference พูด 11 ประโยคทดสอบ th/en/ar/mix → `voices/clones/<voice>/` — [scripts/clone_voices.py](../scripts/clone_voices.py)
3. **ให้คะแนน** — Whisper large-v3-turbo CER (ตัวเลขถูก verbalize ทั้งสองฝั่งด้วย frontend ของเรา) + ECAPA speaker similarity (speechbrain, Apache-2.0) ต่อ reference — [scripts/score_voices.py](../scripts/score_voices.py)

ทุกคลิปภาษาอังกฤษของ VoiceGenerator ถูก Whisper ถอดได้ 100% (CER 0.000 ทั้ง 12 คลิป)

## ผล (1 sample ต่อประโยค ไม่คัด — ตัวเลขจริงตอนสร้าง data จะดีกว่านี้เพราะมี rejection sampling)

| voice | Thai CER mean / median | EN | AR | speaker sim mean / min |
|---|---|---|---|---|
| **m_warm_s11** (ชาย อบอุ่น ~30 ปี) | **0.159 / 0.168** (รอบ 2: **0.097 / 0.072**) | 0.000 | 0.011 | 0.68 / 0.55 |
| f_bright_s11 (หญิง สดใส) | 0.280 / 0.200 | 0.000 | 0.021 | 0.61 / 0.45 |
| m_young_s22 | 0.256 / 0.206 | 0.175 | 0.021 | 0.56 / 0.37 |
| m_warm_s22 | 0.246 / 0.266 | 0.000 | 0.000 | 0.69 / 0.49 |
| f_soft_s22 (หญิง นุ่ม) | 0.264 / 0.282 | 0.000 | 0.000 | **0.74 / 0.64** |
| อื่นๆ (7 คลิป) | median 0.24–0.38 | | | |

รอบ 2 = ประโยคเดิมแต่ส่ง **ข้อความที่ normalize แล้ว** (ตัวเลขเป็นคำ) แบบเดียวกับตอนสร้าง data

mix CER ≈ 0.36 ทุกเสียง: Whisper (บังคับภาษาไทย) เขียน "Tawhid / التوحيد" เป็นอักษรไทย → เป็นข้อจำกัดของการวัด ไม่ใช่ของเสียง

## ข้อค้นพบ

- **ภาษาไทยจาก reference ภาษาอังกฤษติดสำเนียงได้** (เช่น "วันนี้เราจะมาคุย" → ถอดได้ "วันิราจมักวิ") — ขึ้นกับเสียง: m_warm_s11 ติดน้อยที่สุด
- **ลองใช้คลิปไทยที่ดีที่สุดของเสียงเดียวกันเป็น reference (2-stage) — ไม่ช่วย**: Thai CER ไม่ดีขึ้น (m_warm 0.097 → 0.179) และเสียง drift ออกจากต้นแบบ (sim เทียบต้นแบบ 0.64 → 0.57) → ใช้ reference ภาษาอังกฤษต้นฉบับ
- Runaway generation (เสียงยาว 82 s) เกิดเป็นครั้งคราว → gen_dataset จำกัด `max_new_tokens` ตามความยาวข้อความ + กรอง chars/sec
- CER ต้อง verbalize ตัวเลขทั้งสองฝั่ง (Whisper เขียน "1,299") — แก้แล้วใน `asr_eval.norm(s, lang)` ไม่งั้นประโยคตัวเลขจะถูกคัดทิ้งหมด
- Code-switch: ต้องมีเกณฑ์คัดแยก (Whisper ถอดคำต่างภาษาเป็นอักษรไทย) — TODO ใน gen_dataset

## ข้อจำกัดทางเทคนิคที่เจอ (Apple Silicon)

- MOSS audio codec บน MPS ให้ผลผิด → codec รันบน CPU เสมอ
- VoiceGenerator.generate บน MPS ชน PyTorch assert (`index_fill` บน tensor ว่าง) → รันบน CPU fp32 (เร็วกว่า real-time อยู่แล้ว)
- torchaudio 2.9 ต้องใช้ torchcodec สำหรับ `torchaudio.load` → shim ด้วย soundfile ([scripts/_audio_compat.py](../scripts/_audio_compat.py))

## การเลือก (ตัดสินแล้ว 2026-12-11)

เจ้าของโปรเจกต์เลือก f_soft_s22 ก่อน แล้วขอให้ model มี **หลายเสียง** → model เดียว 6 preset voices (เลือกด้วย `speaker_id`; ไม่มี reference encoder จึง clone เสียงอื่นไม่ได้) — อนุมัติหลังฟังตัวอย่าง `voices/samples/`

| speaker_id | name · style | candidate | Thai CER median | เหตุผล |
|---|---|---|---|---|
| 0 | **rin** (ริน) · f_soft | f_soft_s22 | 0.28 | เจ้าของเลือก; เอกลักษณ์คงที่สุด |
| 1 | **mint** (มินต์) · f_bright | f_bright_s11 | 0.20 | ต่างจาก f_soft (sim 0.35) |
| 2 | **kanya** (กัญญา) · f_mature | f_mature_s22 | 0.23 | ออกแบบเพิ่ม; ต่างจาก f_soft/f_bright (0.46/0.31) |
| 3 | **kawin** (กวิน) · m_warm | m_warm_s11 | 0.07 | ไทยชัดที่สุด |
| 4 | **korn** (กร) · m_young | m_young_s22 | 0.21 | ต่างจากเสียงชายอื่น (≤0.30) |
| 5 | **phupha** (ภูผา) · m_news | m_news_s11 | 0.26 | ต่างจากเสียงชายอื่น (≤0.21) |

เกณฑ์: Thai CER median ≤ ~0.3 และ similarity ของ centroid ระหว่างเสียง ≤ ~0.5 (f_young ไทยดีแต่ใกล้ f_soft 0.56–0.62 จึงไม่เลือก)

- ชื่อเสียงเป็นชื่อคน (เจ้าของขอ 2026-12-11; ชุดแรก malee/ploy/ratree/krit/ton/somchai ถูกเปลี่ยนเพราะชนกับ Rangsiman TTS; fah/dao/tawan/nont เจ้าของไม่เอา → mint/kawin/korn; ชื่อเลือกโดย assistant เปลี่ยนได้ด้วย `scripts/rename_voices.py`) — ใช้ชื่อ ASCII เป็น id ใน API/ONNX metadata, ชื่อไทยสำหรับแสดงผล; style id เดิมเก็บใน `voices.json` (`style`)
- ไฟล์: `voices/selected/<name>.wav` + `voices/selected/voices.json` (ลำดับ speaker_id ทางการ; train.py ใช้ลำดับนี้)
- data: แต่ละประโยคถูกแบ่งให้ 1 เสียง (crc32 ของ id) → เวลา teacher เท่ากับเสียงเดียว; ~1/6 ของ data ต่อเสียง
- ขนาด model: +1.7M params, size s INT8 27.1 → 28.8 MB (8 speakers)
