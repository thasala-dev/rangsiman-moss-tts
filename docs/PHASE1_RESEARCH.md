# Phase 1 — Research Report: Rangsiman MOSS TTS

วันที่: 2026-12-10 · สถานะ: Phase 1 เสร็จ + baseline (Phase 2) รอบแรก
Upstream ที่ตรวจ: `OpenMOSS/MOSS-TTS-Nano` commit `dc75ef9` (2026-11-28)

---

> ## ⚠️ แก้ไข 2026-12-11: มี teacher ที่รองรับภาษาไทยในตระกูล MOSS-TTS
>
> รายงานฉบับแรกตรวจแค่ **MOSS-TTS-Nano** แต่ repo [`OpenMOSS/MOSS-TTS`](https://github.com/OpenMOSS/MOSS-TTS) (commit `6d24d68`) ประกาศว่า **MOSS-TTS-v1.5 (8B)** และ **MOSS-TTS-Local-Transformer-v1.5 (4B)** รองรับ 31 ภาษา **รวมภาษาไทย (`th`)** ทั้งสองตัวเป็น Apache-2.0
>
> **ผลวัดเบื้องต้น** (ผ่าน HF Space ทางการ `OpenMOSS-Team/MOSS-TTS-v1.5`, language tag = Thai, ไม่มี reference):
>
> | ประโยค | Nano | **v1.5 (8B)** |
> |---|---|---|
> | th_01 “สวัสดีครับ วันนี้เราจะมาทดสอบระบบสังเคราะห์เสียงภาษาไทย” | CER 0.622, ยาว 15.0 s | **CER 0.089**, ยาว 4.2 s |
>
> Whisper ถอดได้ “สวัสดีครับ วันนี้เราจะมาทดสอบระบบ**สังครอส**เสียงภาษาไทย” (ผิดคำเดียว) — **1 ตัวอย่างเท่านั้น** เพราะ ZeroGPU quota ฟรีหมด; การวัดเต็มชุดบนเครื่อง (Local-Transformer-v1.5 4B, `scripts/bench_teacher_v15.py`) รอดาวน์โหลด weights ~18 GB (เน็ต ~0.5 MB/s)
>
> **ผลต่อแผน (Option B ยังคงเดิม แต่แหล่งข้อมูลเปลี่ยน):**
> - Teacher: **ภาษาไทย/EN/AR → MOSS-TTS-v1.5 หรือ Local-Transformer-v1.5** (แทน Nano) — distill ได้ครบ 3 ภาษาตาม spec เดิม
> - เสียงของ model: ใช้ **MOSS-VoiceGenerator** (Apache-2.0, 1.7B, ออกแบบเสียงจากคำบรรยาย ไม่ต้องมีเสียงคนจริง) สร้าง reference voice สังเคราะห์ 1 เสียง → ใช้ v1.5 clone เสียงนั้นสร้าง data ทั้ง 3 ภาษา → **ไม่ต้องจ้าง voice talent** (ยังเป็นทางเลือกเพื่อยกคุณภาพ)
> - ป้องกัน error ของ teacher ไหลไปที่ student: generate หลาย candidate ต่อประโยค แล้วคัดด้วย ASR CER (rejection sampling)
> - ยังต้องยืนยัน: คุณภาพไทยบนชุดทดสอบเต็ม (ชื่อเฉพาะ ตัวเลข code-switch), ความเร็ว data-gen บน M4 Pro (อาจต้องใช้ GPU cloud)
>
> **วัดบนเครื่องครบชุดแล้ว (Local-Transformer-v1.5 4B, M4 Pro, ไม่มี reference, 1 sample/ประโยค ไม่คัด):**
>
> | ภาษา | Thai | EN | AR | mix |
> |---|---|---|---|---|
> | mean CER (Whisper) | **0.20** (th_01 0.00, th_03 0.13, th_02 ชื่อเฉพาะ 0.33, th_05 ตัวเลขดิบ 0.23) | 0.28 (en_01 0.00; en_02 แค่รูปแบบตัวเลข) | **0.02** | 0.36 |
>
> - ⚠️ **MOSS audio codec รันบน MPS ให้ผลผิด** (encode→decode บน MPS ถอดเป็นคำมั่ว, บน CPU ถูก) → ทุกสคริปต์บังคับ codec ไป CPU; model 4B อยู่บน MPS ได้
> - ความเร็ว generate บน M4 Pro: **RTF ≈ 2.4** (bf16, codec บน CPU) → data 30 h × 2 candidates ≈ 140 h เครื่อง → ควรใช้ GPU cloud หรือลด candidates/ชั่วโมงข้อมูล
> - ข้อสังเกต: ส่งข้อความที่ normalize แล้ว (ตัวเลขเป็นคำ) ให้ teacher เสมอ; ชื่อเฉพาะไทยยาวๆ ยังพลาด → rejection sampling จำเป็น
>
> ข้อความด้านล่างเป็นฉบับเดิม (อิง Nano) — ส่วนที่บอกว่า “ภาษาไทยต้องมาจากเสียงคนจริง” ถูกแทนที่ด้วยกล่องนี้

## 0. สรุปสำหรับผู้ตัดสินใจ (TL;DR) — ฉบับเดิม อิง MOSS-TTS-Nano

| ประเด็น | ผล |
|---|---|
| **Teacher รองรับภาษาไทยหรือไม่** | **ไม่รองรับ** — 20 ภาษาที่ประกาศไม่มี `th`; tokenizer ไม่มี Thai vocab (ตกไปเป็น UTF-8 bytes); วัดจริง **Thai CER ≈ 0.93** (ฟังไม่ออก) |
| English / Arabic | ดีมาก — CER ≈ 0.00 / 0.02 |
| ความเร็ว teacher (CPU 4 threads, M4 Pro) | RTF ≈ **0.15** (ผ่าน target อยู่แล้ว) |
| ขนาด teacher deployment | 673 MB (TTS) + 91 MB (codec enc+dec) ≈ **764 MB** |
| RAM teacher | ~1.5 GB หลัง load, ~1.9 GB ประโยคสั้น, 3.2 GB ที่ ~11 s audio, **16 GB** เมื่อวิ่งชน max 30 s |
| License chain | Model + codec + code = Apache-2.0; dependencies ที่ใช้ทั้งหมดเป็น permissive (MIT/BSD/Apache) |
| **ผลต่อแผน** | แผนเดิม “distill ทุกภาษาจาก teacher” **ใช้กับภาษาไทยไม่ได้** — ภาษาไทยต้องมาจาก **เสียงคนจริงที่มีสิทธิ์เชิงพาณิชย์** teacher ใช้ distill ได้เฉพาะ EN/AR |

**ข้อเสนอหลัก:** สร้าง student แบบ single-speaker โดย
1. อัด/จัดหา **Thai voice talent 1 คน (10–20 ชม.)** พร้อมสัญญาอนุญาตใช้ทำ TTS เชิงพาณิชย์ — นี่คือ “แหล่งความจริง” ของภาษาไทย และเป็นเสียงของ model
2. ใช้ teacher (offline เท่านั้น) **clone เสียงของ talent คนเดียวกัน** สร้างข้อมูล EN/AR → เสียงสามภาษาเป็นคนเดียวกัน, model ที่ปล่อยไม่มี cloning
3. Student = non-autoregressive (VITS-family) 24 kHz, ONNX graph เดียว → คาดขนาด 40–80 MB, RAM < 256 MB, RTF ≪ 0.5

รายละเอียดและทางเลือกอยู่ข้อ 6–7

---

## 1. สถาปัตยกรรม MOSS-TTS-Nano (จากไฟล์จริง)

ที่มา: `tts_browser_onnx_meta.json`, `config.json`, README

```
text ─► SentencePiece (16,384 vocab, byte-fallback)
     ─► Global AR Transformer  (12 layers, d=768, 12 heads, KV-cache)   ← "LLM"
     ─► Local depth decoder    (1 layer, d=768) สร้าง 16 RVQ codes / frame
     ─► MOSS-Audio-Tokenizer-Nano decoder (~20M params)
     ─► 48 kHz stereo waveform
```

- Frame rate **12.5 Hz**, RVQ **16 codebooks × 1024**, bitrate 0.125–2/4 kbps
- Prompt format: chat-style (`im_start`, `audio_start`, `audio_assistant_slot` …); voice = prompt audio codes (built-in presets เช่น `Junhao` หรือ reference audio)
- Sampling defaults: audio temp 0.8, top-p 0.95, top-k 25, repetition penalty 1.2
- ONNX แยก 5 graph: `prefill`, `decode_step`, `local_decoder`, `local_cached_step`, `local_fixed_sampled_frame` (opset 17) + external data

### ขนาดไฟล์

| Component | ไฟล์ | ขนาด |
|---|---|---|
| Global LM weights | `moss_tts_global_shared.data` | 440.8 MB |
| Local decoder weights | `moss_tts_local_shared.data` | 229.7 MB |
| Graphs + tokenizer + meta | `*.onnx`, `tokenizer.model` | ~2 MB |
| Codec decoder | `moss_audio_tokenizer_decode_*` | **44.9 MB** |
| Codec encoder (ใช้เฉพาะ cloning) | `moss_audio_tokenizer_encode*` | 45.3 MB |

ข้อสังเกตสำคัญ:
- ถ้าไม่มี voice cloning **ไม่ต้องใช้ codec encoder** (ประหยัด 45 MB) — แต่ preset voice ยังต้องใช้ prompt codes ที่เก็บไว้
- Codec decoder (45 MB FP32 → ~22 MB FP16) เป็นตัวที่ reuse ได้ ถ้าเลือก student แบบ codec-LM (Option A)

## 2. Text tokenizer กับภาษาไทย

ทดสอบ `tokenizer.model` (SentencePiece, 16,384 pieces):

| Input | chars | tokens | หมายเหตุ |
|---|---|---|---|
| สวัสดีครับ วันนี้เราจะมาทดสอบ… | 55 | 146 | แทบทั้งหมดเป็น `<0xE0><0xB8>…` (byte fallback) |
| السلام عليكم ورحمة الله وبركاته | 31 | 25 | มี Arabic pieces |
| Today we are going to talk about … | 57 | 16 | ปกติ |

Pieces ที่มีอักษรไทย: **5** (Arabic: 76) ⇒ teacher ไม่เคยถูก train ด้วยภาษาไทยในระดับมีนัยสำคัญ

## 3. Baseline: วัดจริง (Phase 2 รอบแรก)

สคริปต์: `scripts/bench_teacher.py`, `scripts/asr_eval.py` · ผลดิบ: `baseline/teacher_results.json` · WAV: `baseline/teacher_wavs/`
Setup: MacBook Pro M4 Pro (Mac16,8, 48 GB), onnxruntime 1.32 CPU, 4 threads, voice `Junhao`, sample_mode `fixed`, seed 1234
ASR: Whisper `large-v3-turbo` (int8), CER หลังตัดเว้นวรรค/เครื่องหมาย

| id | text (ย่อ) | audio s | RTF | CER | Whisper ได้ยิน |
|---|---|---|---|---|---|
| th_01 | สวัสดีครับ วันนี้เราจะมาทดสอบ… | 15.0 | 0.154 | 0.62 | สวัสดี ค่ะว่าเราจะนายเท่าขอได้… |
| th_02 | มหาวิทยาลัยวลัยลักษณ์ จังหวัดนครศรีธรรมราช | 10.6 | 0.153 | 1.30 | มันให้จ้าแล้วเรายิ่งดังเธอเธอ… |
| th_03 | เทศบาลเมืองท่าศาลา | 10.8 | 0.162 | 0.94 | ที่เธอแบบนี้ หวังต่อ ชัยล่าชัยล่า |
| th_04 | ปัญญาประดิษฐ์ หรือ Artificial Intelligence | 7.9 | 0.157 | 0.91 | …อาติฟิชิลเธอลิจัย |
| th_05 | ราคา 1,299 บาท วันที่ 10 ธันวาคม 2569 | **30.0 (max)** | 0.211 | 0.92 | (babble) |
| th_06 | วันนี้เราจะมาคุยเรื่อง Artificial Intelligence กันนะ | 5.6 | 0.152 | 0.86 | (babble) |
| en_01 | Today we are going to talk about AI. | 4.2 | 0.149 | **0.00** | ถูกต้อง |
| en_02 | The price is one thousand two hundred… | 4.8 | 0.148 | 0.57* | “1,299 baht on December 10th” |
| ar_01 | السلام عليكم ورحمة الله وبركاته | 2.6 | 0.153 | **0.00** | ถูกต้อง |
| ar_02 | اليوم سنتحدث عن الذكاء الاصطناعي… | 6.6 | 0.155 | **0.04** | ถูกต้อง |
| mix_01 | …Tawhid หรือ التوحيد กันนะ | **33.1 (max)** | 0.218 | 0.86 | (babble) |

\* en_02 ออกเสียงถูก; CER สูงเพราะ Whisper เขียนเป็นตัวเลข

สรุป baseline:
- **Thai: ใช้ไม่ได้** (CER เฉลี่ย 0.93, ความยาวเสียงผิดปกติ 3–7 เท่า, บางประโยควิ่งจนชน max frames)
- **EN/AR: คุณภาพดี** → ใช้เป็น teacher สำหรับสองภาษานี้ได้
- Latency ไม่ใช่ปัญหา; **ขนาด (764 MB) และ RAM (≥1.5 GB, โตตามความยาว) คือปัญหา**
- ยังไม่ได้วัด: MOS (ต้องใช้ผู้ฟัง), ONNX Runtime Web/WASM, มือถือ

## 4. License chain

| Component | License | สถานะ |
|---|---|---|
| MOSS-TTS-Nano (weights, HF) | Apache-2.0 | ✅ (HF metadata) |
| MOSS-TTS-Nano-100M-ONNX | Apache-2.0 | ✅ |
| MOSS-Audio-Tokenizer-Nano (+ONNX) | Apache-2.0 | ✅ |
| GitHub repo code (`LICENSE`) | Apache-2.0 | ✅ (มีไฟล์ LICENSE แล้ว; README ยังมีข้อความเก่า “not yet licensed” — ควรระบุ commit ที่อ้างอิงใน model card) |
| SentencePiece tokenizer model | มากับ repo (Apache-2.0) | ✅ |
| WeTextProcessing / pynini | Apache-2.0 | ✅ (ใช้ได้ แต่ไม่รองรับไทย) |
| onnxruntime | MIT | ✅ |
| onnx, sentencepiece, huggingface_hub, jiwer, tokenizers | Apache-2.0 | ✅ |
| torch / torchaudio / numpy / soundfile | BSD-3 (numpy: BSD+mixed permissive) | ✅ |
| faster-whisper / ctranslate2 (eval เท่านั้น ไม่ bundle) | MIT | ✅ |
| **Built-in voice preset `Junhao`** | **ไม่ทราบที่มา/ความยินยอมของเจ้าของเสียง** | ⚠️ ห้ามใช้เป็นเสียง production |
| Teacher-generated audio | Apache-2.0 ไม่จำกัด output แต่ “ตัวตนเสียง” ต้องมีสิทธิ์ | ⚠️ ใช้เสียง talent ที่เซ็นสัญญาแทน |

**ยังห้ามประกาศ “fully unrestricted commercial use”** จนกว่า dataset ทุกตัว + สัญญา voice talent จะผ่าน

## 5. Dataset candidates (จาก HF metadata — ต้องยืนยันกับต้นฉบับก่อนใช้)

ดูตารางเต็มใน [`DATASET_REGISTRY.md`](DATASET_REGISTRY.md) — สรุป:

- **Thai ที่ใช้เชิงพาณิชย์ได้ (ตาม metadata):** Common Voice th (CC0), Gowajee (MIT), Porjai-central / korat (CC-BY-SA-4.0 ⚠️ ShareAlike), Thai Elderly Speech (CC-BY-SA-4.0 ⚠️), FLEURS th (CC-BY-4.0)
  — ทั้งหมดเป็น **ASR data หลายผู้พูด คุณภาพเสียงไม่ถึงระดับ studio** เหมาะใช้ pre-train/alignment ไม่เหมาะเป็นเสียงสุดท้าย
- **Thai ห้ามใช้:** TSync1/2 (CC-BY-NC-SA), Porjai-pattani/khummuang (NC), dataset ที่ไม่ระบุ license
- **English:** LJSpeech (public domain), LibriTTS-R (CC-BY-4.0)
- **Arabic:** ClArTTS (CC-BY-4.0), Arabic Speech Corpus (CC-BY-4.0), Common Voice ar (CC0)

⇒ **ไม่มี Thai TTS dataset คุณภาพ studio + commercial license แบบสำเร็จรูป** จึงเสนออัดเสียงเอง

## 6. ทางเลือก Student architecture

### Option A — Codec-LM student (เหมือน teacher แต่เล็กลง)
Global AR 6–8 layers d=512 + local decoder + **reuse MOSS codec decoder**

| ส่วน | ประมาณ |
|---|---|
| Global AR ~25–30M (INT8) | ~30 MB |
| Embeddings/heads 16 codebooks (d=512) ~17M (INT8) | ~17 MB |
| Codec decoder (FP16) | ~22 MB |
| **รวม** | **~70–80 MB** |

+ lineage กับ MOSS ชัด, naturalness สูง, reuse runtime เดิมได้
− AR hallucination/babble (เห็นแล้วใน baseline), RAM โตตามความยาว, ต้องสอนภาษาไทยจาก 0 (tokenizer ต้องเพิ่ม Thai vocab), ต้องใช้ GPU มาก

### Option B — Non-autoregressive VITS-family student (**แนะนำ**)
Text/phoneme encoder + duration predictor + flow + HiFi-GAN-style decoder ใน ONNX graph เดียว, 24 kHz mono

| ส่วน | ประมาณ |
|---|---|
| Model 25–35M params FP16 | 50–70 MB |
| หรือ INT8 (เฉพาะ encoder/flow; decoder เก็บ FP16) | 30–45 MB |
| Thai G2P / lexicon + normalizer data | 2–5 MB |
| Arabic diacritizer (ถ้าใช้ phoneme input) | 5–15 MB |
| **รวม** | **~40–80 MB** |

+ RTF ≪ 0.1, RAM < 256 MB เป็นไปได้, ไม่มี babble/วิ่งไม่หยุด, รองรับ speed (duration scale) / pitch ได้ตรง ๆ, ONNX Runtime Web/Mobile ง่าย (graph เดียว, ไม่มี KV-cache loop)
− naturalness/prosody เพดานต่ำกว่า LLM-TTS เล็กน้อย, ต้องมี Thai G2P ที่ดี

**ข้อเสนอ:** เริ่ม Option B เป็นสายหลัก; Option A เก็บไว้เป็นแผนสำรองถ้า MOS ของ B ไม่ผ่าน

### “Distillation” ในบริบทนี้หมายถึงอะไร
- EN/AR: **sequence-level KD** — teacher สร้าง audio (clone เสียง talent) จากข้อความจำนวนมาก (เช่น 10–20 ชม./ภาษา) → student train บน audio นั้น
- Thai: teacher สอนไม่ได้ → train จากเสียง talent จริง + pre-train ด้วย ASR data (CC0/CC-BY)
- Code-switch: สร้างประโยคผสม (ไทย+EN/AR) จาก teacher ไม่ได้ (เพราะไทยเสีย) → ให้ talent อ่านประโยคผสมส่วนหนึ่ง (~1–2 ชม.) + data augmentation โดยต่อ segment

## 7. Pipeline ที่เสนอ

```
Raw text
  ↓ Normalizer (th: เลข/วันที่/พ.ศ./สกุลเงิน/ตัวย่อ, en, ar)   ← เขียนเอง (WeTextProcessing ไม่มีไทย)
  ↓ Script-based language segmentation (Thai/Latin/Arabic Unicode blocks)
  ↓ Pronunciation dictionary (override) → G2P ต่อภาษา
  ↓ phoneme IDs + language IDs (ต่อ token → code-switch ได้ใน request เดียว)
  ↓ Student ONNX (single graph) — inputs: ids, lang_ids, length_scale(speed), noise_scale, pitch_shift
  ↓ 24 kHz PCM  →  (optional) resample 48 kHz
```

API เป้าหมาย: `tts(text, language="th", speed=1.0, pitch=1.0)` — `language` เป็น default hint, segment ไหนเป็นอักษรอื่นจะถูกตรวจอัตโนมัติ

## 8. ความเสี่ยงหลัก

| ความเสี่ยง | ผลกระทบ | การลดความเสี่ยง |
|---|---|---|
| ไม่มี Thai voice data คุณภาพสูงเชิงพาณิชย์ | สูงสุด | อัดเสียง talent + สัญญาชัดเจน (สิทธิ์ train, แจกจ่าย model, ใช้เชิงพาณิชย์, ไม่จำกัดเวลา) |
| CC-BY-SA data → model ต้องเป็น ShareAlike หรือไม่ (ยังไม่ชัดทางกฎหมาย) | กลาง | ใช้เฉพาะ CC0/CC-BY/MIT ใน release model; SA ใช้แค่ทดลองภายใน |
| Thai G2P license / คุณภาพ (ชื่อเฉพาะ, คำยืม) | สูง | lexicon ของเราเอง + override dictionary; ตรวจ license ของ G2P ที่เลือก |
| Arabic ไม่มี diacritics | กลาง | ทดลอง grapheme input (ให้ model เรียนเองจาก KD data) vs diacritizer |
| INT8/INT4 ทำ decoder เสียงแตก | กลาง | quantize เฉพาะ encoder/flow; benchmark ภาษาไทยแยก |
| Compute | กลาง | Mac M4 Pro พอสำหรับ data gen (teacher RTF 0.15) แต่ training ควรใช้ GPU cloud (1× A100/4090, ประมาณ 2–5 วัน/run) |

## 9. ขั้นต่อไป (ต้องการการตัดสินใจจากเจ้าของโปรเจกต์)

1. **ยืนยันทิศทาง:** ยอมรับว่า Thai ต้องมาจากเสียงคนจริง (ไม่ใช่ distill จาก MOSS) และเลือก Option B เป็นสายหลัก
2. **Voice talent:** จัดหาผู้พูดไทย 1 คน + สัญญา (ร่าง script อ่าน ~10–20 ชม. ครอบคลุม ตัวเลข/ชื่อเฉพาะ/EN-in-TH/AR-in-TH ได้จากชุด benchmark)
3. **Compute:** GPU cloud สำหรับ training
4. งานที่ทำต่อได้ทันทีโดยไม่ต้องรอ: Thai text normalizer + language segmenter + benchmark set (ข้อ 24–25 ใน spec) และ teacher data-gen pipeline สำหรับ EN/AR

## Reproduce

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python sentencepiece "onnxruntime>=1.20" onnx numpy soundfile torch==2.7.0 torchaudio==2.7.0 huggingface_hub faster-whisper jiwer
git clone https://github.com/OpenMOSS/MOSS-TTS-Nano third_party/MOSS-TTS-Nano
.venv/bin/hf download OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX --local-dir models/MOSS-TTS-Nano-100M-ONNX
.venv/bin/hf download OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX --local-dir models/MOSS-Audio-Tokenizer-Nano-ONNX
.venv/bin/python scripts/bench_teacher.py --threads 4
.venv/bin/python scripts/asr_eval.py baseline/teacher_results.json
```
