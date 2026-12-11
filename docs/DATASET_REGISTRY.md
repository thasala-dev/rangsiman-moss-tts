# Dataset & Component Registry

License ด้านล่างมาจาก Hugging Face metadata ณ 2026-12-10 — **ต้องยืนยันกับ license ต้นฉบับ (paper/เว็บผู้สร้าง) ก่อนใช้ train model ที่จะ release**
คอลัมน์ `hours / speakers / sr` เติมเมื่อดาวน์โหลดและตรวจจริงแล้ว

สถานะ: ✅ ใช้ใน release ได้ (ถ้ายืนยันแล้ว) · ⚠️ ใช้ภายใน/ต้องตรวจทางกฎหมาย · ❌ ห้ามใช้ใน commercial release

## Thai

| Dataset | Source | License (HF) | Type | Commercial | Status | hours / speakers / sr |
|---|---|---|---|---|---|---|
| Common Voice (th) | Mozilla (ตอนนี้แจกผ่าน Mozilla Data Collective — ตรวจช่องทาง) | CC0-1.0 | crowd ASR | ใช่ | ✅ | TBD |
| Gowajee | `SEACrowd/gowajee` | MIT | ASR | ใช่ | ✅ ตรวจต้นฉบับ | TBD |
| FLEURS (th) | `google/fleurs` | CC-BY-4.0 | read speech | ใช่ (attribution) | ✅ | TBD |
| Porjai central | `CMKL/Porjai-Thai-voice-dataset-central` | CC-BY-SA-4.0 | ASR | ใช่ แต่ ShareAlike | ⚠️ | TBD |
| Porjai korat | `CMKL/Porjai-Thai-voice-dataset-korat` | CC-BY-SA-4.0 | ASR (dialect) | ShareAlike | ⚠️ | TBD |
| Thai Elderly Speech | `SEACrowd/thai_elderly_speech` | CC-BY-SA-4.0 | ASR | ShareAlike | ⚠️ | TBD |
| Porjai pattani / khummuang | `CMKL/...` | CC-BY-NC-SA-4.0 | ASR | ไม่ | ❌ | — |
| TSync1/2 | NECTEC (`wannaphong/tsync1-2-yourtts`) | CC-BY-NC-SA-3.0 | TTS | ไม่ | ❌ | — |
| `doyze/thai-tts-dataset`, `hotdogs/thai-speech-20k`, อื่น ๆ ที่ไม่ระบุที่มา | HF community | other / ไม่ระบุ / ไม่ชัด | — | ไม่ทราบ | ❌ จนกว่าจะพิสูจน์ที่มา | — |
| **Own voice talent recording** | เราอัดเอง | สัญญาเฉพาะ | studio TTS | ใช่ (ตามสัญญา) | ✅ เป้าหมายหลัก | 10–20 h / 1 / 48 kHz |

## English

| Dataset | Source | License (HF) | Commercial | Status |
|---|---|---|---|---|
| LJSpeech | `keithito/lj_speech` | Public domain (Unlicense) | ใช่ | ✅ |
| LibriTTS-R | `mythicinfinity/libritts_r` | CC-BY-4.0 | ใช่ (attribution) | ✅ |
| Teacher-generated EN (voice = talent ของเรา) | MOSS-TTS-Nano (Apache-2.0) | Apache-2.0 + สัญญา talent | ใช่ | ✅ |

## Arabic

| Dataset | Source | License (HF) | Commercial | Status |
|---|---|---|---|---|
| ClArTTS | `MBZUAI/ClArTTS` | CC-BY-4.0 | ใช่ (attribution) | ✅ ตรวจต้นฉบับ |
| Arabic Speech Corpus | `halabi2016/arabic_speech_corpus` | CC-BY-4.0 | ใช่ | ✅ ตรวจต้นฉบับ |
| Common Voice (ar) | Mozilla | CC0-1.0 | ใช่ | ✅ |
| Teacher-generated AR (voice = talent ของเรา) | MOSS-TTS-Nano | Apache-2.0 + สัญญา talent | ใช่ | ✅ |

## Model components

| Component | License | Status |
|---|---|---|
| MOSS-TTS-v1.5 (8B) / Local-Transformer-v1.5 (4B) | Apache-2.0 | ✅ **teacher หลัก (th/en/ar)**, ไม่ bundle |
| MOSS-Audio-Tokenizer-v2 | Apache-2.0 | ✅ ใช้กับ teacher เท่านั้น |
| MOSS-VoiceGenerator (1.7B) | Apache-2.0 | ✅ ใช้ออกแบบเสียงสังเคราะห์ของ model (ไม่ใช่เสียงคนจริง) |
| MOSS-TTS-Nano / -100M-ONNX | Apache-2.0 | ⚠️ ไม่รองรับไทย, ใช้เป็น baseline เท่านั้น |
| MOSS-Audio-Tokenizer-Nano (+ONNX) | Apache-2.0 | ✅ (bundle เฉพาะ decoder ถ้าใช้ Option A) |
| Built-in voice preset `Junhao` | ไม่ทราบที่มา | ❌ ห้ามใช้เป็นเสียง release |
| Whisper large-v3-turbo (eval only) | MIT | ✅ ไม่ bundle |

## Metadata schema ต่อ dataset (เก็บเป็น `data/<name>/META.json`)

```json
{"name": "", "source": "", "license": "", "license_url": "", "verified_by": "", "verified_on": "",
 "language": "th|en|ar|mix", "speakers": 0, "hours": 0.0, "sampling_rate": 0,
 "commercial_permission": true, "share_alike": false, "split": "train|val|test", "notes": ""}
```
