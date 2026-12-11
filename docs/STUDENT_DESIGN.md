# Student Design (Option B) — Rangsiman MOSS TTS

สถานะ 2026-12-11: โค้ด model, ONNX export, training loop และ frontend **ทำงานครบ end-to-end** (smoke-tested). ยังไม่ได้ train จริง เพราะยังไม่มี dataset

## 1. Architecture

```
text ──► TextFrontend (Python ref; JS/Kotlin/Swift port ภายหลัง)
         normalize (th/en/ar) → script segmentation → Thai word boundaries → graphemes
         output: input_ids[T] (158 symbols), lang_ids[T] (th=0, en=1, ar=2)  ← per token = code-switch ได้
   │
   ▼  ONNX graph เดียว: model.onnx  (inputs: input_ids, lang_ids, scales=[noise, length])
 TextEncoder  : symbol emb + language emb → 6-layer transformer (relative-position attention)
 Duration pred: conv ×2 → log-duration (ใช้คุม speed ได้ตรง ๆ: length_scale = 1/speed)
 Flow (reverse): 4 residual coupling layers (WaveNet)
 Decoder      : HiFi-GAN upsampler ×64 + iSTFT head (n_fft 16, hop 4) → 24 kHz
   │
   ▼
 audio [1, S] float32, 24 kHz mono
```

- **ไม่มี speaker embedding / reference encoder** → ไม่มีช่องทาง voice cloning ใน model ที่ release
- Posterior encoder ใช้เฉพาะตอน train (ถูกตัดออกตอน export)
- iSTFT ทำเป็น `ConvTranspose1d` ค่าคงที่ (ONNX opset 17 มี STFT แต่ไม่มี ISTFT); ตรวจแล้วตรงกับ `torch.istft` (max err 2e-6)
- Pitch control: ทำหลัง synthesis ใน runtime (pitch-shift DSP) — ไม่อยู่ใน graph
- Emotion: ไม่อยู่ใน v1 (single style)

## 2. ขนาดและความเร็ว (random weights, วัดจริง)

`scripts/export_onnx.py` + `scripts/bench_student.py` · CPU onnxruntime 1.32, MacBook Pro M4 Pro · ประโยค 60 graphemes → 5 s audio · RAM รวม overhead ของ Python+ORT (~100 MB)

| Size | Params (inference) | FP32 MB | FP16 MB | **INT8 MB** | INT8 RTF 1 thread | INT8 RTF 4 threads | INT8 peak RAM |
|---|---|---|---|---|---|---|---|
| xs | 8.7M | 35.2 | 17.9 | **11.5** | 0.035 | 0.013 | 156 MB |
| s | 21.6M | 86.8 | 43.8 | **27.1** | 0.072 | 0.023 | 308 MB |
| m | 27.4M | 110.1 | 55.5 | **36.3** | 0.113 | 0.035 | 368 MB |
| l | 38.4M | 154.2 | 77.5 | **47.4** | 0.116 | 0.036 | 367 MB |

ข้อสรุป:
- **ทุกขนาดผ่าน RTF ≤ 0.5 อย่างมาก** แม้ 1 thread (WASM/มือถือช้ากว่า M4 ราว 3–10 เท่า → ยังอยู่ในเป้า)
- บน CPU: **INT8 ดีที่สุดทั้งขนาดและความเร็ว**; FP16 ไม่เร็วขึ้นบน CPU และกิน RAM มากกว่า → FP16 สำหรับ WebGPU เท่านั้น
- ความเพี้ยนจาก quantization (random weights): FP16 SNR 64 dB, INT8 dynamic SNR 31 dB → **ต้องวัดซ้ำบน model ที่ train แล้ว** (CER + ฟัง) ถ้า INT8 เสียงแตก ให้เก็บ decoder เป็น FP16 แล้ว INT8 เฉพาะ encoder/flow
- Torch ↔ ONNX numerics: max abs err ~7e-8 ทุกขนาด

### 2.1 ONNX Runtime Web (WASM) — วัดใน Node ด้วย `onnxruntime-web` 1.22.0 (`inference/javascript/wasm_smoke.mjs`)

**ทุก op ของ graph รันบน WASM ได้** แต่ลำดับความเร็วต่างจาก native:

| Size s | ขนาด MB | native RTF (1 thr) | **WASM RTF (1 thr)** | WASM RTF (4 thr) |
|---|---|---|---|---|
| FP32 | 86.8 | 0.22 | 0.45 | — |
| FP16 | 43.8 | 0.22 | 0.46 | — |
| INT8 dynamic (ConvInteger) | 27.1 | **0.07** | 0.72 ❌ (ConvInteger ช้าบน WASM) | 0.40 |
| **INT8 weight-only (`model.w8.onnx`)** | **22.4** | — | **0.45** | **0.12** |

`model.w8.onnx` (`scripts/quantize_weight_only.py`): เก็บ weight เป็น int8 + per-channel scale หลัง `DequantizeLinear`; ตั้ง `session.disable_quant_qdq=1` ให้ ORT พับเป็น float ตอน load → **ดาวน์โหลดขนาด INT8, คำนวณความเร็ว FP32**. SNR เทียบ FP32 = 28 dB (random weights)

| Size (w8) | MB | WASM RTF 1 thread |
|---|---|---|
| xs | 9.3 | 0.21 |
| s | 22.4 | 0.45 |
| m | 28.3 | 0.77 |
| l | 39.4 | 0.79 |

**ข้อสรุปการ deploy:**
- Native (Python/Android/iOS/desktop): `model.int8.onnx` (dynamic) — เล็กและเร็วที่สุด
- Browser: `model.w8.onnx` + WASM multi-thread (ต้องตั้ง COOP/COEP headers ให้ cross-origin isolated) → size s RTF ≈ 0.12; ถ้า single-thread ควรใช้ s หรือเล็กกว่า (เครื่องช้ากว่า M4 จะเกิน 0.5 ได้ → ลด decoder `up_init_c` ได้เป็นทางเลือก)
- WebGPU: ยังไม่ได้ทดสอบ (ต้องใช้ browser จริง)
- Duration predictor ไวต่อ quantization (ความยาวเสียงเปลี่ยนเล็กน้อย) → ควรเก็บ `dp.*` เป็น float ตอน release

## 3. Complete package budget (ตาม spec ข้อ 10: นับทุกอย่าง)

| ไฟล์ | MB |
|---|---|
| `model.int8.onnx` (size s / l) | 27.1 / 47.4 |
| `symbols.json`, `abbreviations.json` | 0.01 |
| Thai word list สำหรับตัดคำใน JS (`words_th.txt`, CC0; gzip 0.31 MB) | 1.5 |
| config / tokenizer config | < 0.01 |
| **รวม (s / l)** | **~29 / ~49 MB** |

ไม่มี audio codec แยก (decoder อยู่ใน graph เดียว) → **ต่ำกว่าเป้า 50–80 MB และ hard limit 100 MB สบาย ๆ**; มีที่เหลือให้ขยายเป็นขนาด l หรือ FP16 decoder ถ้าคุณภาพต้องการ

## 4. Training

- `scripts/train.py`: VITS losses (mel L1 ×45, KL, duration MSE, adversarial MPD+MSD, feature matching), AdamW 2e-4, bucket sampler
- Smoke test (5 ประโยค, size xs, MPS, 60 steps): mel loss 100 → 38, KL 127 → 3.3 — pipeline ถูกต้อง
- Throughput บน M4 Pro MPS: ~0.6 s/step (batch 5, xs) → **train จริงควรใช้ GPU cloud** (VITS ปกติ 300k–500k steps; 1× A100/4090 ประมาณ 2–4 วันต่อ run)

## 5. Data plan (teacher = MOSS-TTS v1.5)

1. **Voice**: ใช้ MOSS-VoiceGenerator ออกแบบเสียง 1 เสียงจากคำบรรยาย (เช่น “ผู้หญิงไทยวัยทำงาน น้ำเสียงอบอุ่น ชัดเจน”) → reference clip สังเคราะห์ (ไม่ใช่เสียงคนจริง)
2. **Text**: corpus ประโยคที่มีสิทธิ์ใช้ (CC0 / แต่งเอง / สร้างด้วย LLM แล้วตรวจ) ต่อภาษา + ชุด code-switch + ตัวเลข/ชื่อเฉพาะ ตาม spec ข้อ 24–25
3. **Generate**: v1.5 clone เสียงข้อ 1, language tag ตามภาษา, 2–3 candidates/ประโยค
4. **Filter**: Whisper CER ≤ เกณฑ์ (เช่น 0.05), ความยาวสมเหตุสมผล (chars/sec), loudness/clipping → เก็บ candidate ที่ดีที่สุด
5. **Volume target**: ~15 ชม. th, ~8 ชม. en, ~8 ชม. ar, ~2 ชม. code-switch (ปรับตามผล)
6. Text normalization ของ training transcript ใช้ `TextFrontend` ตัวเดียวกับ runtime (ห้ามต่างกัน)

ความเร็ว data-gen ของ teacher บน M4 Pro: **รอวัด** (download v1.5 กำลังเสร็จ)

## 6. Open items

- วัด Thai quality ของ v1.5 บนเครื่อง (ชุด 11 ประโยค → ขยายเป็นชุดเต็ม spec)
- ทดสอบ ONNX Runtime Web (WASM + WebGPU) และ Android/iOS กับ graph นี้ (ops ที่ใช้: Conv, ConvTranspose, MatMul, ConvInteger, RandomNormalLike, CumSum ฯลฯ — ต้องยืนยันว่า ORT Web รองรับ ConvInteger; ถ้าไม่ ใช้ static QDQ quantization แทน)
- JS port ของ TextFrontend (normalizer + maximal-matching Thai word segmentation)
