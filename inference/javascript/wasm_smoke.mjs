// Check that the student ONNX graph runs on onnxruntime-web's WASM backend
// (same engine as in the browser) and measure RTF.
//   node wasm_smoke.mjs ../../onnx_out/s/model.int8.onnx [threads]
import fs from "node:fs";
import * as ort from "onnxruntime-web";

const path = process.argv[2];
const threads = Number(process.argv[3] ?? 1);
ort.env.wasm.numThreads = threads;

const model = fs.readFileSync(path);
const t0 = performance.now();
const session = await ort.InferenceSession.create(model, {
  executionProviders: ["wasm"],
  // fold DequantizeLinear of int8 weights into float weights at load (weight-only INT8 models)
  extra: { session: { disable_quant_qdq: "1" } },
});
const loadMs = performance.now() - t0;

const T = 60, sr = 24000, targetS = 5;
const ids = BigInt64Array.from({ length: T }, (_, i) => BigInt(5 + ((i * 37) % 140)));
const langs = new BigInt64Array(T);
const feeds = {
  input_ids: new ort.Tensor("int64", ids, [1, T]),
  lang_ids: new ort.Tensor("int64", langs, [1, T]),
  scales: new ort.Tensor("float32", Float32Array.from([0.667, (targetS * sr) / 256 / T]), [2]),
};
await session.run(feeds); // warm-up
const times = [];
let out;
for (let i = 0; i < 3; i++) {
  const t = performance.now();
  out = await session.run(feeds);
  times.push(performance.now() - t);
}
times.sort((a, b) => a - b);
const audio = out.audio.data;
const dur = audio.length / sr;
let finite = true;
for (const v of audio) if (!Number.isFinite(v)) { finite = false; break; }
console.log(JSON.stringify({
  model: path, backend: "wasm", threads, load_ms: Math.round(loadMs),
  audio_s: +dur.toFixed(2), latency_s: +(times[1] / 1000).toFixed(3), rtf: +(times[1] / 1000 / dur).toFixed(4), finite,
}));
