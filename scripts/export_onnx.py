"""Export the student to ONNX (+ FP16 and INT8 variants) and check numerics.

    .venv/bin/python scripts/export_onnx.py --size s --out onnx_out/s            # random init (size/speed tests)
    .venv/bin/python scripts/export_onnx.py --ckpt runs/x/G_100000.pt --out release/onnx
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from configs.sizes import SIZES  # noqa: E402
from mosslite.model.vits import ModelConfig, OnnxWrapper, Synthesizer, count_params  # noqa: E402


def inline_identity_initializers(path: Path) -> None:
    """The exporter de-duplicates identical weights (e.g. zero-initialised flow
    convs) into Identity(initializer). Quantizers need real initializers."""
    m = onnx.load(str(path))
    inits = {i.name: i for i in m.graph.initializer}
    keep = []
    for n in m.graph.node:
        if n.op_type == "Identity" and n.input[0] in inits:
            t = onnx.TensorProto()
            t.CopyFrom(inits[n.input[0]])
            t.name = n.output[0]
            m.graph.initializer.append(t)
        else:
            keep.append(n)
    del m.graph.node[:]
    m.graph.node.extend(keep)
    onnx.save(m, str(path))


def export(model: Synthesizer, out_dir: Path, opset: int = 17) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.prepare_for_export()
    wrapper = OnnxWrapper(model).eval()
    ids = torch.randint(5, 150, (1, 40), dtype=torch.long)
    langs = torch.zeros_like(ids)
    scales = torch.tensor([0.0, 1.0], dtype=torch.float32)
    multi = model.cfg.n_speakers > 1
    args = (ids, langs, scales) + ((torch.tensor([model.cfg.n_speakers - 1], dtype=torch.long),) if multi else ())
    names = ["input_ids", "lang_ids", "scales"] + (["speaker_id"] if multi else [])
    fp32 = out_dir / "model.onnx"
    torch.onnx.export(wrapper, args, str(fp32), opset_version=opset,
                      input_names=names, output_names=["audio"],
                      dynamic_axes={"input_ids": {1: "T"}, "lang_ids": {1: "T"}, "audio": {1: "S"}},
                      do_constant_folding=True, dynamo=False)
    inline_identity_initializers(fp32)
    onnx.checker.check_model(str(fp32))

    # numerics: noise_scale=0 makes the graph deterministic
    with torch.no_grad():
        ref = wrapper(*args).numpy()
    sess = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    got = sess.run(None, {n: a.numpy() for n, a in zip(names, args)})[0]
    n = min(ref.shape[1], got.shape[1])
    err = float(np.abs(ref[:, :n] - got[:, :n]).max())

    # FP16 (for WebGPU / GPU EPs; keep IO float32 so runtimes don't change).
    # ORT's converter handles Cast nodes correctly (onnxconverter_common does not here).
    from onnxruntime.transformers.float16 import convert_float_to_float16
    m16 = convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True,
                                   op_block_list=["RandomNormalLike", "Range", "CumSum", "Cast",
                                                  "Exp", "Ceil", "ReduceSum", "Less", "Softmax"])
    onnx.save(m16, str(out_dir / "model.fp16.onnx"))

    # INT8 dynamic (weights int8, activations quantized on the fly). The model
    # is mostly Conv, so Conv must be included (-> ConvInteger) to save space.
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(fp32), str(out_dir / "model.int8.onnx"), weight_type=QuantType.QUInt8,
                     op_types_to_quantize=["MatMul", "Gemm", "Conv"])

    sizes = {p.name: round(p.stat().st_size / 1e6, 2) for p in sorted(out_dir.glob("*.onnx"))}
    info = dict(params_infer=count_params(model), max_abs_err_torch_vs_ort=err, sizes_mb=sizes,
                ref_samples=int(ref.shape[1]), ort_samples=int(got.shape[1]))
    (out_dir / "export_info.json").write_text(json.dumps(info, indent=2))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="s", choices=list(SIZES))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-speakers", type=int, default=1, help="random-init only (size/speed tests)")
    args = ap.parse_args()
    torch.manual_seed(0)
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu")
        model = Synthesizer(ModelConfig(**ck["config"]))
        model.load_state_dict(ck["model"])
    else:
        model = Synthesizer(ModelConfig(**SIZES[args.size], n_speakers=args.n_speakers,
                                        speakers=[f"spk{i}" for i in range(args.n_speakers)]))
    (Path(args.out)).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "speakers.json").write_text(json.dumps(
        {name: i for i, name in enumerate(model.cfg.speakers or ["default"])}, indent=2))
    print(json.dumps(export(model, Path(args.out)), indent=2))


if __name__ == "__main__":
    main()
