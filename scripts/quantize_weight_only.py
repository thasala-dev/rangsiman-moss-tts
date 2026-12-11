"""Weight-only INT8: store Conv/ConvTranspose/MatMul weights as int8 + per-
output-channel scale behind DequantizeLinear; activations stay float.

Small download (like INT8) but compute stays float, which is the fast path on
ORT Web WASM (ConvInteger is slow there). ORT folds the DequantizeLinear of
constant weights at session start when 'session.disable_quant_qdq' = '1'.

    .venv/bin/python scripts/quantize_weight_only.py onnx_out/s/model.onnx onnx_out/s/model.w8.onnx
"""
from __future__ import annotations

import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

TARGET_OPS = {"Conv": 0, "ConvTranspose": 1, "MatMul": None}  # value = output-channel axis of weight


def main(src: str, dst: str, min_elems: int = 4096) -> None:
    m = onnx.load(src)
    inits = {i.name: i for i in m.graph.initializer}
    consumers: dict[str, int] = {}
    for n in m.graph.node:
        for i in n.input:
            consumers[i] = consumers.get(i, 0) + 1
    new_nodes, replaced = [], 0
    for n in m.graph.node:
        if n.op_type in TARGET_OPS and len(n.input) > 1 and n.input[1] in inits:
            wname = n.input[1]
            w = numpy_helper.to_array(inits[wname]).astype(np.float32)
            if w.size >= min_elems and consumers.get(wname, 0) == 1:
                axis = TARGET_OPS[n.op_type]
                if axis is None:          # MatMul weight [K, N]: per-column
                    axis = w.ndim - 1
                red = tuple(a for a in range(w.ndim) if a != axis)
                scale = (np.abs(w).max(axis=red) / 127.0).astype(np.float32)
                scale[scale == 0] = 1e-8
                shape = [1] * w.ndim
                shape[axis] = -1
                q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
                m.graph.initializer.remove(inits[wname])
                m.graph.initializer.extend([numpy_helper.from_array(q, wname + "_q"),
                                            numpy_helper.from_array(scale, wname + "_scale")])
                new_nodes.append(helper.make_node("DequantizeLinear", [wname + "_q", wname + "_scale"],
                                                  [wname], axis=axis, name=wname + "_dq"))
                replaced += 1
        new_nodes.append(n)
    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    if m.opset_import[0].version < 13:
        m.opset_import[0].version = 13
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"quantized {replaced} weights -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
