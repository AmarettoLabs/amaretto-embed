#!/usr/bin/env python3
"""Export the model as a SELF-CONTAINED ONNX graph (token ids -> final embedding).

Target runtime: plain onnxruntime. No sentence-transformers, no optimum, no transformers
at inference time — the consumer tokenizes with `tokenizers` (reading tokenizer.json) and
feeds raw ids, so the graph must do everything else:

    input_ids[B,S] int64, attention_mask[B,S] int64
        -> transformer backbone                (exported by optimum)
        -> masked mean pooling                 }
        -> Dense 768 -> 3072 (2_Dense)         } appended here as ONNX nodes
        -> Dense 3072 -> 768 (3_Dense)         }
        -> L2 normalize                        }
        -> sentence_embedding[B,768] float32

WHY GRAPH SURGERY instead of tracing the whole pipeline in torch: transformers builds
attention masks through `functorch.vmap` (`_vmap_for_bhqkv`), which the TorchScript ONNX
exporter cannot trace — it fails with `RuntimeError: unordered_map::at`. Both
`sdpa_mask_recent_torch` and `sdpa_mask_older_torch` use vmap, so there is no non-vmap
fallback to switch to. optimum succeeds because its export patchers replace mask
construction. So: let optimum produce the backbone, then append the head as plain ONNX
ops rather than re-tracing anything.

The head uses only ops every onnxruntime build supports (Cast, Unsqueeze, Mul, ReduceSum,
Max, Div, MatMul, LpNormalization) — no custom or contrib operators.

Verify the result with scripts/measure_onnx_parity.py before publishing.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

# Files a `tokenizers`-only consumer needs. tokenizer.json carries the
# TemplateProcessing post-processor that appends <bos>/<eos>, so it is the one file that
# makes tokenization correct without transformers.
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "tokenizer.model"]
EPS = 1e-9


def sanitize_tokenizer(path: Path):
    """Strip any embedded truncation/padding from tokenizer.json.

    Training at a shorter max_seq_len can leave `truncation.max_length` inside
    tokenizer.json. `transformers` masks that because it re-applies its own limit from
    tokenizer_config.model_max_length, but the `tokenizers` library HONOURS the embedded
    value — so a tokenizers-only consumer would silently truncate every input while the
    model advertises its full context. Nothing errors; inputs just lose their tails.

    Padding is stripped for the same reason: length handling belongs to the caller, which
    knows its own batching strategy.
    """
    d = json.loads(path.read_text())
    before = d.get("truncation")
    d["truncation"] = None
    d["padding"] = None
    path.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
    print(f"    sanitized {path.name}: truncation {before} -> None, padding -> None")


def export_backbone(model_dir: Path, work: Path) -> Path:
    from sentence_transformers import SentenceTransformer
    out = work / "backbone"
    onnx_file = out / "onnx" / "model.onnx"
    if onnx_file.is_file():
        print(f"    reusing existing backbone export at {onnx_file}")
        return onnx_file
    print("    exporting backbone via optimum (the part that needs mask patching)")
    m = SentenceTransformer(str(model_dir), backend="onnx", model_kwargs={"export": True})
    m.save_pretrained(str(out))
    return onnx_file


def build_head(graph, dense_up_w: np.ndarray, dense_down_w: np.ndarray):
    """Append pooling + both Dense heads + L2 normalize to an existing graph.

    Consumes the graph's existing `last_hidden_state` output and `attention_mask` input,
    so there is no model merging and no duplicated inputs.
    """
    from onnx import TensorProto, helper, numpy_helper

    init, nodes = [], []

    def const(name, arr):
        init.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    ax1 = const("head/axis_1", np.array([1], dtype=np.int64))
    axneg1 = const("head/axis_neg1", np.array([-1], dtype=np.int64))
    eps = const("head/eps", np.array([EPS], dtype=np.float32))
    # torch Linear stores [out, in]; MatMul wants [in, out].
    w_up = const("head/W_up", dense_up_w.T.astype(np.float32))
    w_down = const("head/W_down", dense_down_w.T.astype(np.float32))

    nodes += [
        helper.make_node("Cast", ["attention_mask"], ["head/mask_f"],
                         to=TensorProto.FLOAT, name="head/Cast"),
        helper.make_node("Unsqueeze", ["head/mask_f", axneg1], ["head/mask_u"],
                         name="head/Unsqueeze"),
        helper.make_node("Mul", ["last_hidden_state", "head/mask_u"], ["head/masked"],
                         name="head/Mul"),
        helper.make_node("ReduceSum", ["head/masked", ax1], ["head/sum_h"],
                         keepdims=0, name="head/ReduceSum_h"),
        helper.make_node("ReduceSum", ["head/mask_u", ax1], ["head/sum_m"],
                         keepdims=0, name="head/ReduceSum_m"),
        # guard an all-zero mask so the graph yields zeros rather than NaN
        helper.make_node("Max", ["head/sum_m", eps], ["head/sum_m_safe"], name="head/Max"),
        helper.make_node("Div", ["head/sum_h", "head/sum_m_safe"], ["head/pooled"],
                         name="head/Div"),
        helper.make_node("MatMul", ["head/pooled", w_up], ["head/up"], name="head/MatMul_up"),
        helper.make_node("MatMul", ["head/up", w_down], ["head/down"], name="head/MatMul_down"),
        helper.make_node("LpNormalization", ["head/down"], ["sentence_embedding"],
                         p=2, axis=1, name="head/LpNormalization"),
    ]

    graph.initializer.extend(init)
    graph.node.extend(nodes)

    dim = int(dense_down_w.shape[0])
    out = helper.make_tensor_value_info(
        "sentence_embedding", TensorProto.FLOAT, ["batch_size", dim])
    del graph.output[:]                     # last_hidden_state becomes internal
    graph.output.extend([out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="local sentence-transformers model directory")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--work", default=None,
                    help="scratch dir for the backbone export (default: <out>/_work)")
    args = ap.parse_args()

    import onnx
    from sentence_transformers import SentenceTransformer

    model_dir = Path(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(args.work) if args.work else out / "_work"
    work.mkdir(parents=True, exist_ok=True)

    print("[1] backbone")
    backbone = export_backbone(model_dir, work)
    print(f"    {backbone.stat().st_size/1e6:,.0f} MB")

    print("[2] head weights from the sentence-transformers modules")
    st = SentenceTransformer(str(model_dir))
    pooling = st[1].get_config_dict()
    if pooling.get("pooling_mode") != "mean":
        raise SystemExit(f"expected mean pooling, got {pooling}")
    up, down = st[2].linear, st[3].linear
    for name, lin in (("2_Dense", up), ("3_Dense", down)):
        if lin.bias is not None:
            raise SystemExit(f"{name} has a bias; the head graph assumes bias=False")
        print(f"    {name}: {lin.in_features} -> {lin.out_features}, bias=False")

    print("[3] appending head nodes")
    model = onnx.load(str(backbone))
    build_head(model.graph,
               up.weight.detach().cpu().numpy(),
               down.weight.detach().cpu().numpy())
    onnx.checker.check_model(model)
    fp32 = out / "model.onnx"
    onnx.save(model, str(fp32))
    print(f"    {fp32.name}: {fp32.stat().st_size/1e6:,.0f} MB")
    print(f"    inputs : {[i.name for i in model.graph.input]}")
    print(f"    outputs: {[o.name for o in model.graph.output]}")

    print("[4] tokenizer files")
    for f in TOKENIZER_FILES:
        if (model_dir / f).is_file():
            shutil.copy2(model_dir / f, out / f)
            print(f"    copied {f}")
    sanitize_tokenizer(out / "tokenizer.json")

    print(f"\ndone -> {out}")
    print(f"next: scripts/quantize_onnx.py --mode weight-only "
          f"--fp32 {fp32} --out {out / 'model_int8.onnx'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
