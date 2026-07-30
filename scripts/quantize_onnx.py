#!/usr/bin/env python3
"""Quantize the self-contained ONNX graph produced by scripts/export_onnx.py.

Two modes, because they behave very differently on this architecture:

  --mode weight-only   Quantize WEIGHTS only; activations stay float32.
                       THE ONE THAT WORKS: cos 0.9999 short / 0.9993 at 1822 tokens.
                       Emits MatMulNBits, a `com.microsoft` operator — runs on
                       onnxruntime, but NOT on other ONNX runtimes or older ORT builds.

  --mode static        Quantize activations too, with scales calibrated in advance from
                       real corpus text. Standard ops only (portable), but on this model
                       it lands far below weight-only. Kept here so the result is
                       reproducible rather than folklore.

WHY ACTIVATION QUANTIZATION HURTS THIS ARCHITECTURE: EmbeddingGemma/Gemma3 carries large
activation outliers — the same reason Google states fp16 activations are unusable for it.
Any scheme mapping activations to 8 bits must either clip those outliers or let them
dominate the scale, and the error compounds with sequence length. Dynamic quantization
recomputes scales per run, so results even depend on batch composition.

Measured on the committed 6-prompt parity set, cos vs PyTorch (short ... 1822 tokens):

    fp32                                    1.0000 ... 1.0000
    weight-only                             0.9999 ... 0.9993
    dynamic, per-tensor                     0.9680 ... 0.8800
    dynamic, per-channel                    0.9554 ... 0.8621
    static, s8s8, uniform-length calib      0.6882 ... 0.4726
    static, u8s8, padded varied-length      0.8807 ... 0.4063

Calibration constraints, if you edit the static path:
  * The Percentile/Histogram collectors stack each tensor across runs with np.asarray, so
    every calibration sample MUST have the same tensor shape. Vary the true length and
    express it via attention_mask, padding all samples to PAD_TO.
  * The calibrator emits every intermediate tensor and accumulates them across ALL
    samples before building histograms, so peak memory is roughly
    (samples x per-sample activation bytes). At PAD_TO=768 that is ~1 GB per sample —
    32 samples will OOM a 32 GB machine. Raise --samples only with headroom to match.
"""
import argparse
import collections
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LANGS = ["en", "es", "fr", "de", "it", "nl", "pl", "code"]
DOC_PREFIX = "title: none | text: "      # real documents carry the task prefix

# weight-only
BITS, BLOCK = 8, 128
# static calibration
PAD_TO = 768
TRUE_LENS = [15, 24, 45, 64, 96, 135, 160, 192, 224, 256, 288, 320, 384, 448, 512, 576,
             640, 704, 768, 15, 45, 135, 256, 512, 768, 96, 320, 640, 24, 192, 448, 704]


def build_calibration_feeds(tokenizer_json: Path, corpus: Path, n: int):
    """n texts across the corpora, varied true lengths, all padded to PAD_TO.

    Padding (rather than ragged lengths) satisfies the collector's uniform-shape
    requirement while still letting the calibrator observe short sequences and padded
    positions — neither of which a fixed-length all-ones calibration set ever shows it.
    """
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_json))
    rng = random.Random(0)
    feeds = []
    for k, target in enumerate(TRUE_LENS[:n]):
        lang = LANGS[k % len(LANGS)]
        path = corpus / f"{lang}.txt"
        if not path.is_file():
            raise SystemExit(f"calibration corpus missing: {path}\n"
                             f"generate it with scripts/sample_corpus.py "
                             f"and scripts/sample_code_corpus.py, or pass --corpus")
        lines = []
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for i, line in enumerate(fh):
                if i >= 4000:
                    break
                if len(line.strip()) > 80:
                    lines.append(line.strip())
        text = DOC_PREFIX + " ".join(rng.sample(lines, min(40, len(lines))))
        ids = tok.encode(text).ids[:min(target, PAD_TO)]
        arr = np.zeros((1, PAD_TO), dtype=np.int64)          # pad id 0
        mask = np.zeros((1, PAD_TO), dtype=np.int64)
        arr[0, :len(ids)] = ids
        mask[0, :len(ids)] = 1
        feeds.append({"input_ids": arr, "attention_mask": mask})
    return feeds


def run_weight_only(fp32: Path, out: Path):
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        MatMulNBitsQuantizer, DefaultWeightOnlyQuantConfig)
    print(f"weight-only: bits={BITS} block_size={BLOCK} symmetric=True")
    model = onnx.load(str(fp32))
    cfg = DefaultWeightOnlyQuantConfig(block_size=BLOCK, is_symmetric=True, bits=BITS)
    q = MatMulNBitsQuantizer(model, algo_config=cfg)
    q.process()
    q.model.save_model_to_file(str(out), use_external_data_format=False)


def run_static(fp32: Path, out: Path, tokenizer_json: Path, corpus: Path,
               n_samples: int, activation_unsigned: bool, work: Path):
    from onnxruntime.quantization import (
        CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
        quantize_static, quant_pre_process)

    class Reader(CalibrationDataReader):
        def __init__(self, feeds):
            self.feeds, self.i = feeds, 0

        def get_next(self):
            if self.i >= len(self.feeds):
                return None
            f = self.feeds[self.i]
            self.i += 1
            if self.i == 1 or self.i % 8 == 0:
                print(f"    calibrating {self.i}/{len(self.feeds)}", flush=True)
            return f

        def rewind(self):
            self.i = 0

    print(f"building {n_samples} calibration samples (padded to {PAD_TO})")
    feeds = build_calibration_feeds(tokenizer_json, corpus, n_samples)
    print(f"  true lengths: {[int(f['attention_mask'].sum()) for f in feeds]}")

    pre = work / "_model_preprocessed.onnx"
    src = pre
    if not pre.is_file():
        print("pre-processing (shape inference) ...")
        t0 = time.time()
        try:
            quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=False)
            print(f"  ok ({time.time()-t0:.0f}s)")
        except Exception as e:
            print(f"  failed ({type(e).__name__}: {e}); using the raw model")
            src = fp32
    else:
        print(f"reusing cached {pre.name}")

    act = QuantType.QUInt8 if activation_unsigned else QuantType.QInt8
    # ORT guidance: on x86-64, SIGNED activations (s8s8) can lose accuracy; the
    # recommended pairing there is unsigned activations with signed weights (u8s8).
    print(f"quantize_static: QDQ, MatMul only, per-channel, Percentile(99.999), "
          f"{'u8s8' if activation_unsigned else 's8s8'}")
    t0 = time.time()
    quantize_static(
        str(src), str(out),
        calibration_data_reader=Reader(feeds),
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["MatMul"],
        per_channel=True,
        activation_type=act,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Percentile,
        extra_options={"CalibPercentile": 99.999, "CalibNumBins": 128,
                       "ActivationSymmetric": False, "WeightSymmetric": True},
    )
    print(f"  done ({time.time()-t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["weight-only", "static"], required=True)
    ap.add_argument("--fp32", type=Path, required=True,
                    help="model.onnx from scripts/export_onnx.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, default=ROOT / "data" / "corpus",
                    help="static: directory of <lang>.txt calibration text")
    ap.add_argument("--samples", type=int, default=12,
                    help="static: calibration samples (memory scales with this — see the "
                         "module docstring before raising it)")
    ap.add_argument("--signed-activations", action="store_true",
                    help="static: use s8s8 instead of the recommended u8s8")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"source: {args.fp32} ({args.fp32.stat().st_size/1e6:,.0f} MB)")

    if args.mode == "weight-only":
        run_weight_only(args.fp32, args.out)
    else:
        run_static(args.fp32, args.out, args.fp32.parent / "tokenizer.json",
                   args.corpus, args.samples, not args.signed_activations,
                   args.out.parent)

    import onnx
    print(f"\n{args.out.name}: {args.out.stat().st_size/1e6:,.0f} MB")
    m = onnx.load(str(args.out), load_external_data=False)
    print("op counts:", dict(collections.Counter(
        n.op_type for n in m.graph.node).most_common(6)))
    domains = dict(collections.Counter(n.domain or "ai.onnx" for n in m.graph.node))
    print("domains  :", domains)
    if "com.microsoft" in domains:
        print("  NOTE: com.microsoft ops present — onnxruntime only, not portable to "
              "other ONNX runtimes. Document this for users.")
    print("outputs  :", [o.name for o in m.graph.output])
    print(f"\nnext: scripts/measure_onnx_parity.py --onnx {args.out} "
          f"--tokenizer {args.fp32.parent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
