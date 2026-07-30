#!/usr/bin/env python3
"""Measure ONNX fidelity against the committed torch reference, in a CONSUMER-SHAPED env.

Deliberately imports only onnxruntime + tokenizers + numpy — no torch, no transformers,
no sentence-transformers, no optimum. If this passes, it passes in a deployment image that
installed nothing but `onnxruntime` and `tokenizers`. That is the whole point: the ONNX
builds exist for runtimes that have none of the training stack, so the check must not
quietly rely on it.

No torch is needed because the anchor is already committed: parity/torch_reference.json
holds the PyTorch model's embeddings for parity/prompts.txt. (See
scripts/measure_gguf_parity.py for how that file is produced.)

Checks per build:
  1. tokenizers-only tokenization reproduces the canonical token counts — proves
     tokenizer.json's <bos>/<eos> post-processor works without transformers, and that no
     embedded truncation limit is silently capping input.
  2. cos(ONNX output, torch reference) per sequence length.
  3. a padded batch does not change a row's embedding (i.e. the mask is honoured).
  4. peak RSS. ONNX file size is NOT the memory budget — peak is dominated by float32
     activations, which scale with sequence length and batch size.

Writes parity/onnx_parity.json, which scripts/validate_release.py holds to fixed floors.

  python scripts/measure_onnx_parity.py \
      --build fp32=/path/model.onnx --build int8=/path/model_int8.onnx \
      --tokenizer /path/to/onnx-repo --write
"""
import argparse
import collections
import datetime
import json
import resource
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PARITY = ROOT / "models" / "amaretto-embed-148m" / "parity"
ONNX_REPO_ID = "AmarettoLabs/amaretto-embed-148m-ONNX"
PAD_ID = 0
MAX_TOKENS = 2048


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def cos(a, b) -> float:
    return float(unit(a) @ unit(b))


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def resolve_tokenizer(arg) -> Path:
    if arg:
        p = Path(arg)
        f = p / "tokenizer.json" if p.is_dir() else p
        if not f.is_file():
            raise SystemExit(f"no tokenizer.json at {f}")
        return f
    from huggingface_hub import hf_hub_download
    print(f"  fetching tokenizer.json from {ONNX_REPO_ID}")
    return Path(hf_hub_download(ONNX_REPO_ID, "tokenizer.json"))


def encode_batch(tok, texts):
    # Truncation is configured on the tokenizer (see load_tokenizer), NOT by slicing
    # e.ids — slicing happens after post-processing and would drop the trailing <eos>
    # on any input at the limit, which is not what sentence-transformers does.
    ids = [tok.encode(t).ids for t in texts]
    n = max(len(x) for x in ids)
    input_ids = np.full((len(ids), n), PAD_ID, dtype=np.int64)
    mask = np.zeros((len(ids), n), dtype=np.int64)
    for i, row in enumerate(ids):
        input_ids[i, :len(row)] = row
        mask[i, :len(row)] = 1
    return input_ids, mask, [len(x) for x in ids]


def sha256_file(path: Path) -> str:
    """SHA-256 of the measured file, so the evidence provably describes specific bytes.

    Without this, onnx_parity.json records sizes and versions but nothing that ties the
    numbers to the binaries actually published — the gate could not tell stale evidence
    from current evidence if a rebuild changed the file but kept its size.
    """
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_graph(onnx_path: Path) -> dict:
    """Static graph metadata. Run in the PARENT process only.

    Parsing a multi-hundred-MB protobuf into Python costs hundreds of MB of RSS that a
    real consumer never pays, so keeping this out of the measuring process is what makes
    its peak_rss_mb representative of deployment.
    """
    import onnx
    m = onnx.load(str(onnx_path), load_external_data=False)
    domains = dict(collections.Counter(n.domain or "ai.onnx" for n in m.graph.node))
    return {
        "file": onnx_path.name,
        "size_bytes": onnx_path.stat().st_size,
        "size_mb": round(onnx_path.stat().st_size / 1e6),
        "sha256": sha256_file(onnx_path),
        "domains": domains,
        "portable": "com.microsoft" not in domains,
        "opset": {(o.domain or "ai.onnx"): o.version for o in m.opset_import},
    }


def measure(onnx_path: Path, tok, prompts, ref) -> dict:
    import onnxruntime as ort

    fails = []
    got_lens = [len(tok.encode(p).ids) for p in prompts]
    if got_lens != ref["token_lengths"]:
        fails.append(f"tokenizers-only lengths {got_lens} != canonical "
                     f"{ref['token_lengths']} — check tokenizer.json for an embedded "
                     f"truncation limit or a missing <eos> post-processor")

    before = peak_rss_mb()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    after_load = peak_rss_mb()
    outs = [o.name for o in sess.get_outputs()]
    if "sentence_embedding" not in outs:
        fails.append(f"expected an output named 'sentence_embedding', got {outs}")
        return {"failures": fails}

    def run(texts):
        ii, mm, lens = encode_batch(tok, texts)
        return sess.run(["sentence_embedding"],
                        {"input_ids": ii, "attention_mask": mm})[0], lens

    V, lens = run(prompts)
    per = []
    for i, L in enumerate(lens):
        per.append({"tokens": int(L), "cos": round(cos(V[i], ref["embeddings"][i]), 6)})

    solo = np.vstack([run([p])[0] for p in prompts])
    pad_worst = min(cos(solo[i], V[i]) for i in range(len(prompts)))

    return {
        "per_length": per,
        "mean": round(float(np.mean([e["cos"] for e in per])), 6),
        "padded_batch_worst": round(pad_worst, 6),
        "rss_after_load_mb": round(after_load),
        "peak_rss_mb": round(peak_rss_mb()),
        "failures": fails,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="append", default=[], metavar="LABEL=PATH",
                    help="repeatable, e.g. --build fp32=model.onnx --build int8=model_int8.onnx")
    ap.add_argument("--tokenizer", default=None,
                    help="dir (or file) with tokenizer.json; defaults to fetching it from "
                         f"{ONNX_REPO_ID}")
    ap.add_argument("--write", action="store_true",
                    help="write parity/onnx_parity.json (otherwise just print)")
    ap.add_argument("--_one", metavar="LABEL=PATH",
                    help=argparse.SUPPRESS)   # internal: measure ONE build, emit JSON
    args = ap.parse_args()
    if not args.build and not args._one:
        ap.error("at least one --build LABEL=PATH is required")

    import onnxruntime as ort
    from tokenizers import Tokenizer

    prompts = [l for l in (PARITY / "prompts.txt").read_text().splitlines() if l.strip()]
    ref = json.loads((PARITY / "torch_reference.json").read_text())
    if len(ref["embeddings"]) != len(prompts):
        raise SystemExit(f"torch_reference.json has {len(ref['embeddings'])} vectors but "
                         f"prompts.txt has {len(prompts)} prompts")
    print(f"onnxruntime {ort.__version__}")
    print(f"prompt set: {len(prompts)} texts, "
          f"{min(ref['token_lengths'])}..{max(ref['token_lengths'])} tokens")

    tok_file = resolve_tokenizer(args.tokenizer)
    tok = Tokenizer.from_file(str(tok_file))
    # Truncate the SEQUENCE, so the post-processor still appends <eos>. Slicing the
    # resulting ids instead would silently drop it at the limit.
    tok.enable_truncation(max_length=MAX_TOKENS)

    # Child mode: measure a single build and emit JSON. Each build MUST run in its own
    # process because ru_maxrss is a process-wide high-water mark — measuring two builds
    # in one process makes the second inherit the first's peak.
    if args._one:
        label, path = args._one.split("=", 1)
        r = measure(Path(path), tok, prompts, ref)
        print("---JSON---")
        print(json.dumps({label: r}))
        return 0

    import subprocess
    results, fails = {}, []
    for spec in args.build:
        if "=" not in spec:
            ap.error(f"--build expects LABEL=PATH, got {spec!r}")
        label, path = spec.split("=", 1)
        p = Path(path)
        if not p.is_file():
            raise SystemExit(f"missing ONNX file: {p}")
        print(f"\nmeasuring {label} ({p.name}) in a separate process ...")
        cmd = [sys.executable, str(Path(__file__).resolve()),
               "--_one", f"{label}={p}", "--tokenizer", str(tok_file)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or "---JSON---" not in proc.stdout:
            print(proc.stdout[-2000:])
            print(proc.stderr[-2000:])
            raise SystemExit(f"measuring {label} failed (exit {proc.returncode})")
        r = json.loads(proc.stdout.split("---JSON---", 1)[1])[label]
        for f in r.pop("failures"):
            fails.append(f"{label}: {f}")
        r.update(inspect_graph(p))          # metadata, priced outside the measured process
        results[label] = r
        print(f"  size {r['size_mb']} MB  portable={r['portable']}  "
              f"peak {r['peak_rss_mb']:,} MB  domains={r['domains']}")

    lengths = [e["tokens"] for e in next(iter(results.values()))["per_length"]]
    labels = list(results)
    print(f"\nFIDELITY  cos(torch reference, ONNX)")
    print(f"{'tokens':>7} | " + " | ".join(f"{l:>10}" for l in labels))
    print("-" * (9 + len(labels) * 13))
    for i, L in enumerate(lengths):
        print(f"{L:>7} | " + " | ".join(
            f"{results[l]['per_length'][i]['cos']:10.6f}" for l in labels))
    print("-" * (9 + len(labels) * 13))
    print(f"{'mean':>7} | " + " | ".join(f"{results[l]['mean']:10.6f}" for l in labels))
    print(f"{'pad':>7} | " + " | ".join(
        f"{results[l]['padded_batch_worst']:10.6f}" for l in labels))
    print(f"\n{'peak MB':>7} | " + " | ".join(f"{results[l]['peak_rss_mb']:10,}" for l in labels)
          + f"   (at {max(lengths)} tokens — activations dominate, not weights)")

    if fails:
        print("\nFAILED:")
        for f in fails:
            print(f"  - {f}")
        return 1

    if args.write:
        out = PARITY / "onnx_parity.json"
        out.write_text(json.dumps({
            "measured": datetime.date.today().isoformat(),
            "onnxruntime_version": ort.__version__,
            "metric": "cosine(torch safetensors embedding, ONNX sentence_embedding)",
            "reference": "parity/torch_reference.json",
            "encode": {"pooling": "in-graph mean", "normalize": "in-graph l2"},
            "token_lengths": [int(x) for x in lengths],
            "builds": results,
        }, indent=2, sort_keys=True) + "\n")
        print(f"\nwrote {out.relative_to(ROOT)}")
    else:
        print("\n(pass --write to update parity/onnx_parity.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
