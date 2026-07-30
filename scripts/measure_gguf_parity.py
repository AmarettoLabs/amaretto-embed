#!/usr/bin/env python3
"""Measure GGUF fidelity ANCHORED AT TORCH (not at the f16 GGUF).

Why anchored at torch: comparing quants against the f16 GGUF only proves the copies
agree with each other. If the conversion itself were subtly wrong, every quant would
faithfully agree with a wrong reference. Anchoring at the safetensors model closes
that chain back to the source of truth.

Outputs two committed evidence files:
  parity/torch_reference.json  torch embeddings for the fixed prompt set (Layer 2:
                               lets CI detect the published model silently changing)
  parity/gguf_parity.json      cos(torch, GGUF) per quant per length (Layer 1: the
                               numbers the published fidelity table must match)

llama.cpp usually lives on a different host than torch (e.g. an edge device), so the
GGUF side can be supplied as pre-computed llama-embedding JSON:

  # on the host with llama.cpp + the GGUF files (-c 2048 so long prompts aren't truncated):
  for M in f16 Q8_0 Q6_K Q5_K_M; do
    llama-embedding -m amaretto-embed-148m-$M.gguf -f prompts.txt \
      --pooling mean --embd-normalize 2 -c 2048 --embd-output-format json > gguf_$M.json
  done
  # then copy gguf_*.json to this machine and:
  measure_gguf_parity.py --gguf-embeddings DIR

Or, if llama.cpp is available locally, let this script run it:
  measure_gguf_parity.py --gguf-dir DIR --llama-bin /path/to/llama-embedding
"""
import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PARITY = ROOT / "models" / "amaretto-embed-148m" / "parity"
PROMPTS = PARITY / "prompts.txt"
QUANTS = ["f16", "Q8_0", "Q6_K", "Q5_K_M"]
DEFAULT_MODEL = "AmarettoLabs/amaretto-embed-148m"
CONTEXT = 2048          # the model's max sequence length; must cover the longest prompt


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def cos(a, b) -> float:
    return float(unit(a) @ unit(b))


def load_prompts() -> list:
    return [l for l in PROMPTS.read_text().splitlines() if l.strip()]


def torch_side(model_id: str, prompts: list):
    """Encode the prompt set with the torch/sentence-transformers model."""
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    lens = [len(tok(p)["input_ids"]) for p in prompts]
    model = SentenceTransformer(model_id)
    vecs = [unit(v) for v in model.encode(prompts, normalize_embeddings=True)]
    return lens, vecs


def gguf_from_json(folder: Path) -> dict:
    """Read pre-computed llama-embedding JSON outputs: gguf_<quant>.json."""
    out = {}
    for q in QUANTS:
        f = folder / f"gguf_{q}.json"
        if not f.is_file():
            print(f"  note: {f.name} absent, skipping {q}")
            continue
        out[q] = [unit(x["embedding"]) for x in json.loads(f.read_text())["data"]]
    return out


def gguf_from_llama(gguf_dir: Path, llama_bin: Path, prompts_file: Path) -> dict:
    """Run llama-embedding locally for each quant."""
    out = {}
    for q in QUANTS:
        model = gguf_dir / f"amaretto-embed-148m-{q}.gguf"
        if not model.is_file():
            print(f"  note: {model.name} absent, skipping {q}")
            continue
        res = subprocess.run(
            [str(llama_bin), "-m", str(model), "-f", str(prompts_file),
             "--pooling", "mean", "--embd-normalize", "2",
             # -c must cover the longest prompt, or llama.cpp silently truncates it
             # and the measurement quietly compares different inputs.
             "-c", str(CONTEXT),
             "--embd-output-format", "json"],
            capture_output=True, text=True, check=True)
        out[q] = [unit(x["embedding"]) for x in json.loads(res.stdout)["data"]]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="torch model: HF id or local sentence-transformers dir")
    ap.add_argument("--gguf-embeddings", type=Path,
                    help="folder of pre-computed gguf_<quant>.json files")
    ap.add_argument("--gguf-dir", type=Path, help="folder of .gguf files (needs --llama-bin)")
    ap.add_argument("--llama-bin", type=Path, help="path to llama-embedding")
    ap.add_argument("--llama-version", default="unknown",
                    help="llama.cpp version string, recorded in the output for provenance")
    ap.add_argument("--write", action="store_true",
                    help="write the evidence files (otherwise just print)")
    args = ap.parse_args()

    prompts = load_prompts()
    print(f"prompt set: {len(prompts)} texts from {PROMPTS.relative_to(ROOT)}")

    print(f"encoding with torch ({args.model}) ...")
    lens, T = torch_side(args.model, prompts)
    print(f"  token lengths: {lens}")

    if args.gguf_embeddings:
        G = gguf_from_json(args.gguf_embeddings)
    elif args.gguf_dir and args.llama_bin:
        G = gguf_from_llama(args.gguf_dir, args.llama_bin, PROMPTS)
    else:
        print("\nno GGUF side supplied — pass --gguf-embeddings DIR "
              "or --gguf-dir DIR --llama-bin PATH")
        return 2

    quants = [q for q in QUANTS if q in G]
    print(f"\nTORCH-ANCHORED FIDELITY  cos(torch safetensors, GGUF)")
    print(f"{'tokens':>7} | " + " | ".join(f"{q:>8}" for q in quants))
    print("-" * (9 + len(quants) * 11))
    table = {q: {"per_length": [], "mean": None} for q in quants}
    for i, L in enumerate(lens):
        cells = []
        for q in quants:
            c = round(cos(T[i], G[q][i]), 6)
            table[q]["per_length"].append({"tokens": int(L), "cos": c})
            cells.append(f"{c:8.4f}")
        print(f"{L:>7} | " + " | ".join(cells))
    print("-" * (9 + len(quants) * 11))
    for q in quants:
        table[q]["mean"] = round(
            float(np.mean([e["cos"] for e in table[q]["per_length"]])), 6)
    print(f"{'mean':>7} | " + " | ".join(f"{table[q]['mean']:8.4f}" for q in quants))

    if not args.write:
        print("\n(dry run — pass --write to update the evidence files)")
        return 0

    PARITY.mkdir(parents=True, exist_ok=True)
    stamp = datetime.date.today().isoformat()
    (PARITY / "gguf_parity.json").write_text(json.dumps({
        "measured": stamp,
        "torch_model": args.model,
        "llama_cpp_version": args.llama_version,
        "metric": "cosine(torch safetensors embedding, GGUF embedding)",
        "encode": {"pooling": "mean", "normalize": "l2"},
        "token_lengths": [int(x) for x in lens],
        "quants": table,
    }, indent=2, sort_keys=True) + "\n")
    (PARITY / "torch_reference.json").write_text(json.dumps({
        "measured": stamp,
        "model": args.model,
        "note": "reference embeddings for the committed prompt set; CI re-encodes the "
                "published model and asserts it still matches these (detects silent "
                "weight/tokenizer changes).",
        "dim": int(len(T[0])),
        "token_lengths": [int(x) for x in lens],
        "embeddings": [[round(float(x), 6) for x in v] for v in T],
    }, indent=2, sort_keys=True) + "\n")
    print(f"\nwrote {(PARITY / 'gguf_parity.json').relative_to(ROOT)}")
    print(f"wrote {(PARITY / 'torch_reference.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
