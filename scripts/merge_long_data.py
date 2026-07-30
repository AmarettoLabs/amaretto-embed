#!/usr/bin/env python3
"""Merge long docs into the training set for the production run.

Builds a ~1.2M-line file that is ~20% long documents (256-512 tok) and ~80% the
existing short sentences/snippets — so the model learns long-form fidelity
without diluting short-text quality. Shuffled.

Output: train_v2.txt
"""
import argparse
import random
from pathlib import Path

ROOT = Path(__file__).parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--short", default=str(ROOT / "data/train_short.txt"))
    ap.add_argument("--long", default=str(ROOT / "data/long_docs.txt"))
    ap.add_argument("--total", type=int, default=1_200_000)
    ap.add_argument("--out", default=str(ROOT / "train_v2.txt"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    longs = [l for l in Path(args.long).read_text().splitlines() if l.strip()]
    shorts = [l for l in Path(args.short).read_text().splitlines() if l.strip()]
    n_short = max(args.total - len(longs), 0)
    shorts = rng.sample(shorts, min(n_short, len(shorts)))

    combined = longs + shorts
    rng.shuffle(combined)
    Path(args.out).write_text("\n".join(combined))
    pct = 100 * len(longs) / len(combined)
    print(f"wrote {len(combined):,} lines -> {args.out}")
    print(f"  long docs: {len(longs):,} ({pct:.1f}%)   short: {len(shorts):,}")


if __name__ == "__main__":
    main()
