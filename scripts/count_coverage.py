#!/usr/bin/env python3
"""token coverage histogram and knee analysis.

Tokenizes each language sample with the vanilla SentencePiece model, builds
per-language token-ID frequency counts, then reports cumulative coverage vs
vocab size for language bundles (8, 8+Nordic, 8+Nordic+RO).

Outputs:
  data/token_counts.npz       per-language count vectors (vocab_size,)
  artifacts/phase1_coverage.txt  the report
"""
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm

ROOT = Path(__file__).parent.parent
CORPUS = ROOT / "data" / "corpus"
COUNTS_FILE = ROOT / "data" / "token_counts.npz"

CORE8 = ["en", "es", "pt", "fr", "de", "it", "nl", "pl"]
NORDIC = ["sv", "da", "no"]
BUNDLES = {
    "core8": CORE8,
    "core8+nordic": CORE8 + NORDIC,
    "core8+nordic+ro": CORE8 + NORDIC + ["ro"],
}
COVERAGE_LEVELS = [0.990, 0.995, 0.999, 0.9995, 0.9999]
VOCAB_GRID = [20_000, 30_000, 40_000, 50_000, 60_000, 80_000, 100_000]


def count_lang(sp: spm.SentencePieceProcessor, lang: str) -> np.ndarray:
    counts = np.zeros(sp.vocab_size(), dtype=np.int64)
    lines = (CORPUS / f"{lang}.txt").read_text().splitlines()
    B = 10_000
    for i in range(0, len(lines), B):
        for ids in sp.encode(lines[i:i + B]):
            np.add.at(counts, np.asarray(ids, dtype=np.int64), 1)
    return counts


def main() -> None:
    sp = spm.SentencePieceProcessor(
        model_file=str(ROOT / "artifacts/vanilla_tokenizer/tokenizer.model"))

    if COUNTS_FILE.exists():
        data = dict(np.load(COUNTS_FILE))
        print(f"loaded cached counts for {sorted(data)}")
    else:
        data = {}
    langs = sorted(set(l for b in BUNDLES.values() for l in b))
    for lang in langs:
        if lang not in data:
            print(f"tokenizing {lang}...", flush=True)
            data[lang] = count_lang(sp, lang)
    np.savez_compressed(COUNTS_FILE, **data)

    report = []
    V = sp.vocab_size()
    for name, bundle in BUNDLES.items():
        # balanced: equal weight per language regardless of token volume
        mix = np.zeros(V, dtype=np.float64)
        for lang in bundle:
            c = data[lang].astype(np.float64)
            mix += c / c.sum()
        mix /= len(bundle)

        order = np.argsort(-mix)
        cum = np.cumsum(mix[order])
        used = int((mix > 0).sum())
        report.append(f"\n=== {name} ({len(bundle)} langs) ===")
        report.append(f"distinct tokens used: {used:,} / {V:,}")
        for lvl in COVERAGE_LEVELS:
            k = int(np.searchsorted(cum, lvl) + 1)
            report.append(f"  {lvl*100:.2f}% coverage at vocab {k:>7,}")
        report.append("  coverage at fixed vocab sizes:")
        for k in VOCAB_GRID:
            report.append(f"    {k:>7,} tokens -> {cum[k-1]*100:.4f}%")

        # per-language coverage if we cut at each grid point (worst language)
        report.append("  worst-language coverage at fixed vocab sizes:")
        for k in VOCAB_GRID:
            keep = set(order[:k].tolist())
            worst = None
            for lang in bundle:
                c = data[lang]
                cov = c[order[:k]].sum() / c.sum()
                if worst is None or cov < worst[1]:
                    worst = (lang, cov)
            report.append(f"    {k:>7,} tokens -> {worst[1]*100:.4f}% ({worst[0]})")

    text = "\n".join(report)
    (ROOT / "artifacts" / "phase1_coverage.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
