#!/usr/bin/env python3
"""sample ~100k sentences per language from wikimedia/wikipedia.

Streams each language's dump (no auth), splits articles into sentences with a
simple punctuation rule, and writes data/corpus/{lang}.txt one sentence per
line. Skips languages whose file already exists with enough lines.
"""
import os
import re
import sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

from datasets import load_dataset

OUT_DIR = Path(__file__).parent.parent / "data" / "corpus"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LANGS = ["en", "es", "pt", "fr", "de", "it", "nl", "pl", "sv", "da", "no", "ro"]
TARGET_SENTENCES = 100_000
MIN_CHARS, MAX_CHARS = 20, 500

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ÞĀ-ſ0-9])")


def sentences_from(text: str):
    for para in text.split("\n"):
        para = para.strip()
        if len(para) < MIN_CHARS:
            continue
        for sent in SENT_SPLIT.split(para):
            sent = sent.strip()
            if MIN_CHARS <= len(sent) <= MAX_CHARS:
                yield sent


def main() -> None:
    langs = sys.argv[1:] or LANGS
    for lang in langs:
        out = OUT_DIR / f"{lang}.txt"
        if out.exists() and sum(1 for _ in out.open()) >= TARGET_SENTENCES:
            print(f"{lang}: already sampled, skipping", flush=True)
            continue
        print(f"{lang}: streaming wikimedia/wikipedia 20231101.{lang}", flush=True)
        ds = load_dataset(
            "wikimedia/wikipedia", f"20231101.{lang}",
            split="train", streaming=True, token=False,
        )
        n = 0
        with out.open("w") as f:
            for article in ds:
                for sent in sentences_from(article["text"]):
                    f.write(sent.replace("\n", " ") + "\n")
                    n += 1
                    if n >= TARGET_SENTENCES:
                        break
                if n >= TARGET_SENTENCES:
                    break
        print(f"{lang}: wrote {n} sentences", flush=True)


if __name__ == "__main__":
    main()
