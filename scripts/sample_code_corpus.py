#!/usr/bin/env python3
"""Sample a code corpus for the coverage/fertility analysis.

Pulls whole functions (code + docstring) from code_search_net across its 6
languages, balanced, and writes them as one snippet per line to
data/corpus/code.txt and a held-out slice to data/heldout/code.txt.
Snippets are newline-flattened so downstream line-based tools keep working,
but we KEEP structural chars ({}()[];=<> etc.) which carry the code token
signal we want the sliced vocab to cover.
"""
import os
import re
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
from datasets import load_dataset

ROOT = Path(__file__).parent.parent
CORPUS = ROOT / "data" / "corpus" / "code.txt"
HELD = ROOT / "data" / "heldout" / "code.txt"
LANGS = ["python", "java", "javascript", "php", "ruby", "go"]
TRAIN_PER_LANG = 18_000     # ~108k train snippets
HELD_PER_LANG = 500         # ~3k held-out
MIN_CH, MAX_CH = 40, 2000
WS = re.compile(r"\s+")   # collapse newlines/indentation to a single space


def flatten(code: str) -> str:
    # keep operators/identifiers/keywords; drop only vertical whitespace so the
    # snippet is one line. Newline pieces are force-kept regardless of the mix.
    return WS.sub(" ", code.strip())


def main() -> None:
    train, held = [], []
    for lang in LANGS:
        ds = load_dataset("code-search-net/code_search_net", lang,
                          split="train", streaming=True, token=False)
        nt = nh = 0
        for r in ds:
            code = r.get("whole_func_string") or r.get("func_code_string") or ""
            if not (MIN_CH <= len(code) <= MAX_CH):
                continue
            line = flatten(code)
            if nh < HELD_PER_LANG:
                held.append(line); nh += 1
            elif nt < TRAIN_PER_LANG:
                train.append(line); nt += 1
            else:
                break
        print(f"{lang}: {nt} train, {nh} held", flush=True)
    CORPUS.write_text("\n".join(train))
    HELD.write_text("\n".join(held))
    print(f"wrote {len(train)} train -> {CORPUS}")
    print(f"wrote {len(held)} held -> {HELD}")


if __name__ == "__main__":
    main()
