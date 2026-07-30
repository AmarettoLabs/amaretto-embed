#!/usr/bin/env python3
"""Sample LONG documents (256-512 tokens) to teach long-form fidelity.

The existing training data is sentences/snippets (<=~200 tokens), so training at
seq512 alone does nothing — the model never sees a long sequence. This adds real
long documents:
  * Wikipedia: concatenate consecutive paragraphs into 256-512-token chunks
    (measured with the vanilla/teacher tokenizer), from article offset 100k
    (disjoint from held-out eval @4k and existing-train @50k -> no leakage).
  * Code: whole functions from code_search_net that are naturally long.
All get the document prefix ("title: none | text: ") — long docs are documents.

Writes data/long_docs.txt (one prefixed doc per line, newline-flattened).
"""
import os
import re
import sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
import sentencepiece as spm
from datasets import load_dataset

ROOT = Path(__file__).parent.parent
OUT = ROOT / "data" / "long_docs.txt"
PARTS = ROOT / "data" / "long_parts"       # per-source files -> resumable, crash-safe
SP = spm.SentencePieceProcessor(model_file=str(ROOT / "artifacts/vanilla_tokenizer/tokenizer.model"))

# per-language long-doc targets (~250k total across langs + code)
WIKI_TARGETS = {"en": 45000, "de": 30000, "es": 28000, "fr": 28000,
                "it": 26000, "nl": 24000, "pl": 22000, "pt": 22000}
CODE_TARGET = 30000
CODE_LANGS = ["python", "java", "javascript", "php", "go"]
SKIP_ARTICLES = 100_000            # disjoint from eval (4k) and existing train (50k)
MIN_TOK, MAX_TOK = 256, 512        # long-doc token window
DOC_PREFIX = "title: none | text: "
WS = re.compile(r"\s+")


def ntok(s):
    return len(SP.encode(s))


def wiki_long(lang, target):
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}",
                      split="train", streaming=True, token=False)
    out, buf, buftok = [], [], 0
    for i, art in enumerate(ds):
        if i < SKIP_ARTICLES:
            continue
        for para in art["text"].split("\n"):
            para = para.strip()
            if len(para) < 40:
                continue
            t = ntok(para)
            if buftok + t > MAX_TOK:
                if buftok >= MIN_TOK:                 # flush a full chunk
                    out.append(WS.sub(" ", " ".join(buf)))
                    if len(out) >= target:
                        return out
                buf, buftok = [], 0
            buf.append(para); buftok += t
    return out


def code_long(target):
    per = target // len(CODE_LANGS) + 1
    out = []
    for lang in CODE_LANGS:
        ds = load_dataset("code-search-net/code_search_net", lang,
                          split="train", streaming=True, token=False)
        n = 0
        for r in ds:
            code = r.get("whole_func_string") or ""
            if not code:
                continue
            flat = WS.sub(" ", code.strip())
            if MIN_TOK <= ntok(flat) <= MAX_TOK:
                out.append(flat); n += 1
                if n >= per:
                    break
        print(f"  code:{lang} +{n}", flush=True)
    return out


def done_count(part):
    f = PARTS / f"{part}.txt"
    return sum(1 for _ in f.open()) if f.exists() else 0


def save_part(part, docs):
    (PARTS / f"{part}.txt").write_text("\n".join(DOC_PREFIX + x for x in docs))


def main():
    PARTS.mkdir(parents=True, exist_ok=True)
    # each source written to its own file immediately; resumable; one failure
    # doesn't lose the others.
    for lang, tgt in WIKI_TARGETS.items():
        if done_count(lang) >= tgt * 0.9:
            print(f"{lang}: already have {done_count(lang)} — skipping", flush=True); continue
        try:
            d = wiki_long(lang, tgt)
            save_part(lang, d)
            print(f"{lang}: {len(d)}/{tgt} long docs -> saved", flush=True)
        except Exception as e:
            print(f"{lang}: FAILED ({type(e).__name__}: {e}) — continuing", flush=True)
    if done_count("code") < CODE_TARGET * 0.9:
        try:
            save_part("code", code_long(CODE_TARGET))
            print(f"code: saved {done_count('code')}", flush=True)
        except Exception as e:
            print(f"code: FAILED ({type(e).__name__}: {e})", flush=True)
    # concatenate all parts into the final file
    alld = []
    for f in sorted(PARTS.glob("*.txt")):
        alld += [l for l in f.read_text().splitlines() if l.strip()]
    OUT.write_text("\n".join(alld))
    print(f"\nwrote {len(alld):,} long docs -> {OUT}")


if __name__ == "__main__":
    main()
