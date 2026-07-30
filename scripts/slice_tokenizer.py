#!/usr/bin/env python3
"""slice the SentencePiece tokenizer to a target vocab.

Keep-set = frequency cut at K (balanced per-language mix from count_coverage) UNION a
force-keep set that ignores frequency:
  - special/control/unknown pieces (pad,eos,bos,unk)
  - all 256 byte-fallback pieces
  - all non-<unused> USER_DEFINED structural tokens (mask, turn markers, HTML,
    whitespace runs, image markers)
  - every single-char piece in Latin-1 + PL diacritics (ą ć ę ł ń ś ź ż) + æ
  - every piece appearing in the task-prompt templates

The <unusedNN> reserved USER_DEFINED pieces are dropped (pure param savings).

Writes, per K:
  artifacts/sliced_{K}/tokenizer.model   the new SentencePiece model
  artifacts/sliced_{K}/id_map.npy        old_id -> new_id (or -1 if dropped)
  artifacts/sliced_{K}/keep_ids.npy      old ids kept, in final order

Byte-fallback works regardless of absolute piece position, so we simply keep
surviving pieces in their original relative order; pad/eos/bos/unk stay at
0..3, so trainer_spec ids need no change.
"""
import re
import sys
from pathlib import Path

import numpy as np
from sentencepiece import sentencepiece_model_pb2 as spb

ROOT = Path(__file__).parent.parent
VANILLA = ROOT / "artifacts/vanilla_tokenizer/tokenizer.model"
COUNTS_FILE = ROOT / "data" / "token_counts.npz"

CORE8 = ["en", "es", "pt", "fr", "de", "it", "nl", "pl"]
# code is a required bucket: EmbeddingGemma's technical strength must survive
# slicing. Without it, a 60k cut covers code at only ~77% (byte-fallback blowup).
BUCKETS = CORE8 + ["code"]
PROMPTS = [
    "task: search result | query: ", "title: none | text: ",
    "task: clustering | query: ", "task: classification | query: ",
    "task: code retrieval | query: ", "task: sentence similarity | query: ",
    "task: summarization | query: ",
]
# single chars we force-keep beyond frequency: Latin-1 letters + PL + ae
PL_DIACRITICS = "ąćęłńśźżĄĆĘŁŃŚŹŻ"
EXTRA_CHARS = "æÆ"


def build_keep_set(proto, counts_by_lang, langs, K, weights=None) -> set[int]:
    V = len(proto.pieces)
    weights = weights or {}

    # frequency ranking: per-language mix, each lang normalized then weighted
    mix = np.zeros(V, dtype=np.float64)
    for lang in langs:
        c = counts_by_lang[lang].astype(np.float64)
        mix += weights.get(lang, 1.0) * (c / c.sum())
    freq_keep = set(np.argsort(-mix)[:K].tolist())

    force = set()
    for i, p in enumerate(proto.pieces):
        if p.type in (spb.ModelProto.SentencePiece.CONTROL,
                      spb.ModelProto.SentencePiece.UNKNOWN,
                      spb.ModelProto.SentencePiece.BYTE):
            force.add(i)
        elif p.type == spb.ModelProto.SentencePiece.USER_DEFINED:
            if not re.match(r"<unused\d+>$", p.piece):
                force.add(i)

    # single-char pieces in the wanted ranges. SP marks word-initial with U+2581.
    def wanted_char(ch: str) -> bool:
        cp = ord(ch)
        return (0x20 <= cp <= 0xFF) or ch in PL_DIACRITICS or ch in EXTRA_CHARS

    for i, p in enumerate(proto.pieces):
        if p.type != spb.ModelProto.SentencePiece.NORMAL:
            continue
        body = p.piece[1:] if p.piece.startswith("▁") else p.piece
        if len(body) == 1 and wanted_char(body):
            force.add(i)

    # prompt-template pieces (encode with a throwaway processor)
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(VANILLA))
    for prompt in PROMPTS:
        force.update(sp.encode(prompt))

    return freq_keep | force


def slice_one(counts_by_lang, langs, K) -> None:
    proto = spb.ModelProto()
    proto.ParseFromString(VANILLA.read_bytes())
    keep = build_keep_set(proto, counts_by_lang, langs, K)

    keep_ids = [i for i in range(len(proto.pieces)) if i in keep]  # original order
    id_map = np.full(len(proto.pieces), -1, dtype=np.int64)
    for new_id, old_id in enumerate(keep_ids):
        id_map[old_id] = new_id

    new = spb.ModelProto()
    new.CopyFrom(proto)
    del new.pieces[:]
    for old_id in keep_ids:
        new.pieces.append(proto.pieces[old_id])

    # sanity: pad/eos/bos/unk must remain 0..3
    assert [new.pieces[i].piece for i in range(4)] == ["<pad>", "<eos>", "<bos>", "<unk>"]
    # normalizer must be byte-identical
    assert new.normalizer_spec.SerializeToString() == proto.normalizer_spec.SerializeToString()
    # exactly 256 byte pieces survive
    n_byte = sum(1 for p in new.pieces if p.type == spb.ModelProto.SentencePiece.BYTE)
    assert n_byte == 256, n_byte

    out = ROOT / "artifacts" / f"sliced_{K}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.model").write_bytes(new.SerializeToString())
    np.save(out / "id_map.npy", id_map)
    np.save(out / "keep_ids.npy", np.array(keep_ids, dtype=np.int64))

    backbone = 101_536_512
    total = backbone + len(keep_ids) * 768
    print(f"K={K}: kept {len(keep_ids):,} pieces "
          f"(force+freq), {n_byte} byte, model ~{total/1e6:.1f}M params -> {out}")


def main() -> None:
    data = dict(np.load(COUNTS_FILE))
    Ks = [int(x) for x in sys.argv[1:]] or [60_000]
    for K in Ks:
        slice_one(data, BUCKETS, K)


if __name__ == "__main__":
    main()
