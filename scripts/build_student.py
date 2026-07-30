#!/usr/bin/env python3
"""Portable: assemble the sliced student as a full sentence-transformers dir.

Clones a EmbeddingGemma ST dir (keeping
Pooling + both Dense modules + all ST configs), index-selects embed_tokens rows
via keep_ids.npy, and remaps added-token IDs to their NEW positions (vanilla IDs
point at the wrong pieces after slicing). Drops the stale 262k tokenizer.json.

Usage:
  build_student.py --vanilla vanilla_st --student student_st \
      --keep-ids keep_ids.npy --tokenizer tokenizer.model
(keep_ids.npy + sliced tokenizer.model are the small artifacts you transfer.)
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vanilla", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--keep-ids", required=True)
    ap.add_argument("--tokenizer", required=True, help="sliced tokenizer.model")
    args = ap.parse_args()

    VAN, STU = Path(args.vanilla), Path(args.student)
    STU.mkdir(parents=True, exist_ok=True)
    keep_ids = np.load(args.keep_ids)
    new_vocab = int(keep_ids.shape[0])
    id_map = {int(o): n for n, o in enumerate(keep_ids.tolist())}

    SKIP = {"model.safetensors", "tokenizer.model", "tokenizer.json",
            "tokenizer_config.json", "added_tokens.json", ".gitattributes",
            "README.md", "notebook.ipynb"}
    for p in VAN.iterdir():
        if p.name in SKIP:
            continue
        dst = STU / p.name
        shutil.copytree(p, dst, dirs_exist_ok=True) if p.is_dir() else shutil.copy(p, dst)

    tensors = {}
    with safe_open(VAN / "model.safetensors", "pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if k == "embed_tokens.weight":
                t = t[torch.from_numpy(keep_ids)].contiguous().clone()
            tensors[k] = t
    assert tensors["embed_tokens.weight"].shape[0] == new_vocab
    save_file(tensors, str(STU / "model.safetensors"), metadata={"format": "pt"})

    cfg = json.loads((VAN / "config.json").read_text())
    cfg["vocab_size"] = new_vocab
    (STU / "config.json").write_text(json.dumps(cfg, indent=2))

    shutil.copy(args.tokenizer, STU / "tokenizer.model")

    tc = json.loads((VAN / "tokenizer_config.json").read_text())
    tc["added_tokens_decoder"] = {
        str(id_map[int(i)]): d for i, d in tc.get("added_tokens_decoder", {}).items()
        if int(i) in id_map}
    (STU / "tokenizer_config.json").write_text(json.dumps(tc, ensure_ascii=False))

    add_file = VAN / "added_tokens.json"
    if add_file.is_file():
        add = json.loads(add_file.read_text())
        (STU / "added_tokens.json").write_text(json.dumps(
            {t: id_map[o] for t, o in add.items() if o in id_map}, ensure_ascii=False))

    print(f"student_st ready: vocab {new_vocab}, "
          f"dense={(STU/'2_Dense/model.safetensors').is_file()} & "
          f"{(STU/'3_Dense/model.safetensors').is_file()}, "
          f"tokenizer.json shipped={(STU/'tokenizer.json').is_file()} (want False)")


if __name__ == "__main__":
    main()
