#!/usr/bin/env python3
"""recovery training (distillation).

The sliced student regresses onto the teacher (EmbeddingGemma)'s exact embedding vectors
with an explicit Matryoshka MSE loss (summed at 768/512/256/128). Because the
targets are the teacher's fixed vectors, languages that already match produce
near-zero loss, so a full fine-tune self-anchors and won't harm healthy langs.

Pipeline:
  1. load teacher (vanilla_st) and student (student_st) SentenceTransformers
  2. build the damage-weighted, prefixed training sentence list (the prefixed training text)
  3. precompute teacher embeddings once -> `label` column (bulky artifact)
  4. train the student to match, save to out_dir

Teacher and student see byte-identical inputs (prefix baked into the text).
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer, SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)

MATRYOSHKA_DIMS = [768, 512, 256, 128]


class MatryoshkaMSELoss(nn.Module):
    """Sum of MSE(student[:d], teacher[:d]) over the Matryoshka dims.

    Weighted so each nested size contributes comparably (weight ~ 1, the larger
    dims dominate naturally which is what we want — 768 is the primary target).
    """

    def __init__(self, model, dims=MATRYOSHKA_DIMS, weights=None, normalize=True):
        super().__init__()
        self.model = model
        self.dims = dims
        self.weights = weights or [1.0] * len(dims)
        # normalize=True  -> per-dim cosine MSE (optimizes DIRECTION; helps retrieval/STS,
        #                    discards absolute structure -> hurts linear-probe classification)
        # normalize=False -> raw MSE on the teacher's actual vectors (preserves structure)
        self.normalize = normalize

    def forward(self, sentence_features, labels):
        if labels is None:
            raise ValueError("MatryoshkaMSELoss needs teacher embeddings as labels.")
        feats = list(sentence_features)
        emb = self.model(feats[0])["sentence_embedding"]   # (B, 768)
        loss = emb.new_zeros(())
        for d, w in zip(self.dims, self.weights):
            s, t = emb[:, :d], labels[:, :d]
            if self.normalize:
                s = torch.nn.functional.normalize(s, dim=-1)
                t = torch.nn.functional.normalize(t, dim=-1)
            loss = loss + w * torch.nn.functional.mse_loss(s, t)
        return loss


def teacher_embeddings(teacher: SentenceTransformer, sentences: list[str],
                       batch_size: int, cache: str) -> np.ndarray:
    # cache to disk so an OOM-and-relaunch skips the (slow) re-encode.
    if cache and Path(cache).exists():
        emb = np.load(cache)
        if emb.shape[0] == len(sentences):
            print(f"loaded cached teacher embeddings {emb.shape} <- {cache}")
            return emb
        print("cache size mismatch, recomputing")
    emb = teacher.encode(
        sentences, batch_size=batch_size, convert_to_numpy=True,
        normalize_embeddings=False, show_progress_bar=True,
    ).astype("float32")
    if cache:
        np.save(cache, emb)
        print(f"saved teacher embeddings {emb.shape} -> {cache}")
    return emb


def build_dataset(sentences: list[str], emb: np.ndarray) -> Dataset:
    # keep labels as a float32 Arrow column (NOT .tolist(), which would
    # materialize billions of Python floats at multi-million-row scale)
    ds = Dataset.from_dict({"text": sentences})
    return ds.add_column("label", list(emb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="vanilla_st")
    ap.add_argument("--student", default="student_st")
    ap.add_argument("--data", default="train_short.txt",
                    help="one prefixed sentence per line (from the data step)")
    ap.add_argument("--out", default="student_recovered")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--encode-bs", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="cap #sentences (smoke test)")
    ap.add_argument("--max-seq-len", type=int, default=256,
                    help="truncate inputs; caps the bidirectional-attention blowup")
    ap.add_argument("--emb-cache", default="teacher_emb.npy",
                    help="disk cache for teacher target embeddings")
    ap.add_argument("--freeze-backbone", action="store_true",
                    help="train ONLY embed_tokens; freeze transformer + Dense (preserves "
                         "the class-separable structure a full fine-tune drifts away from)")
    ap.add_argument("--loss", choices=["norm", "raw"], default="norm",
                    help="norm=per-dim cosine MSE (direction); raw=un-normalized MSE (structure)")
    ap.add_argument("--no-grad-checkpoint", action="store_true",
                    help="disable gradient checkpointing (uses much more activation memory)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    student = SentenceTransformer(args.student, device=dev)
    student.max_seq_length = args.max_seq_len

    if args.freeze_backbone:
        n_train = n_froze = 0
        for name, p in student.named_parameters():
            if "embed_tokens" in name:
                p.requires_grad_(True); n_train += p.numel()
            else:
                p.requires_grad_(False); n_froze += p.numel()
        print(f"FROZEN backbone: training {n_train:,} embed params, froze {n_froze:,}")

    sentences = Path(args.data).read_text().splitlines()
    if args.limit:
        sentences = sentences[:args.limit]
    print(f"{len(sentences):,} training sentences on {dev}, max_seq_len={args.max_seq_len}")

    # precompute teacher targets, then FREE the teacher off the GPU before training
    cache = args.emb_cache
    if args.limit and cache:
        cache = cache.replace(".npy", f"_{args.limit}.npy")
    print("precomputing teacher embeddings...")
    teacher = SentenceTransformer(args.teacher, device=dev)
    teacher.eval(); teacher.bfloat16()   # bf16: ~2x faster, targets identical (cos 0.9999)
    teacher.max_seq_length = args.max_seq_len
    with torch.no_grad():
        emb = teacher_embeddings(teacher, sentences, args.encode_bs, cache)
    del teacher
    torch.cuda.empty_cache()
    ds = build_dataset(sentences, emb)

    loss = MatryoshkaMSELoss(student, normalize=(args.loss == "norm"))
    targs = SentenceTransformerTrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs, learning_rate=args.lr,
        warmup_steps=0.1, fp16=(dev == "cuda"), bf16=False,  # float = warmup ratio (Transformers v5 API)
        # gradient checkpointing: recompute activations in backward instead of storing
        # them. The activations (bs*seq*layers) are what actually fill the GPU, not the
        # 148M params — this cuts them ~5-10x so full fine-tune fits at any sane batch.
        # use_reentrant=False so it works with a partially-frozen backbone.
        gradient_checkpointing=not args.no_grad_checkpoint,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=4, logging_steps=50, save_strategy="no",
        report_to=[],
    )
    trainer = SentenceTransformerTrainer(
        model=student, args=targs, train_dataset=ds, loss=loss)
    trainer.train()
    student.save(args.out)
    print(f"saved recovered student -> {args.out}")


if __name__ == "__main__":
    main()
