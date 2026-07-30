# amaretto-embed-148m — recipe

Exact configuration used to produce [`AmarettoLabs/amaretto-embed-148m`](https://huggingface.co/AmarettoLabs/amaretto-embed-148m).

## Summary

| | |
|---|---|
| Teacher | `google/embeddinggemma-300m` |
| Method | vocabulary slicing + same-teacher distillation |
| Vocabulary | 262,144 → 60,498 rows (60,497 kept pieces + 1 padding row) |
| Languages kept | English, Spanish, Portuguese, French, German, Italian, Dutch, Polish + code |
| Parameters | ~148M (≈49% of the 303M teacher) |
| Embedding dim | 768 (Matryoshka: 768/512/256/128) |
| Max sequence length | 2048 |

## Pipeline

All commands run from the repo root. Requires the teacher's SentencePiece tokenizer at
`artifacts/vanilla_tokenizer/tokenizer.model` and a full sentence-transformers export of the
teacher at `artifacts/vanilla_st/` (download `google/embeddinggemma-300m`). See `requirements.txt`.

```bash
# 1. Sample the corpus (Wikipedia, 8 languages) + code (CodeSearchNet, 6 languages)
python scripts/sample_corpus.py            # -> data/corpus/{lang}.txt
python scripts/sample_code_corpus.py       # -> data/corpus/code.txt

# 2. Count token coverage with the teacher tokenizer -> keep-set input
python scripts/count_coverage.py           # -> data/token_counts.npz

# 3. Slice the tokenizer to the target vocab (K = 60000 frequency cut + force-keeps)
python scripts/slice_tokenizer.py 60000    # -> artifacts/sliced_60000/{tokenizer.model,keep_ids.npy}

# 4. Build the sliced student as a sentence-transformers dir (index-select embed rows)
python scripts/build_student.py --vanilla artifacts/vanilla_st --student artifacts/student_st \
    --keep-ids artifacts/sliced_60000/keep_ids.npy --tokenizer artifacts/sliced_60000/tokenizer.model

# 5. Build the training data: long documents + short sentences (~21% long)
python scripts/sample_long_docs.py         # -> data/long_docs.txt
python scripts/merge_long_data.py --short data/train_short.txt --long data/long_docs.txt \
    --total 1200000 --out data/train_v2.txt

# 6. Recovery training (distillation) — the "variant D" recipe below
python scripts/train_distill.py \
    --teacher artifacts/vanilla_st --student artifacts/student_st \
    --data data/train_v2.txt --out artifacts/amaretto_v2 \
    --loss raw --lr 5e-6 --bs 128 --epochs 1 --max-seq-len 512

# 7. Evaluate (controlled A/B: same mteb version, same task config, both models)
python scripts/eval_mteb.py --model google/embeddinggemma-300m --name EmbeddingGemma --set retsts
python scripts/eval_mteb.py --model artifacts/amaretto_v2       --name amaretto        --set retsts
python scripts/compare_mteb.py mteb_results/EmbeddingGemma mteb_results/amaretto
```

## Distillation config (the "variant D" recipe)

The student regresses onto the teacher's exact embedding vectors with a Matryoshka MSE loss
(summed at 768/512/256/128). Chosen by ablation:

| knob | value | why |
|---|---|---|
| loss | **un-normalized (raw) MSE** | preserves the teacher's *absolute* feature structure → best classification recovery. Normalized (cosine) MSE optimizes direction only (great for retrieval/STS, worse for the classification linear probe). |
| learning rate | **5e-6** | gentle full fine-tune. Higher LR damages classification; freezing the backbone caps STS. 5e-6 is the sweet spot. |
| backbone | **full fine-tune** (not frozen) | targets are the teacher's fixed vectors, so healthy languages self-anchor at near-zero loss. |
| batch size | 128 | fits a 24GB GPU with gradient checkpointing. |
| epochs | 1 | |
| max_seq_len | 512 | the model ships/serves at 2048; trained at 512 with ~21% long docs (256–512 tok). |
| teacher targets | bf16, cached to disk | ~2× faster; identical to fp32 (cos 0.9999). |

Final train loss: 0.000147.

## Configuration notes

Two values in the shipped config are worth explaining, since neither is obvious from the vocabulary size alone:

1. **`vocab_size` is 60,498, not 60,497.** The keep-set is 60,497 pieces, plus one reserved row so that
   Gemma's `<image_soft_token>` — which the sliced tokenizer registers at id 60497 — is addressable. The
   reserved row is initialised to the mean of the retained embeddings and is only ever reached by that
   literal token string, never by natural text.
2. **`sliding_window` is 512, matching the teacher.** Note that EmbeddingGemma is a *bidirectional* encoder
   (`use_bidirectional_attention: true`), so transformers normalises this file value into an effective
   symmetric window of `value // 2 + 1` — i.e. 512 becomes an effective 257. If you inspect the loaded
   config and see 257, that is the expected effective value, not a different setting.

## Benchmark (amaretto-embed-148m as % of EmbeddingGemma)

Controlled A/B, mteb 2.18.3, both models same config. Raw result JSONs in `results/`.

| task | metric | amaretto vs teacher |
|---|---|---|
| BelebeleRetrieval (8 langs) | nDCG@10 | 99.8% |
| STSBenchmarkMultilingualSTS (8 langs) | Spearman | 99.3% |
| CodeSearchNetRetrieval (6 prog langs) | nDCG@10 | 98.7% |
| MassiveIntentClassification (8 langs) | accuracy | 97.9% |
| MultiLongDocRetrieval (en+es, test) | nDCG@10 | 96.4% |

Classification (~98%) is at the vocabulary-slicing ceiling — the *untrained* slice already floors there;
long-form retrieval (~96%) is the softest axis. Retrieval and STS are the clean drop-in story.

## GGUF fidelity (torch-anchored)

The [GGUF builds](https://huggingface.co/AmarettoLabs/amaretto-embed-148m-GGUF) are verified against the
**torch model**, not against the f16 GGUF — otherwise a subtly wrong conversion would have every quant
faithfully agreeing with a wrong reference. cos(torch safetensors, GGUF):

Measured over a prompt set spanning **15 to 1822 tokens**, because fidelity is length-dependent:

| tokens | f16 | Q8_0 | Q6_K | Q5_K_M |
|---|---|---|---|---|
| 15 | 1.0000 | 0.9998 | 0.9990 | 0.9969 |
| 135 | 1.0000 | 0.9996 | 0.9982 | 0.9950 |
| 978 | 1.0000 | 0.9993 | 0.9970 | 0.9915 |
| 1822 | 1.0000 | 0.9991 | 0.9960 | 0.9902 |
| **mean (6 lengths)** | **1.0000** | **0.9995** | **0.9979** | **0.9944** |

The f16 build reproduces the torch model **exactly at every length**, including near-full context, so the
anchor is verified end to end. Fidelity declines with length and does so faster the more aggressive the
quantization — consistent with error compounding through the attention layers rather than the embedding
table's precision. For long documents prefer **Q6_K or higher**.

Full per-length numbers, the prompt set, the reference vectors, and how CI enforces this: [`parity/`](parity/).
