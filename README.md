# amaretto-embed

[![validate](https://github.com/AmarettoLabs/amaretto-embed/actions/workflows/validate.yml/badge.svg)](https://github.com/AmarettoLabs/amaretto-embed/actions/workflows/validate.yml)

Compact, drop-in text-embedding models built by **slicing a teacher's vocabulary** and **distilling the
quality back**, roughly half the size, ≥99% of retrieval. This repo is the method (recipes, training,
evaluation) plus the reproducibility evidence for every shipped model.

Every number in the model card is backed by a committed [result JSON](models/amaretto-embed-148m/results/), and CI re-derives them on each push (`scripts/validate_release.py`).

## Why

Large multilingual embedding models carry a vocabulary for *hundreds* of languages. If you only need a
handful, most of those embedding rows are dead weight. amaretto-embed keeps the rows for a chosen set of
languages (+ code), then distills the teacher's own outputs back into the smaller model so it stays a
**drop-in replacement** (same embedding space, same API) at a fraction of the size.

## Models

| model | base (teacher) | params | languages | card |
|---|---|---|---|---|
| **amaretto-embed-148m** | `google/embeddinggemma-300m` | ~148M (≈49%) | EN ES PT FR DE IT NL PL + code | [🤗 AmarettoLabs/amaretto-embed-148m](https://huggingface.co/AmarettoLabs/amaretto-embed-148m) |

Deployment formats, each verified against the PyTorch model's own embeddings:

| format | for | sizes | fidelity vs PyTorch |
|---|---|---|---|
| [safetensors](https://huggingface.co/AmarettoLabs/amaretto-embed-148m) | PyTorch / sentence-transformers | 592 MB | — (the reference) |
| [GGUF](https://huggingface.co/AmarettoLabs/amaretto-embed-148m-GGUF) | `llama.cpp`, edge / Jetson | 113–293 MB | f16 exact; Q8_0 0.9991; Q6_K 0.9960 |
| [ONNX](https://huggingface.co/AmarettoLabs/amaretto-embed-148m-ONNX) | `onnxruntime`, CPU serving | 297–612 MB | fp32 exact; int8 0.9993 |

### amaretto-embed-148m — benchmark (as % of EmbeddingGemma)

Controlled A/B, [MTEB](https://github.com/embeddings-benchmark/mteb) 2.18.3, both models same config.
Raw result JSONs: [`models/amaretto-embed-148m/results/`](models/amaretto-embed-148m/results/).

| task | metric | vs teacher |
|---|---|---|
| Retrieval — BelebeleRetrieval (8 langs) | nDCG@10 | **99.8%** |
| Semantic similarity — STSBenchmarkMultilingualSTS (8 langs) | Spearman | **99.3%** |
| Code retrieval — CodeSearchNetRetrieval (6 prog langs) | nDCG@10 | **98.7%** |
| Classification — MassiveIntentClassification (8 langs) | accuracy | **97.9%** |
| Long documents — MultiLongDocRetrieval (en+es, test) | nDCG@10 | **96.4%** |

Retrieval and STS are the clean drop-in story. Classification (~98%) sits at the vocabulary-slicing
ceiling, the *untrained* slice already floors there, so no amount of training recovers it. Long-form
retrieval (~96%) is the softest axis. Full detail and per-language tables: [`RECIPE.md`](models/amaretto-embed-148m/RECIPE.md).

## The method

```
sample corpus ─▶ count coverage ─▶ slice tokenizer ─▶ build student ─▶ distill ─▶ evaluate
```

1. **Slice** the teacher's SentencePiece vocabulary to the languages you keep (frequency cut + a force-keep
   set: byte-fallback, control tokens, single chars, prompt-template pieces).
2. **Build** the student by index-selecting the kept embedding rows from the teacher — the transformer
   backbone is unchanged, so the only shrinkage is the (now-smaller) embedding table.
3. **Distill**: regress the student onto the teacher's exact embedding vectors with a Matryoshka MSE loss
   (768/512/256/128). Same-teacher targets mean healthy languages self-anchor and aren't harmed.
4. **Evaluate** as a controlled A/B against the teacher on the same MTEB tasks and version.

Exact commands, hyperparameters, and design rationale: [`models/amaretto-embed-148m/RECIPE.md`](models/amaretto-embed-148m/RECIPE.md).

## Reproduce

```bash
pip install -r requirements.txt
# then follow models/amaretto-embed-148m/RECIPE.md (needs the teacher model + tokenizer)
```

Just want to re-check the published numbers? The result JSONs are committed:

```bash
python scripts/compare_mteb.py \
  models/amaretto-embed-148m/results/embeddinggemma \
  models/amaretto-embed-148m/results/amaretto-embed-148m
```

## Verify the model files

`models/amaretto-embed-148m/checksums.sha256` pins the SHA-256 of every model-defining file on the Hub.
After downloading the model, from its directory:

```bash
sha256sum -c /path/to/checksums.sha256
```

## Repo layout

```
scripts/                          # the pipeline (base-agnostic core + Gemma-specific bits)
  sample_corpus.py                #   corpus sampling (Wikipedia)
  sample_code_corpus.py           #   code sampling (CodeSearchNet)
  count_coverage.py               #   token-frequency counts (keep-set input)
  slice_tokenizer.py              #   vocabulary slicing
  build_student.py                #   assemble the sliced sentence-transformers model
  sample_long_docs.py             #   long-document training data
  merge_long_data.py              #   mix long + short training data
  train_distill.py                #   recovery training (Matryoshka MSE distillation)
  eval_mteb.py                    #   MTEB runner (controlled A/B)
  compare_mteb.py                 #   student-vs-teacher % comparison
  export_onnx.py                  #   self-contained end-to-end ONNX graph
  quantize_onnx.py                #   ONNX quantization (weight-only / static)
  measure_onnx_parity.py          #   ONNX fidelity vs torch, in a torch-free process
  measure_gguf_parity.py          #   GGUF fidelity vs torch
  validate_release.py             #   release gate (runs in CI on every push)
models/
  amaretto-embed-148m/
    RECIPE.md                     # exact config for this model
    checksums.sha256              # SHA-256 of the Hub model files
    results/                      # raw MTEB result JSONs (teacher + student)
    parity/                       # conversion fidelity evidence (GGUF + ONNX)
```

Future models from other bases will add a `models/<name>/` entry and any
base-specific adapter under `scripts/`.

## License

- **Code in this repo:** Apache-2.0 (see [`LICENSE`](LICENSE)).
- **Model weights:** governed by each model's own license, which follows its teacher. **amaretto-embed-148m
  is a Gemma derivative** and is distributed under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) —
  see the license and `NOTICE` on its [model page](https://huggingface.co/AmarettoLabs/amaretto-embed-148m).
  Code license ≠ weights license; the Apache-2.0 here covers only the scripts.

Built by [AmarettoLabs](https://huggingface.co/AmarettoLabs). Not affiliated with or endorsed by Google.
