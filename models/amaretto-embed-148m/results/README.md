# MTEB results — evidence

Raw [MTEB](https://github.com/embeddings-benchmark/mteb) `TaskResult` JSONs behind every number in the
model card and in `../RECIPE.md`. Two folders, one per model, so any claim is a division you can redo:

```
embeddinggemma/        # teacher: google/embeddinggemma-300m
amaretto-embed-148m/   # student: AmarettoLabs/amaretto-embed-148m
```

Each contains the same five tasks:

| file | task | metric | languages |
|---|---|---|---|
| `BelebeleRetrieval.json` | short retrieval | nDCG@10 | 8 (monolingual subsets) |
| `STSBenchmarkMultilingualSTS.json` | semantic similarity | Spearman | 8 |
| `MassiveIntentClassification.json` | classification | accuracy | 8 |
| `CodeSearchNetRetrieval.json` | code retrieval | nDCG@10 | 6 programming langs |
| `MultiLongDocRetrieval.json` | long-document retrieval | nDCG@10 | en, es |

## Reproduce the comparison

```bash
python ../../../scripts/compare_mteb.py embeddinggemma amaretto-embed-148m
```

This prints amaretto as a percentage of EmbeddingGemma, per task and language — matching the card.

## Provenance / honesty notes

- All runs use **mteb 2.18.3**, both models loaded identically as `SentenceTransformer`s with the same
  prompt config, so the %-of-teacher ratio is a fair controlled A/B (never compared against Google's
  published numbers, which would confound library/prompt/revision differences).
- The amaretto core (Belebele/STS/MassiveIntent) results were produced on the **fixed** `sliding_window`
  config; they are byte-for-byte the same as the pre-fix run (the fix only affects long inputs).
- `MultiLongDocRetrieval.json` contains both the `dev` and `test` splits; the card reports the **test**
  split (leaderboard convention).
