# Conversion parity — evidence

The GGUF and ONNX builds are validated **against the torch (safetensors) model** — not against each
other, and not against the f16 GGUF.

Comparing converted builds only among themselves proves the copies agree with *each other*. If the
conversion itself were subtly wrong, every quant would faithfully agree with a wrong reference — so
the chain has to be anchored at the source of truth.

## Files

| file | what it is |
|---|---|
| `prompts.txt` | the fixed prompt set — 6 texts spanning **15 to 1822 tokens**, with the model's task prefixes |
| `torch_reference.json` | embeddings of that set from the **published** safetensors model |
| `gguf_parity.json` | cos(torch, GGUF) per quant, per length |
| `onnx_parity.json` | cos(torch, ONNX) per build, per length, plus peak RSS |

Both formats reuse the same prompt set and the same `torch_reference.json` anchor, so their numbers are
directly comparable.

The prompt set deliberately spans nearly the full 2048-token context, because **fidelity is
length-dependent** (see below) — a set of only short texts would report optimistic numbers for the
regime where quantization costs the most.

Prompt provenance: the two shortest prompts are hand-written; the four longer ones are excerpts of
English Wikipedia (© contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)),
used here as fixed test input.

## Measured (torch-anchored)

| tokens | f16 | Q8_0 | Q6_K | Q5_K_M |
|---|---|---|---|---|
| 15 | 1.0000 | 0.9998 | 0.9990 | 0.9969 |
| 29 | 1.0000 | 0.9998 | 0.9989 | 0.9966 |
| 45 | 1.0000 | 0.9996 | 0.9985 | 0.9962 |
| 135 | 1.0000 | 0.9996 | 0.9982 | 0.9950 |
| 978 | 1.0000 | 0.9993 | 0.9970 | 0.9915 |
| 1822 | 1.0000 | 0.9991 | 0.9960 | 0.9902 |
| **mean** | **1.0000** | **0.9995** | **0.9979** | **0.9944** |

**The f16 build reproduces the torch model exactly (1.0000) at every length**, including near-full
context — so the conversion is faithful end to end, and the quant numbers are measured against a
verified anchor.

**Fidelity declines with sequence length, and does so faster the more aggressive the quantization.**
Because the effect scales with length rather than being constant, it is consistent with error
compounding through the attention layers rather than with the embedding table's precision. Practical
consequence: for long documents (≳1000 tokens) prefer **Q6_K or higher**; Q5_K_M is best suited to
short and medium text.

## How this is enforced

Three layers, by cost:

1. **Every push** (`validate_release.py`) — asserts each quant's committed fidelity still meets its
   floor (`MIN_FIDELITY`), applied to the **worst length in the set**, not the mean, since the
   long-context end is the binding constraint. Offline, instant.
2. **Weekly / on demand** (`validate_release.py --check-hf --check-model`) — downloads the published
   model, re-encodes `prompts.txt`, and asserts it still matches `torch_reference.json`. Catches
   **silent changes to the published weights or tokenizer** — any such change shifts the embeddings
   and fails here. (Torch encoding is bit-exact across processes even at 1822 tokens, so the
   0.9999 threshold has several orders of magnitude of headroom.)
3. **Before publishing new GGUFs** (manual) — re-run the full measurement, which requires llama.cpp:

   ```bash
   # on the host with llama.cpp + the .gguf files
   for M in f16 Q8_0 Q6_K Q5_K_M; do
     llama-embedding -m amaretto-embed-148m-$M.gguf -f prompts.txt \
       --pooling mean --embd-normalize 2 --embd-output-format json -c 2048 > gguf_$M.json
   done
   # then, on a machine with torch:
   python scripts/measure_gguf_parity.py --gguf-embeddings <dir with gguf_*.json> --write
   ```

   (llama.cpp and torch usually live on different hosts, so the script accepts the GGUF side as
   pre-computed JSON. If both are local, use `--gguf-dir DIR --llama-bin PATH` instead. Note `-c 2048`
   so the long prompts are not truncated.)

Then commit the regenerated evidence — layer 1 will hold the new numbers to their floors.

## ONNX

| tokens | `model.onnx` (fp32) | `model_int8.onnx` (weight-only) |
|---|---|---|
| 15 | 1.000000 | 0.999891 |
| 29 | 1.000000 | 0.999854 |
| 45 | 1.000000 | 0.999815 |
| 135 | 1.000000 | 0.999777 |
| 978 | 1.000000 | 0.999453 |
| 1822 | 1.000000 | 0.999324 |
| **mean** | **1.000000** | **0.999686** |

The fp32 build is a pure format conversion and reproduces the torch model **exactly at every length**.
The int8 build is **weight-only** — activations stay float32 — which is why it holds ≥0.9993 where
activation quantization does not (see `scripts/quantize_onnx.py` for the measured alternatives, which
land between 0.88 and 0.41).

Measurement differs from the GGUF path in two deliberate ways:

* **No torch is imported.** `scripts/measure_onnx_parity.py` uses only `onnxruntime`, `tokenizers`, and
  `numpy`, because that is the environment these builds exist for. The anchor is the already-committed
  `torch_reference.json`, so no torch is needed to compare against it. It also asserts that
  tokenizers-only tokenization reproduces the canonical token counts — which is what catches an
  embedded truncation limit or a missing `<eos>` post-processor.
* **Each build is measured in its own process.** `ru_maxrss` is a process-wide high-water mark, so
  measuring two builds in one process makes the second inherit the first's peak. The script forks per
  build, and does the graph-metadata parse in the parent, so `peak_rss_mb` reflects what a consumer
  actually pays.

```bash
python scripts/measure_onnx_parity.py \
    --build fp32=<dir>/model.onnx --build int8=<dir>/model_int8.onnx \
    --tokenizer <dir> --write
```

**Peak memory is not file size.** At 1822 tokens the fp32 build peaks near 2,130 MB and the int8 build
near 1,880 MB — only ~12% apart, because peak is dominated by float32 *activations*, which quantizing
weights does not touch. Capping sequence length is a much stronger lever than quantization.
