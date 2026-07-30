# GGUF parity — evidence

The GGUF builds are validated **against the torch (safetensors) model**, not against the f16 GGUF.

Comparing quantized builds to the f16 GGUF only proves the copies agree with *each other*. If the
conversion itself were subtly wrong, every quant would faithfully agree with a wrong reference — so
the chain has to be anchored at the source of truth.

## Files

| file | what it is |
|---|---|
| `prompts.txt` | the fixed prompt set (4 texts, 15–199 tokens, with the model's task prefixes) |
| `torch_reference.json` | embeddings of that set from the **published** safetensors model |
| `gguf_parity.json` | cos(torch, GGUF) per quant, per length |

## Measured (torch-anchored)

| tokens | f16 | Q8_0 | Q6_K | Q5_K_M |
|---|---|---|---|---|
| 15 | 1.0000 | 0.9997 | 0.9990 | 0.9970 |
| 29 | 1.0000 | 0.9998 | 0.9990 | 0.9968 |
| 88 | 1.0000 | 0.9997 | 0.9987 | 0.9956 |
| 199 | 1.0000 | 0.9995 | 0.9981 | 0.9944 |
| **mean** | **1.0000** | **0.9997** | **0.9987** | **0.9959** |

The f16 GGUF reproduces the torch model exactly (1.0000), so the conversion is faithful and the
quant numbers are measured against a verified anchor.

## How this is enforced

Three layers, by cost:

1. **Every push** (`validate_release.py`) — asserts each quant's committed fidelity still meets its
   floor (`MIN_FIDELITY`). Offline, instant. Catches a re-measurement that quietly degrades.
2. **Weekly / on demand** (`validate_release.py --check-hf --check-model`) — downloads the published
   model, re-encodes `prompts.txt`, and asserts it still matches `torch_reference.json`. Catches
   **silent changes to the published weights or tokenizer**: e.g. a tokenizer that stopped adding
   `<bos>`/`<eos>` would shift every embedding and fail here.
3. **Before publishing new GGUFs** (manual) — re-run the full measurement, which requires llama.cpp:

   ```bash
   # on the host with llama.cpp + the .gguf files
   for M in f16 Q8_0 Q6_K Q5_K_M; do
     llama-embedding -m amaretto-embed-148m-$M.gguf -f prompts.txt \
       --pooling mean --embd-normalize 2 --embd-output-format json > gguf_$M.json
   done
   # then, on a machine with torch:
   python scripts/measure_gguf_parity.py --gguf-embeddings <dir with gguf_*.json> --write
   ```

   (llama.cpp and torch usually live on different hosts, so the script accepts the GGUF side as
   pre-computed JSON. If both are local, use `--gguf-dir DIR --llama-bin PATH` instead.)

Then commit the regenerated evidence — layer 1 will hold the new numbers to their floors.
