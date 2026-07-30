#!/usr/bin/env python3
"""Release-gate checks for amaretto-embed. Runs in CI on every push.

Offline checks (committed files only — deterministic, no downloads):
  * CITATION.cff does not lag behind the newest release tag.
  * every MTEB result JSON parses, and the teacher->student ratios it yields match
    the numbers claimed in the model card (within tolerance).
  * checksums.sha256 is well-formed and covers the expected model-defining files.
  * the committed torch-anchored GGUF and ONNX fidelity meet their floors, and the
    parity evidence files agree with each other and with the committed prompt set.

Online checks, opt-in (each needs network):
  * --check-hf     the published config.json satisfies the invariants that define a
                   correct build: sliding_window == 512 (an effective window of 257,
                   matching the teacher), vocab_size == 60498, 24 layers,
                   bidirectional attention. Also verifies that the published ONNX
                   binaries are the ones parity/onnx_parity.json describes, by
                   comparing their Hub LFS oids (which are sha256) against the
                   hashes recorded at measurement time — no downloads.
  * --check-model  the published model still reproduces the committed reference
                   vectors (also needs sentence-transformers).

Exits non-zero on any failure so a workflow can gate on it.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "AmarettoLabs/amaretto-embed-148m"
ONNX_MODEL_ID = "AmarettoLabs/amaretto-embed-148m-ONNX"
MODEL_DIR = ROOT / "models" / "amaretto-embed-148m"
RESULTS = MODEL_DIR / "results"
CHECKSUMS = MODEL_DIR / "checksums.sha256"

# Card claims: task -> (expected % of teacher, split filter). Tolerance 0.5 pp.
EXPECTED = {
    "BelebeleRetrieval":            (99.8, None),
    "STSBenchmarkMultilingualSTS":  (99.3, None),
    "MassiveIntentClassification":  (97.9, None),
    "CodeSearchNetRetrieval":       (98.7, None),
    "MultiLongDocRetrieval":        (96.4, "test"),   # card reports the test split
}
TOL = 0.5

CHECKSUM_FILES = {
    "model.safetensors", "config.json", "tokenizer.json", "tokenizer.model",
    "tokenizer_config.json", "2_Dense/model.safetensors", "3_Dense/model.safetensors",
}

# GGUF fidelity, ANCHORED AT TORCH (see scripts/measure_gguf_parity.py). Fidelity
# declines with sequence length, so the floors are applied to the WORST length in the
# set (the long-context end) rather than the mean — that is the binding constraint and
# the regime a mean would hide. Floors sit just under the measured values.
PARITY = MODEL_DIR / "parity"
MIN_FIDELITY = {"f16": 0.9999, "Q8_0": 0.998, "Q6_K": 0.995, "Q5_K_M": 0.988}
# how closely the published model must still reproduce the committed reference vectors
REFERENCE_MIN_COS = 0.9999

# ONNX fidelity, same torch anchor and same worst-length rule (see
# scripts/measure_onnx_parity.py). fp32 is a pure format conversion so it must stay
# exact; int8 is WEIGHT-ONLY, which is why its floor can sit this high — quantizing
# activations on this architecture collapses to ~0.4-0.88 (see quantize_onnx.py).
MIN_ONNX_FIDELITY = {"fp32": 0.9999, "int8": 0.999}
# a padded batch must not change a row's embedding — catches a mishandled attention mask
MIN_PADDED_BATCH = 0.999


def mean_main_score(path: Path, split_filter=None) -> float:
    d = json.loads(path.read_text())
    vals = []
    for split, entries in d["scores"].items():
        if split_filter and split != split_filter:
            continue
        for e in entries:
            vals.append(e["main_score"])
    if not vals:
        raise ValueError(f"no scores in {path} (split={split_filter})")
    return sum(vals) / len(vals)


def check_results() -> list:
    fails = []
    for task, (expect, split) in EXPECTED.items():
        teacher = RESULTS / "embeddinggemma" / f"{task}.json"
        student = RESULTS / "amaretto-embed-148m" / f"{task}.json"
        if not teacher.is_file() or not student.is_file():
            fails.append(f"MISSING result JSON for {task}")
            continue
        t, s = mean_main_score(teacher, split), mean_main_score(student, split)
        pct = 100 * s / t
        ok = abs(pct - expect) <= TOL
        print(f"  {task:32s} {pct:6.1f}%  (card {expect}%)  {'OK' if ok else 'MISMATCH'}")
        if not ok:
            fails.append(f"{task}: computed {pct:.1f}% vs card {expect}% (>{TOL}pp)")
    return fails


def check_checksums() -> list:
    if not CHECKSUMS.is_file():
        return [f"MISSING {CHECKSUMS.name}"]
    listed = {}
    fails = []
    for line in CHECKSUMS.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            fails.append(f"malformed checksum line: {line[:60]}")
            continue
        listed[parts[1].strip()] = parts[0]
    missing = CHECKSUM_FILES - set(listed)
    if missing:
        fails.append(f"checksums.sha256 missing entries for: {sorted(missing)}")
    print(f"  checksums.sha256: {len(listed)} files listed"
          f"{'' if not missing else ' — MISSING core entries'}")
    return fails


def check_parity() -> list:
    """Layer 1 (offline): the committed torch-anchored fidelity meets its floors."""
    f = PARITY / "gguf_parity.json"
    if not f.is_file():
        return [f"MISSING {f.name} — run scripts/measure_gguf_parity.py --write"]
    d = json.loads(f.read_text())
    fails = []
    quants = d.get("quants", {})
    if not quants:
        return [f"{f.name} has no quant measurements"]

    # The evidence must describe the CURRENT prompt set. Without this, editing
    # prompts.txt (or extending it) would leave stale measurements silently passing.
    prompts_f = PARITY / "prompts.txt"
    ref_f = PARITY / "torch_reference.json"
    if prompts_f.is_file():
        n_prompts = len([l for l in prompts_f.read_text().splitlines() if l.strip()])
        if len(d.get("token_lengths", [])) != n_prompts:
            fails.append(f"gguf_parity.json covers {len(d.get('token_lengths', []))} "
                         f"prompts but prompts.txt has {n_prompts} — re-run "
                         f"scripts/measure_gguf_parity.py --write")
    if ref_f.is_file():
        ref_lens = json.loads(ref_f.read_text()).get("token_lengths")
        if ref_lens is not None and ref_lens != d.get("token_lengths"):
            fails.append("token_lengths disagree between gguf_parity.json and "
                         "torch_reference.json — the two were measured on different "
                         "prompt sets")
    print(f"  parity: evidence covers {len(d.get('token_lengths', []))} prompts, "
          f"{min(d.get('token_lengths', [0]))}-{max(d.get('token_lengths', [0]))} tokens")
    for q, floor in MIN_FIDELITY.items():
        if q not in quants:
            print(f"  parity: {q:8s} not measured — skipping")
            continue
        per = quants[q]["per_length"]
        worst = min(per, key=lambda e: e["cos"])
        ok = worst["cos"] >= floor
        print(f"  parity: {q:8s} worst {worst['cos']:.4f} @ {worst['tokens']:>4} tok  "
              f"(mean {quants[q]['mean']:.4f}, floor {floor})  "
              f"{'OK' if ok else 'BELOW FLOOR'}")
        if not ok:
            fails.append(f"{q} torch-anchored fidelity {worst['cos']:.4f} at "
                         f"{worst['tokens']} tokens < floor {floor}")
    return fails


def check_version() -> list:
    """CITATION.cff must not lag behind the newest release tag.

    The failure this catches is tagging v1.1.0 while CITATION.cff still says 1.0.0, so
    anyone citing the repo cites the wrong version. Deliberately one-directional:
    CITATION ahead of the newest tag is the normal pre-release state (bump, then tag),
    so only CITATION *behind* a tag fails. Skips quietly where git or tags are absent —
    a shallow CI checkout without tags should not fail the gate.
    """
    import re
    import subprocess

    cff = ROOT / "CITATION.cff"
    if not cff.is_file():
        return ["MISSING CITATION.cff"]
    m = re.search(r'^version:\s*"?([0-9]+(?:\.[0-9]+)*)"?\s*$', cff.read_text(), re.M)
    if not m:
        return ["CITATION.cff has no parseable version field"]
    cff_version = m.group(1)

    def parse(v):
        return tuple(int(x) for x in v.split("."))

    try:
        out = subprocess.run(["git", "tag", "--list", "v*"], cwd=ROOT,
                             capture_output=True, text=True, timeout=15)
        tags = [t.strip().lstrip("v") for t in out.stdout.split() if t.strip()]
        tags = [t for t in tags if re.fullmatch(r"[0-9]+(\.[0-9]+)*", t)]
    except Exception as e:
        print(f"  version: CITATION.cff {cff_version} (git tags unavailable: "
              f"{type(e).__name__}) — skipping tag comparison")
        return []

    if not tags:
        print(f"  version: CITATION.cff {cff_version} (no release tags found) OK")
        return []
    newest = max(tags, key=parse)
    ok = parse(cff_version) >= parse(newest)
    print(f"  version: CITATION.cff {cff_version}, newest tag v{newest}  "
          f"{'OK' if ok else 'CITATION LAGS TAG'}")
    if not ok:
        return [f"CITATION.cff says {cff_version} but tag v{newest} exists — bump "
                f"CITATION.cff before or with the tag"]
    return []


def check_onnx_parity() -> list:
    """Layer 1 (offline): the committed ONNX fidelity meets its floors.

    Same evidence-staleness guards as check_parity(): if prompts.txt changes without
    re-measuring, old numbers would otherwise keep passing.
    """
    f = PARITY / "onnx_parity.json"
    if not f.is_file():
        return [f"MISSING {f.name} — run scripts/measure_onnx_parity.py --write"]
    d = json.loads(f.read_text())
    builds = d.get("builds", {})
    if not builds:
        return [f"{f.name} has no build measurements"]

    fails = []
    prompts_f = PARITY / "prompts.txt"
    ref_f = PARITY / "torch_reference.json"
    if prompts_f.is_file():
        n_prompts = len([l for l in prompts_f.read_text().splitlines() if l.strip()])
        if len(d.get("token_lengths", [])) != n_prompts:
            fails.append(f"onnx_parity.json covers {len(d.get('token_lengths', []))} "
                         f"prompts but prompts.txt has {n_prompts} — re-run "
                         f"scripts/measure_onnx_parity.py --write")
    if ref_f.is_file():
        ref_lens = json.loads(ref_f.read_text()).get("token_lengths")
        if ref_lens is not None and ref_lens != d.get("token_lengths"):
            fails.append("token_lengths disagree between onnx_parity.json and "
                         "torch_reference.json — measured on different prompt sets")

    for label, floor in MIN_ONNX_FIDELITY.items():
        if label not in builds:
            print(f"  onnx: {label:6s} not measured — skipping")
            continue
        b = builds[label]
        worst = min(b["per_length"], key=lambda e: e["cos"])
        ok = worst["cos"] >= floor
        print(f"  onnx: {label:6s} worst {worst['cos']:.6f} @ {worst['tokens']:>4} tok  "
              f"(floor {floor}, {b['size_mb']} MB, "
              f"{'portable' if b.get('portable') else 'onnxruntime-only'})  "
              f"{'OK' if ok else 'BELOW FLOOR'}")
        if not ok:
            fails.append(f"ONNX {label} fidelity {worst['cos']:.6f} at "
                         f"{worst['tokens']} tokens < floor {floor}")
        pad = b.get("padded_batch_worst")
        if pad is not None and pad < MIN_PADDED_BATCH:
            fails.append(f"ONNX {label}: padding changes the result "
                         f"(worst {pad:.6f} < {MIN_PADDED_BATCH}) — attention mask "
                         f"is not being honoured")
    return fails


def check_torch_reference() -> list:
    """Layer 2 (online): the PUBLISHED model still reproduces the committed vectors.

    Catches silent changes to the published weights or tokenizer: any such change
    shifts the embeddings and fails here.
    """
    import numpy as np
    from sentence_transformers import SentenceTransformer

    ref_f = PARITY / "torch_reference.json"
    prompts_f = PARITY / "prompts.txt"
    if not ref_f.is_file() or not prompts_f.is_file():
        return ["MISSING parity/torch_reference.json or parity/prompts.txt"]
    ref = json.loads(ref_f.read_text())
    prompts = [l for l in prompts_f.read_text().splitlines() if l.strip()]

    fails = []
    # zip() would silently truncate to the shorter list, under-checking without failing.
    if len(ref["embeddings"]) != len(prompts):
        return [f"torch_reference.json has {len(ref['embeddings'])} vectors but "
                f"prompts.txt has {len(prompts)} prompts — re-run "
                f"scripts/measure_gguf_parity.py --write"]
    if ref.get("model") != MODEL_ID:
        fails.append(f"torch_reference.json was generated for {ref.get('model')!r}, "
                     f"but this gate validates {MODEL_ID!r}")

    model = SentenceTransformer(ref["model"])
    got = model.encode(prompts, normalize_embeddings=True)
    for i, (want, have) in enumerate(zip(ref["embeddings"], got)):
        a = np.asarray(want, dtype=np.float64); a /= np.linalg.norm(a)
        b = np.asarray(have, dtype=np.float64); b /= np.linalg.norm(b)
        c = float(a @ b)
        ok = c >= REFERENCE_MIN_COS
        print(f"  reference: prompt {i} ({ref['token_lengths'][i]:>3} tok) "
              f"cos {c:.6f}  {'OK' if ok else 'DRIFTED'}")
        if not ok:
            fails.append(f"published model drifted from reference on prompt {i}: "
                         f"cos {c:.6f} < {REFERENCE_MIN_COS}")
    return fails


def check_onnx_published() -> list:
    """The PUBLISHED ONNX binaries are the ones the committed evidence describes.

    Uses the Hub tree API, which reports each LFS file's sha256 as its oid — so this
    closes the loop between parity/onnx_parity.json and the published bytes without
    downloading ~900 MB. Catches a rebuild being uploaded without re-measuring, which
    would otherwise leave the fidelity table describing files that no longer exist.
    """
    from huggingface_hub import HfApi

    f = PARITY / "onnx_parity.json"
    if not f.is_file():
        return [f"MISSING {f.name} — run scripts/measure_onnx_parity.py --write"]
    builds = json.loads(f.read_text()).get("builds", {})
    expected = {b["file"]: b.get("sha256") for b in builds.values()}
    if not expected:
        return [f"{f.name} has no builds to check"]
    if any(v is None for v in expected.values()):
        return [f"{f.name} predates sha256 recording — re-run "
                f"scripts/measure_onnx_parity.py --write"]

    published = {}
    for entry in HfApi().list_repo_tree(ONNX_MODEL_ID, recursive=True):
        lfs = getattr(entry, "lfs", None)
        if lfs is not None:                      # non-LFS files have no sha256 here
            published[entry.path] = lfs.sha256

    fails = []
    for name, want in expected.items():
        got = published.get(name)
        if got is None:
            fails.append(f"{ONNX_MODEL_ID}: {name} not published as an LFS file "
                         f"(published LFS files: {sorted(published)})")
            continue
        ok = got == want
        print(f"  ONNX repo: {name:20s} {'OK' if ok else 'HASH MISMATCH'}  {got[:16]}")
        if not ok:
            fails.append(f"{ONNX_MODEL_ID}: {name} published sha256 {got[:16]}… does not "
                         f"match the measured {want[:16]}… in onnx_parity.json — the "
                         f"published file was rebuilt without re-measuring")
    return fails


def check_hf() -> list:
    from huggingface_hub import hf_hub_download
    cfg = json.loads(Path(hf_hub_download(
        MODEL_ID, "config.json")).read_text())
    checks = {
        "sliding_window == 512":        cfg.get("sliding_window") == 512,
        "vocab_size == 60498":          cfg.get("vocab_size") == 60498,
        "num_hidden_layers == 24":      cfg.get("num_hidden_layers") == 24,
        "use_bidirectional_attention":  cfg.get("use_bidirectional_attention") is True,
    }
    fails = []
    for name, ok in checks.items():
        print(f"  HF config: {name:32s} {'OK' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"published config.json: {name} failed")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-hf", action="store_true",
                    help="also assert the published config.json invariants (needs network)")
    ap.add_argument("--check-model", action="store_true",
                    help="also re-encode the prompt set with the PUBLISHED model and assert "
                         "it still matches the committed reference vectors "
                         "(needs network + sentence-transformers)")
    args = ap.parse_args()

    fails = []
    print("release version:")
    fails += check_version()
    print("results match the model card:")
    fails += check_results()
    print("checksums:")
    fails += check_checksums()
    print("GGUF fidelity (torch-anchored):")
    fails += check_parity()
    print("ONNX fidelity (torch-anchored):")
    fails += check_onnx_parity()
    if args.check_hf:
        print("published HF config:")
        fails += check_hf()
        print("published ONNX binaries match the committed evidence:")
        fails += check_onnx_published()
    if args.check_model:
        print("published model vs committed reference vectors:")
        fails += check_torch_reference()

    if fails:
        print("\nFAILED:")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("\nAll release-gate checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
