#!/usr/bin/env python3
"""Release-gate checks for amaretto-embed. Runs in CI on every push.

Offline checks (committed files only — deterministic, no downloads):
  * every MTEB result JSON parses, and the teacher->student ratios it yields match
    the numbers claimed in the model card (within tolerance).
  * checksums.sha256 is well-formed and covers the expected model-defining files.

Optional online check (--check-hf, needs network):
  * the published config.json satisfies the invariants that define a correct build:
    sliding_window == 512 (effective 257, matching the teacher), vocab_size == 60498,
    24 layers, bidirectional attention.

Exits non-zero on any failure so a workflow can gate on it.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "models" / "amaretto-embed-148m" / "results"
CHECKSUMS = ROOT / "models" / "amaretto-embed-148m" / "checksums.sha256"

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


def check_hf() -> list:
    from huggingface_hub import hf_hub_download
    cfg = json.loads(Path(hf_hub_download(
        "AmarettoLabs/amaretto-embed-148m", "config.json")).read_text())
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
    args = ap.parse_args()

    fails = []
    print("results match the model card:")
    fails += check_results()
    print("checksums:")
    fails += check_checksums()
    if args.check_hf:
        print("published HF config:")
        fails += check_hf()

    if fails:
        print("\nFAILED:")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("\nAll release-gate checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
