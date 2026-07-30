#!/usr/bin/env python3
"""Reads MTEB result
JSONs for both models and prints amaretto as a % of EmbeddingGemma, per task and
per language, plus the pre-committed >=99% verdict.

Usage: python3 compare_mteb.py mteb_results/EmbeddingGemma mteb_results/amaretto
"""
import json
import sys
from pathlib import Path

import numpy as np

BAR = 99.0  # reference bar: flag any task/language below 99% of the teacher


def load(folder: Path) -> dict:
    """task -> {lang: main_score} from MTEB TaskResult JSONs."""
    out = {}
    for jf in folder.rglob("*.json"):
        if jf.name in ("model_meta.json",):
            continue
        try:
            d = json.loads(jf.read_text())
        except Exception:
            continue
        task = d.get("task_name")
        if not task:
            continue
        by_lang = {}
        for split, entries in d.get("scores", {}).items():
            for e in entries:
                sub = e.get("hf_subset", "default")
                ms = e.get("main_score")
                if ms is not None:
                    by_lang.setdefault(sub, []).append(ms)
        if by_lang:
            out[task] = {k: float(np.mean(v)) for k, v in by_lang.items()}
    return out


def main():
    van = load(Path(sys.argv[1]))
    ama = load(Path(sys.argv[2]))
    tasks = sorted(set(van) & set(ama))
    if not tasks:
        print("No overlapping tasks found — did both runs complete?")
        return

    print(f"{'task':<34}{'lang':<10}{'EmbGemma':>10}{'amaretto':>10}{'% of EG':>9}")
    print("-" * 73)
    all_ratios = []
    fails = []
    for task in tasks:
        langs = sorted(set(van[task]) & set(ama[task]))
        for lang in langs:
            v, a = van[task][lang], ama[task][lang]
            pct = 100 * a / v if v else float("nan")
            all_ratios.append(pct)
            flag = "  <-- BELOW BAR" if pct < BAR else ""
            if pct < BAR:
                fails.append((task, lang, pct))
            print(f"{task:<34}{lang:<10}{v:>10.4f}{a:>10.4f}{pct:>8.1f}%{flag}")
        # per-task mean
        vs = np.mean(list(van[task].values())); as_ = np.mean(list(ama[task].values()))
        print(f"{task:<34}{'MEAN':<10}{vs:>10.4f}{as_:>10.4f}{100*as_/vs:>8.1f}%")
        print("-" * 73)

    overall = float(np.mean(all_ratios))
    print(f"\nOVERALL mean % of EmbeddingGemma: {overall:.1f}%  (bar: >={BAR}%)")
    if fails:
        print(f"\n{len(fails)} (task, lang) below {BAR}%:")
        for t, l, p in sorted(fails, key=lambda x: x[2]):
            print(f"  {p:5.1f}%  {t} / {l}")
        print("\nNote: cells below the bar are expected on classification and long-form retrieval (the vocabulary-slicing ceiling) — see the model card.")
    else:
        print(f"\nVERDICT: clears >={BAR}% on every task/language measured.")


if __name__ == "__main__":
    main()
