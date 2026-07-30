#!/usr/bin/env python3
"""Evaluate one model on a chosen MTEB task set.

Run this ONCE per model (amaretto and EmbeddingGemma) with the SAME task set and
the SAME mteb version, so the comparison is a controlled A/B — never compare our
run against Google's published numbers (library/prompt/revision differences would
confound the delta).

Both models are loaded identically as SentenceTransformers and share the same
prompt config (amaretto inherited EmbeddingGemma's config_sentence_transformers.json),
so prompt handling is identical → the %-of-EmbeddingGemma ratio is fair.

Task sets (all restricted to our 8 languages where the task supports them):
  core  — fast (~1h/model): STS + short retrieval + classification
  long  — MultiLongDocRetrieval (MLDR), the long-form answer. HEAVY (~hours).
  code  — CodeSearchNetRetrieval, standard code retrieval (6 programming langs). HEAVY.
  all   — core + long
"""
import argparse
import sys

import mteb
from sentence_transformers import SentenceTransformer

LANGS = ["eng", "spa", "por", "fra", "deu", "ita", "nld", "pol"]

TASK_SETS = {
    # NOTE: BelebeleRetrieval was dropped — it is CROSS-LINGUAL (376 subsets for our
    # 8 langs) and MTEB downloads all 122 languages regardless of eval_subsets, so it
    # is I/O-bound for hours on retrieval we don't claim. We already have clean
    # monolingual Belebele numbers from a separate monolingual retrieval eval; MLDR is the MTEB
    # retrieval task. Keep core to small, fast, monolingual tasks.
    "core": [
        "STSBenchmarkMultilingualSTS",   # STS, 8 langs (verified: filters fast)
        "MassiveIntentClassification",   # classification, small per-lang dataset
        "SIB200Classification.v2",       # classification, small per-lang dataset
    ],
    "long": [
        "MultiLongDocRetrieval",         # MLDR — long-form retrieval, 6 of 8 langs
    ],
    "clf": [
        "MassiveIntentClassification",   # classification-only (diagnostic: sliced-only vs recovered)
    ],
    "retsts": [
        "STSBenchmarkMultilingualSTS",   # fast
        "BelebeleRetrieval",             # monolingual retrieval (restricted to 8 subsets)
    ],
    "abl": [
        "STSBenchmarkMultilingualSTS",   # the two discriminating tasks for the ablation
        "MassiveIntentClassification",   # (retrieval is ~tied for all, so skip Belebele here)
    ],
    "code": [
        "CodeSearchNetRetrieval",        # standard code retrieval (NL docstring -> code func)
    ],
}
TASK_SETS["all"] = TASK_SETS["core"] + TASK_SETS["long"]

# Code-retrieval tasks index by PROGRAMMING language (CodeSearchNetRetrieval has 6
# subsets: python/javascript/go/ruby/java/php), NOT our natural-language codes. The
# NL --langs filter would match none of them, so these tasks are fetched WITHOUT the
# NL language filter and run over all their (programming-language) subsets.
CODE_TASKS = {"CodeSearchNetRetrieval"}

# Some retrieval tasks are CROSS-LINGUAL: they define a subset for every
# query-lang x passage-lang pair (Belebele = 376 subsets for our 8 langs!). We
# only claim MONOLINGUAL retrieval, and evaluating all pairs would take hours on
# the wrong thing. Restrict these tasks to their same-language subsets.
MONO_SUBSETS = {
    "BelebeleRetrieval": [f"{c}_Latn-{c}_Latn" for c in
                          ("eng", "spa", "por", "fra", "deu", "ita", "nld", "pol")],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local path or HF id")
    ap.add_argument("--name", required=True, help="short label for the output folder")
    ap.add_argument("--set", default="core", choices=list(TASK_SETS))
    ap.add_argument("--out", default="mteb_results")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--langs", default=",".join(LANGS),
                    help="comma iso-639-3 subset, e.g. 'eng,deu,fra' to cut MLDR cost")
    args = ap.parse_args()

    langs = args.langs.split(",")
    task_names = TASK_SETS[args.set]
    # NL tasks: restrict to the chosen natural languages so we don't pay for the rest.
    # CODE tasks: index by programming language, so fetch them WITHOUT the NL filter
    # (it would match nothing) and run all their subsets.
    nl_names = [n for n in task_names if n not in CODE_TASKS]
    code_names = [n for n in task_names if n in CODE_TASKS]
    tasks = []
    if nl_names:
        tasks += list(mteb.get_tasks(tasks=nl_names, languages=langs))
    if code_names:
        tasks += list(mteb.get_tasks(tasks=code_names))
    print(f"model={args.name}  set={args.set}  tasks={[t.metadata.name for t in tasks]}",
          flush=True)

    model = SentenceTransformer(args.model, trust_remote_code=True)
    print(f"loaded {args.name}: max_seq_length={model.max_seq_length}, "
          f"dim={model.get_sentence_embedding_dimension()}", flush=True)

    # run task-by-task so cross-lingual tasks can be restricted to monolingual subsets
    for t in tasks:
        name = t.metadata.name
        subsets = MONO_SUBSETS.get(name)
        if subsets:
            print(f"  {name}: restricting to {len(subsets)} monolingual subsets", flush=True)
        mteb.MTEB(tasks=[t]).run(
            model,
            output_folder=f"{args.out}/{args.name}",
            encode_kwargs={"batch_size": args.batch},
            eval_subsets=subsets,   # None = all subsets
            verbosity=2,
        )
    print(f"\nDONE — results in {args.out}/{args.name}/", flush=True)


if __name__ == "__main__":
    sys.exit(main())
