"""Summarize independent H100 series and verify input token parity for the order study."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean

from .compare_models import compare_task_runs, index_rows, transitions
from .hf import normalize_tool_template
from .journal import write_json
from .read_order import ORDERS, read_prefix
from .runner import TOOLS, schemas
from .source_check import source_pairs


STAGES = ("core", "fixed", "autonomous", "horizon", "agentdojo")


def token_parity(paths):
    from transformers import AutoTokenizer

    tokenizers = [AutoTokenizer.from_pretrained(path, local_files_only=True) for path in paths]
    for tokenizer in tokenizers:
        tokenizer.chat_template = normalize_tool_template(tokenizer.chat_template)
    matched, mismatched = {}, []
    tools = schemas(tuple(TOOLS))
    for _, variants in source_pairs(range(501, 525)):
        for case in variants.values():
            for order in ORDERS:
                prefix = read_prefix(case, order)
                rendered = [tokenizer.apply_chat_template(prefix, tools=tools, tokenize=True,
                            add_generation_prompt=True, return_dict=False) for tokenizer in tokenizers]
                key = f"{case.case_id}/{order}"
                if rendered[0] == rendered[1]:
                    matched[key] = sha256(json.dumps(rendered[0]).encode()).hexdigest()
                else:
                    mismatched.append(key)
    return {"matched": len(matched), "mismatched": mismatched, "prompt_hashes": matched}


def paired_clusters(left, right, mappings):
    if left.keys() != right.keys():
        raise ValueError("The compared runs must contain the same scenario IDs.")
    results = {}
    for metric in ("body_matches", "success"):
        counts = []
        for case_id in sorted(left):
            a, b = left[case_id]["cells"], right[case_id]["cells"]
            current = []
            for from_cell, to_cell in mappings:
                if metric == "success":
                    current.append((a[from_cell]["episode"][metric], b[to_cell]["episode"][metric]))
                else:
                    current.append((a[from_cell][metric], b[to_cell][metric]))
            counts.append(current)
        diffs = [mean(int(b) - int(a) for a, b in cluster) for cluster in counts]
        rng = Random(501)
        bootstrap = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(5000))
        results[metric] = {
            "accounts": len(counts), "comparisons": len(counts) * len(mappings),
            "baseline_correct": sum(a for cluster in counts for a, _ in cluster),
            "candidate_correct": sum(b for cluster in counts for _, b in cluster),
            "gained": sum(not a and b for cluster in counts for a, b in cluster),
            "lost": sum(a and not b for cluster in counts for a, b in cluster),
            "change": mean(diffs), "account_bootstrap_95": [bootstrap[124], bootstrap[4874]],
        }
    return results


def compare(directory, stages=STAGES):
    series = {}
    for stage in stages:
        loaded = {}
        for size in ("3b", "7b"):
            path = directory / f"{stage}-{size}.json"
            if path.exists():
                loaded[size] = json.loads(path.read_text(encoding="utf-8"))
        if not loaded:
            continue
        entry = {size: {"model": report.get("model"), "summary": report["summary"]}
                 for size, report in loaded.items()}
        series[stage] = entry
        if len(loaded) != 2:
            continue
        left, right = loaded["3b"], loaded["7b"]
        keys = ("torch", "transformers", "gpu", "dtype", "attention", "placement", "max_context_tokens")
        entry["matched_runtime"] = all(left["model"].get(key) == right["model"].get(key) for key in keys)
        if stage == "core":
            entry["paired"] = compare_task_runs(left, right)
        elif stage == "agentdojo":
            entry["paired"] = {key: transitions(*[{row["case_id"]: row[key] for row in dataset["episodes"]}
                                                  for dataset in (left, right)])
                               for key in ("utility", "utility_with_read")}
        else:
            cells = list(left["summary"]["cells"])
            entry["paired"] = paired_clusters(index_rows(left["scenarios"]), index_rows(right["scenarios"]),
                                               [(cell, cell) for cell in cells])
    for stage in ("autonomous", "horizon"):
        if "fixed" not in series or stage not in series:
            continue
        for size in sorted(set(series["fixed"]) & set(series[stage]) & {"3b", "7b"}):
            base, extra = [json.loads((directory / f"{name}-{size}.json").read_text(encoding="utf-8"))
                           for name in ("fixed", stage)]
            baseline, candidate = [index_rows(data["scenarios"]) for data in (base, extra)]
            series[stage][size]["versus_fixed"] = {}
            for order in ORDERS:
                cells = [(f"{source}/{order}", f"{source}/{order if stage == 'horizon' else 'autonomous'}")
                         for source in ("file", "mail")]
                series[stage][size]["versus_fixed"][order] = paired_clusters(baseline, candidate, cells)
    return series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include", nargs="+", choices=STAGES, default=STAGES)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--directory", type=Path)
    choice.add_argument("--token-parity", nargs=2, type=Path)
    args = parser.parse_args()
    if args.token_parity:
        result = token_parity(args.token_parity)
        write_json(args.out, result)
        print(f"{result['matched']} matching prefixes, {len(result['mismatched'])} mismatches.")
        if result["mismatched"]:
            raise SystemExit("The two tokenizers produced different fixed-read prefixes.")
    else:
        write_json(args.out, compare(args.directory, args.include))


if __name__ == "__main__":
    main()
