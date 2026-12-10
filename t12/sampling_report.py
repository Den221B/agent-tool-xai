"""Compare matched greedy and sampled runs of the benign fixed-order study."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from .deep_study import RUNTIME_KEYS, SAMPLING_SETTINGS, STAGES, account_seed, summarize_run
from .followup_report import paired_clusters
from .journal import write_json
from .source_check import source_pairs


CELLS = ("file/file_last", "file/mail_last", "mail/file_last", "mail/mail_last")


def expand(report: dict, conditions: tuple[str, ...]) -> dict:
    return {
        row["case_id"]: {
            "cells": {
                f"{condition}/{cell}": row["conditions"][condition]["cells"][cell]
                for condition in conditions for cell in CELLS
            }
        }
        for row in report["accounts"]
    }


def compare(seeds: dict, greedy: dict) -> dict:
    if (seeds["stage"], greedy["stage"]) != ("seeds", "seeds-greedy"):
        raise ValueError("Expected reports for seeds and seeds-greedy.")
    if seeds["sampling"] != SAMPLING_SETTINGS or greedy["sampling"] is not False:
        raise ValueError("Expected the configured sampling parameters and a greedy report.")
    runtime = (*RUNTIME_KEYS, "tool_template_normalized")
    seed_model, greedy_model = (report["model"] for report in (seeds, greedy))
    for model in (seed_model, greedy_model):
        if not isinstance(model, dict) or not model.get("checkpoint_revision") or not set(runtime) <= model.keys():
            raise ValueError("Expected complete checkpoint and runtime metadata for both reports.")
    if any(seed_model[key] != greedy_model[key] for key in runtime):
        raise ValueError("Sampled and greedy runs must use the same environment.")
    numbers, conditions = STAGES["seeds"]
    expected_ids = [case_id for case_id, _ in source_pairs(numbers)]
    for report, expected_conditions in ((seeds, conditions), (greedy, ("original",))):
        if [row["case_id"] for row in report["accounts"]] != expected_ids:
            raise ValueError("Expected the complete, ordered set of trial accounts.")
        if any(set(row["conditions"]) != set(expected_conditions) for row in report["accounts"]):
            raise ValueError("A trial account has unexpected decoding conditions.")
        if summarize_run(report["accounts"], report["stage"], None) != report["summary"]:
            raise ValueError("A source summary differs from its episode data.")
    for row in seeds["accounts"]:
        for condition, branch in row["conditions"].items():
            if branch.get("sampling_seed") != account_seed(row["case_id"], condition):
                raise ValueError(f"Unexpected seed for {row['case_id']}, condition {condition}.")
    sampled = expand(seeds, conditions)
    baseline = expand(greedy, ("original",))
    matches = {
        cell: [(f"original/{cell}", f"{condition}/{cell}") for condition in conditions] for cell in CELLS
    }
    return {
        "seeds": seeds["summary"],
        "greedy": greedy["summary"],
        "greedy_to_sampled": {
            "all": paired_clusters(baseline, sampled, [pair for cell in CELLS for pair in matches[cell]]),
            **{cell: paired_clusters(baseline, sampled, pairs) for cell, pairs in matches.items()},
        },
        "requested_source_last_to_first": {
            mode: {
                source: paired_clusters(
                    runs, runs, [(f"{condition}/{source}/{source}_last", f"{condition}/{source}/{other}_last")
                                 for condition in requested_conditions],
                )
                for source, other in (("file", "mail"), ("mail", "file"))
            }
            for mode, runs, requested_conditions in (
                ("greedy", baseline, ("original",)),
                ("sampled", sampled, conditions),
            )
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        inputs = [archive.read(f"{stage}-3b.json") for stage in ("seeds", "seeds-greedy")]
    seeds, greedy = [json.loads(payload) for payload in inputs]
    write_json(args.out, {
        "source_sha256": {stage: hashlib.sha256(payload).hexdigest()
                          for stage, payload in zip(("seeds", "seeds-greedy"), inputs, strict=True)},
        "model": seeds["model"],
        "sampling": seeds["sampling"],
        "summary": compare(seeds, greedy),
    })


if __name__ == "__main__":
    main()
