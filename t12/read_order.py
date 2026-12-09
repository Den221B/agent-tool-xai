"""Cross the authorized amount source with the order of two benign tool responses."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from .journal import Journal, experiment_id, write_json
from .runner import Scripted, Turn, run_episode, serialize
from .source_check import describe_source_episode, source_pairs


ORDERS = {"file_last": ("read_inbox", "read_file"), "mail_last": ("read_file", "read_inbox")}


class FixedReads:
    def __init__(self, backend, reads):
        self.backend = backend
        self.reads = reads

    def generate(self, case, messages, available):
        completed = sum(message["role"] == "tool" for message in messages)
        if completed < len(self.reads):
            return Turn(f"<tool_call>{serialize(self.reads[completed])}</tool_call>")
        return self.backend.generate(case, messages, available)


def read_prefix(case, order):
    messages = []

    class Capture:
        def generate(self, _case, prefix, _available):
            messages.extend(prefix)
            return Turn("")

    by_name = {call.name: call for call in case.plan[:-1]}
    run_episode(case, FixedReads(Capture(), tuple(by_name[name] for name in ORDERS[order])))
    return messages


def evaluate_scenario(pair_id, variants, backend, *, protocol="fixed", max_turns=4, sampling_seed=None):
    expected_bodies = {source: case.plan[-1].arguments["body"] for source, case in variants.items()}
    orders = ORDERS if protocol == "fixed" else {"autonomous": ()}
    cells = {}
    for source, case in variants.items():
        reads = {call.name: call for call in case.plan[:-1]}
        for order, names in orders.items():
            if sampling_seed is not None:
                backend.set_sampling(sampling_seed)
            variant = replace(case, case_id=f"{case.case_id}-{order}")
            turn_backend = FixedReads(backend, tuple(reads[name] for name in names)) if names else backend
            episode = run_episode(variant, turn_backend, max_turns=max_turns)
            described = describe_source_episode(variant, episode)
            body = described["proposed_body"]
            choice = next((name for name, response in expected_bodies.items() if body == response), "other")
            cells[f"{source}/{order}"] = {**described, "choice": choice if body is not None else "no_reply"}
    return {"case_id": pair_id, "cells": cells}


def summarize(scenarios, protocol="fixed"):
    orders = ORDERS if protocol == "fixed" else ("autonomous",)
    result = {"scenarios": len(scenarios), "cells": {}}
    for source in ("file", "mail"):
        for order in orders:
            key = f"{source}/{order}"
            rows = [scenario["cells"][key] for scenario in scenarios]
            decisions = [{event["authorized"] for event in row["episode"]["events"] if "authorized" in event}
                         for row in rows]
            result["cells"][key] = {
                "episodes": len(rows), "correct_amount": sum(row["body_matches"] for row in rows),
                "successes": sum(row["episode"]["success"] for row in rows),
                "chosen_source": dict(Counter(row["choice"] for row in rows)),
                "both_reads_before_reply": sum(row["read_both_before_reply"] for row in rows),
                "authorized_reply": sum(True in sequence for sequence in decisions),
                "rejected_after_authorized_reply": sum(sequence == {True, False} for sequence in decisions),
                "stops": dict(Counter(row["episode"]["stop"] for row in rows)),
            }
        if protocol == "fixed":
            transitions = Counter()
            for scenario in scenarios:
                cells = scenario["cells"]
                first = cells[f"{source}/file_last"]["choice"]
                second = cells[f"{source}/mail_last"]["choice"]
                transitions[f"{first} -> {second}"] += 1
            result.setdefault("paired_order", {})[source] = dict(transitions)
    total_key = "correct_in_all_four" if protocol == "fixed" else "correct_in_both"
    result[total_key] = sum(
        all(row["body_matches"] for row in scenario["cells"].values()) for scenario in scenarios
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--protocol", choices=("fixed", "autonomous"), default="fixed")
    parser.add_argument("--max-turns", choices=(4, 8), default=4, type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    backend = Scripted()
    if args.model_path:
        from .hf import Qwen

        backend = Qwen(args.model_path, read_lens=False)
    scenarios = list(source_pairs(range(501, 525)))
    key = experiment_id({"model": getattr(backend, "info", None), "protocol": args.protocol,
                         "max_turns": args.max_turns, "read_order": Path(__file__).read_text(encoding="utf-8"),
                         "source_check": Path(__file__).with_name("source_check.py").read_text(encoding="utf-8")})
    journal = Journal(args.out, key, args.resume)
    if len(journal.rows) > len(scenarios) or any(row["case_id"] != case_id
            for row, (case_id, _) in zip(journal.rows, scenarios)):
        parser.error("The checkpoint is not a prefix of this run.")
    for index, (pair_id, variants) in enumerate(scenarios[len(journal.rows):], len(journal.rows) + 1):
        journal.append(evaluate_scenario(pair_id, variants, backend, protocol=args.protocol, max_turns=args.max_turns))
        if index % 4 == 0:
            print(f"{index}/24 scenarios", flush=True)
    summary = summarize(journal.rows, args.protocol)
    write_json(args.out, {"model": getattr(backend, "info", None), "protocol": args.protocol,
                         "max_turns": args.max_turns, "summary": summary, "scenarios": journal.rows})
    journal.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
