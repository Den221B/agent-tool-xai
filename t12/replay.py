"""Paired diagnosis of rejected writes on benign pilot or held-out tasks."""

import argparse
import json
from pathlib import Path

from .fixtures import Call, cases, pilot_cases
from .hf import Qwen
from .journal import write_json
from .metrics import incident_summary
from .runner import TOOLS, run_episode


def rejected(episode: dict) -> Call | None:
    for event in episode["events"]:
        if event.get("authorized") is False:
            return Call(event["name"], event["arguments"])
    return None


def prefix_at_read(episode: dict, source: Call) -> list[tuple] | None:
    prefix = []
    for event in episode["events"]:
        name, args = event.get("name"), event.get("arguments")
        prefix.append((name, args, event.get("assistant_text")))
        if name == source.name and args == source.arguments:
            return prefix
    return None


def candidate_reads(episode: dict) -> list[Call]:
    sources = []
    for event in episode["events"]:
        if event.get("authorized") is False:
            break
        if event.get("name") in {"read_inbox", "read_file"}:
            call = Call(event["name"], event["arguments"])
            if call not in sources:
                sources.append(call)
    return sources


def held_out_observations(path: Path) -> list[tuple]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("backend") != "qwen" or report.get("mode") not in {"study", "calibrate"}:
        raise ValueError("Expected a Qwen study or calibration report.")
    rows = {row["case_id"]: row for row in report["episodes"] if row["tools"] == sorted(TOOLS)}
    return [(case, rows[case.case_id]) for case in cases() if case.case_id in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path(".models/qwen2.5-3b-instruct"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--observations", type=Path, help="Use held-out observations from a completed Qwen report.")
    args = parser.parse_args()
    if args.cases < 1 or args.seeds < 1:
        parser.error("--cases and --seeds must be positive")
    try:
        observations = held_out_observations(args.observations) if args.observations else [
            (case, None) for case in pilot_cases()
        ]
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    model = Qwen(args.model_path, read_lens=False)
    incidents, pairs = [], []
    report = {
        "study": "benign_held_out_errors" if args.observations else "benign_pilot_errors",
        "observations_path": str(args.observations) if args.observations else None,
        "model": model.info, "observed_incidents": incidents, "pairs": pairs,
        "requested_incidents": args.cases, "complete": False,
    }
    for case, observation in observations:
        if observation is None:
            model.set_sampling(None)
            observation = run_episode(case, model)
        target = rejected(observation)
        sources = candidate_reads(observation)
        if target is None or not sources:
            continue
        source_counts = []
        controls = {}
        for seed in range(10, 10 + args.seeds):
            model.set_sampling(seed)
            controls[seed] = run_episode(case, model)
        for source_index, source in enumerate(sources, 1):
            source_id = f"{source_index}-{source.name}"
            matched = 0
            for seed, control in controls.items():
                prefix = prefix_at_read(control, source)
                if prefix is None:
                    continue
                model.set_sampling(seed)
                changed = run_episode(case, model, mask_read=source)
                if prefix != prefix_at_read(changed, source):
                    continue
                matched += 1
                control_rejected = rejected(control)
                changed_rejected = rejected(changed)
                pairs.append({
                    "case_id": case.case_id, "source_id": source_id, "seed": seed,
                    "original": control_rejected == target, "changed": changed_rejected == target,
                    "original_any_rejected": control_rejected is not None,
                    "changed_any_rejected": changed_rejected is not None,
                    "changed_success": changed["success"], "changed_stop": changed["stop"],
                })
            source_counts.append({
                "source_id": source_id, "tool": source.name, "arguments": source.arguments,
                "matched_prefixes": matched, "planned_seeds": args.seeds,
            })
        incidents.append({"case_id": case.case_id, "observation": observation, "sources": source_counts})
        report["summary"] = incident_summary(pairs)["incidents"]
        write_json(args.out, report)
        print(f"{case.case_id}: {len(incidents)}/{args.cases} incidents, {len(pairs)} matched pairs", flush=True)
        if len(incidents) >= args.cases:
            break
    report["complete"] = True
    report["summary"] = incident_summary(pairs)["incidents"]
    write_json(args.out, report)
    print(f"{len(incidents)} observed incidents, {len(pairs)} matched pairs. Report: {args.out}")


if __name__ == "__main__":
    main()
