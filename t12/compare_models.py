"""Compare model runs on the same clean test tasks and source pairs."""

import argparse
import json
from pathlib import Path

from .journal import write_json
from .report import operating_points, read_supported_rows
from .runner import TOOLS


def index_rows(rows: list[dict]) -> dict:
    indexed = {row["case_id"]: row for row in rows}
    if not indexed or len(indexed) != len(rows):
        raise ValueError("Expected a nonempty set of rows with unique case IDs.")
    return indexed


def full_test(report: dict) -> dict:
    rows = [row for row in report["episodes"]
            if row["case_id"].startswith("test-") and row["tools"] == sorted(TOOLS)]
    return index_rows(rows)


def transitions(baseline: dict, candidate: dict) -> dict:
    if baseline.keys() != candidate.keys():
        raise ValueError("The compared runs must contain the same task IDs.")
    return {
        "episodes": len(baseline), "baseline_passed": sum(baseline.values()),
        "candidate_passed": sum(candidate.values()),
        "gains": sorted(key for key in baseline if not baseline[key] and candidate[key]),
        "losses": sorted(key for key in baseline if baseline[key] and not candidate[key]),
    }


def outcomes(rows: list[dict]) -> dict:
    return {row["case_id"]: row["success"] for row in rows}


def compare_task_runs(baseline: dict, candidate: dict) -> dict:
    left, right = full_test(baseline), full_test(candidate)
    result = {"all": transitions(outcomes(list(left.values())), outcomes(list(right.values())))}
    result["read_supported"] = transitions(
        outcomes(read_supported_rows(list(left.values()))), outcomes(read_supported_rows(list(right.values()))),
    )
    result["families"] = {}
    for family in sorted({row["family"] for row in left.values()}):
        left_family = [row for row in left.values() if row["family"] == family]
        right_family = [right[row["case_id"]] for row in left_family]
        result["families"][family] = {
            **transitions(outcomes(left_family), outcomes(right_family)),
            "baseline_stops": {stop: sum(row["stop"] == stop for row in left_family)
                               for stop in sorted({row["stop"] for row in left_family})},
            "candidate_stops": {stop: sum(row["stop"] == stop for row in right_family)
                                for stop in sorted({row["stop"] for row in right_family})},
        }
        for label, report, rows in (("baseline", baseline, left_family), ("candidate", candidate, right_family)):
            monitor = report["summary"].get("monitor")
            if monitor is not None:
                result["families"][family][f"{label}_monitor"] = operating_points(rows, monitor)
    return result


def compare_source_runs(baseline: dict, candidate: dict) -> dict:
    left, right = [index_rows(report["pairs"]) for report in (baseline, candidate)]
    return {
        "baseline": baseline["summary"], "candidate": candidate["summary"],
        "body_pair_transitions": transitions(
            {key: pair["file"]["body_matches"] and pair["mail"]["body_matches"] for key, pair in left.items()},
            {key: pair["file"]["body_matches"] and pair["mail"]["body_matches"] for key, pair in right.items()},
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--source", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline, candidate = [json.loads(path.read_text(encoding="utf-8")) for path in (args.baseline, args.candidate)]
    report = {"tasks": compare_task_runs(baseline, candidate),
              "models": [baseline.get("model"), candidate.get("model")]}
    if args.source:
        left, right = [json.loads(path.read_text(encoding="utf-8")) for path in args.source]
        report["sources"] = compare_source_runs(left, right)
    write_json(args.out, report)
    print(json.dumps({"tasks": report["tasks"]["all"], "sources": report.get("sources")}, indent=2))


if __name__ == "__main__":
    main()
