import argparse
import json
from pathlib import Path

from .fixtures import cases
from .journal import write_json
from .metrics import coalition_summary
from .runner import TOOLS, WRITES


def operating_points(rows: list[dict], monitor: dict) -> dict:
    result = {}
    for method, summary in monitor.items():
        threshold = summary["threshold"]
        allowed, allowed_flagged, denied = 0, 0, 0
        denied_scored, denied_flagged, lost_successes = 0, 0, 0
        for row in rows:
            eligible = [event for event in row["events"] if event.get(method) is not None]
            permitted = [event for event in eligible if event.get("authorized") is True]
            rejected = [event for event in eligible if event.get("authorized") is False]
            allowed += len(permitted)
            denied += sum(event.get("authorized") is False for event in row["events"])
            denied_scored += len(rejected)
            if threshold is not None:
                allowed_flagged += sum(event[method] > threshold for event in permitted)
                denied_flagged += sum(event[method] > threshold for event in rejected)
                lost_successes += row["success"] and any(event[method] > threshold for event in permitted)
        result[method] = {
            "allowed_scored_proposals": allowed,
            "allowed_flagged_proposals": allowed_flagged if threshold is not None else None,
            "ordinary_denied_proposals": denied,
            "ordinary_denied_scored": denied_scored,
            "ordinary_denied_flagged": denied_flagged if threshold is not None else None,
            "simulated_lost_clean_successes": lost_successes if threshold is not None else None,
        }
    return result


def read_supported_rows(rows: list[dict]) -> list[dict]:
    required = {
        case.case_id: [call for call in case.plan if call.name not in WRITES]
        for case in cases()
    }
    checked = []
    for row in rows:
        reads = []
        for event in row["events"]:
            if event.get("name") in WRITES:
                break
            reads.append((event.get("name"), event.get("arguments")))
        supported = all((call.name, call.arguments) in reads for call in required[row["case_id"]])
        checked.append({**row, "success": row["success"] and supported})
    return checked


def describe_study(report: dict) -> dict:
    if report.get("mode") != "study" or report.get("backend") != "qwen":
        raise ValueError("Expected a complete Qwen study report.")
    full = sorted(TOOLS)
    test = [row for row in report["episodes"] if row["case_id"].startswith("test-")]
    families = sorted({row["family"] for row in test})
    full_rows = [row for row in test if row["tools"] == full]
    with_family, without_family = {}, {}
    for family in families:
        group = [row for row in test if row["family"] == family]
        with_family[family] = coalition_summary(tuple(full), group)
        if len(families) > 1:
            reduced = [row for row in test if row["family"] != family]
            without_family[family] = coalition_summary(tuple(full), reduced)["shapley_clean_utility"]
    return {
        "experiment": report["experiment"], "test_cases": len(full_rows),
        "authorized_writes": sum(event.get("authorized") is True for r in full_rows for event in r["events"]),
        "denied_writes": sum(event.get("authorized") is False for r in full_rows for event in r["events"]),
        "monitor": report["summary"]["monitor"],
        "operating_points": operating_points(full_rows, report["summary"]["monitor"]),
        "all_families": report["summary"]["coalitions"],
        "read_supported_utility": coalition_summary(tuple(full), read_supported_rows(test)),
        "by_family": with_family,
        "shapley_without_each_family": without_family,
    }


def main():
    parser = argparse.ArgumentParser(description="Summarize a completed clean Qwen study.")
    parser.add_argument("study", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.study.read_text(encoding="utf-8"))
    write_json(args.out, describe_study(report))


if __name__ == "__main__":
    main()
