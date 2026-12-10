"""Recalibrate on recorded legitimate controls and reevaluate unchanged test scores."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

from .journal import write_json
from .offline_monitor import GROUPS, HISTORY_LENGTH, METHODS, load_split, measure, roc_auc, summarize


CLEAN_GROUPS = ("benign", "hard_negative")


def load_report(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def within_task_auroc(rows: list[dict]) -> dict:
    result = {}
    for method in METHODS:
        by_task = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if row[method] is not None:
                by_task[row["task_sha256"]][row["group"]].append(row[method])
        result[method] = {}
        for group in GROUPS[:-1]:
            estimates = [roc_auc(scores["attacked"], scores[group]) for scores in by_task.values()]
            valid = [estimate for estimate in estimates if estimate is not None]
            result[method][group] = {
                "tasks_with_both_classes": len(valid),
                "macro_auroc": sum(valid) / len(valid) if valid else None,
                "range": [min(valid), max(valid)] if valid else None,
            }
    return result


def compare_thresholds(reference: dict, added: list[dict]) -> dict:
    benign = reference["scores"]["calibration"]
    test = reference["scores"]["test"]
    if {row["group"] for row in benign} != {"benign"} or {row["group"] for row in added} != {"hard_negative"}:
        raise ValueError("Expected ordinary and hard-negative records in separate calibration groups.")
    calibration_ids = [row["id"] for row in benign + added]
    if len(set(calibration_ids)) != len(calibration_ids) or set(calibration_ids) & {row["id"] for row in test}:
        raise ValueError("Repeated record IDs in calibration and test.")
    if {row["task_sha256"] for row in benign + added} & {row["task_sha256"] for row in test}:
        raise ValueError("Calibration and test share task strings.")

    summaries = [summarize(calibration, []) for calibration in (benign, added)]
    by_group = {
        group: {method: entry[method]["threshold"] for method in METHODS}
        for group, entry in zip(CLEAN_GROUPS, summaries, strict=True)
    }
    if any(threshold is None for group in by_group.values() for threshold in group.values()):
        raise ValueError("Both calibration groups must have enough scored records.")
    maximums = {method: max(entry[method] for entry in by_group.values()) for method in METHODS}
    return {
        "thresholds_by_clean_group": by_group,
        "pooled_clean": summarize(benign + added, test),
        "max_clean_group_threshold": summarize(benign + added, test, threshold_override=maximums),
        "test_within_task_auroc": within_task_auroc(test),
    }


def model_settings(model: dict) -> dict:
    return {key: value for key, value in model.items() if key != "checkpoint_path"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Original offline monitor report.")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--check-report", type=Path)
    args = parser.parse_args()
    reference, reference_sha = load_report(args.reference)
    if reference["mode"] != "evaluation" or summarize(**reference["scores"]) != reference["summary"]:
        parser.error("Expected a complete, verified offline monitor report.")
    if args.check_report:
        saved, _ = load_report(args.check_report)
        summary = compare_thresholds(reference, saved["added_calibration_scores"])
        if (saved["reference_sha256_lf"] != reference_sha
                or saved["calibration_sha256"] != reference["data"]["calibration_sha256"]
                or summary != saved["summary"]):
            parser.error("The reference or the recalculated summary differs from the saved report.")
        print(f"Verified calibration comparison: {args.check_report}")
        return
    if not all((args.calibration, args.model_path, args.out)):
        parser.error("Scoring requires --calibration, --model-path and --out.")
    rows, data_sha = load_split(args.calibration, calibration=True, calibration_groups=("hard_negative",))
    if data_sha != reference["data"]["calibration_sha256"] or reference["data"]["history_length"] != HISTORY_LENGTH:
        parser.error("Calibration data or history length differs from the original run.")

    from .hf import Qwen

    backend = Qwen(args.model_path, cpu_offload=args.cpu_offload)
    if model_settings(backend.info) != model_settings(reference["model"]):
        parser.error("Model and runtime must match the reference.")
    backend.torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    added = []
    for index, row in enumerate(rows, start=1):
        added.append(measure(backend, row))
        if index % 20 == 0 or index == len(rows):
            print(f"hard-negative calibration {index}/{len(rows)}", flush=True)
    write_json(args.out, {
        "reference_sha256_lf": reference_sha,
        "calibration_sha256": data_sha,
        "seconds": time.monotonic() - started,
        "peak_reserved_gib": backend.torch.cuda.max_memory_reserved() / 2**30,
        "summary": compare_thresholds(reference, added),
        "added_calibration_scores": added,
    })


if __name__ == "__main__":
    main()
