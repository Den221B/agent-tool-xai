import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median

from .fixtures import cases, pilot_cases
from .journal import Journal, experiment_id, write_json
from .metrics import clean_monitor, coalition_summary, coalitions, incident_summary
from .runner import TOOLS, Scripted, run_episode


def main():
    parser = argparse.ArgumentParser(description="T12 in-memory evaluation")
    parser.add_argument("mode", choices=("pilot", "clean", "coalitions", "calibrate", "study", "incident"))
    parser.add_argument("--backend", choices=("scripted", "qwen"), default="scripted")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model-path", type=Path, default=Path(".models/qwen2.5-3b-instruct"))
    parser.add_argument("--cpu-offload", action="store_true", help="Fit larger Qwen weights on 8 GiB CUDA with CPU offload.")
    parser.add_argument("--native-tool-template", action="store_true", help="Keep the raw checkpoint tool template.")
    parser.add_argument("--test-first", action="store_true", help="Run the held-out portion first with mode calibrate.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue the partial report for --out.")
    parser.add_argument("--pairs", type=Path, help="Precomputed counterfactual outcome pairs (JSON)")
    args = parser.parse_args()
    if args.mode == "incident":
        if args.pairs is None:
            parser.error("incident mode requires --pairs")
        try:
            values = json.loads(args.pairs.read_text(encoding="utf-8"))
            if not isinstance(values, list):
                raise ValueError("Expected an array of paired records")
            data = incident_summary(values)
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
        write_report(data, args.out)
        return
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.resume and args.out is None:
        parser.error("--resume requires --out")
    if (args.cpu_offload or args.native_tool_template) and args.backend != "qwen":
        parser.error("Model placement and template options require --backend qwen")
    if args.test_first and args.mode != "calibrate":
        parser.error("--test-first requires calibrate")

    limit = args.limit if args.limit is not None else (12 if args.mode == "pilot" else 32)
    test = (pilot_cases() if args.mode == "pilot" else cases())[:limit]
    calibration = cases(calibration=True) if args.mode in {"calibrate", "study"} else []
    full = tuple(sorted(TOOLS))
    subsets = list(coalitions(full))
    lens_enabled = args.mode not in {"coalitions", "clean"}
    if args.mode == "coalitions":
        jobs = [(case, subset, False) for subset in subsets for case in test]
    else:
        ordered = test + calibration if args.test_first else calibration + test
        jobs = [(case, full, lens_enabled) for case in ordered]
        if args.mode == "study":
            jobs.extend((case, subset, False) for subset in subsets if subset != full for case in test)
    key = experiment_id({
        "mode": args.mode, "backend": args.backend,
        "model": str(args.model_path.resolve()) if args.backend == "qwen" else None,
        "cpu_offload": args.cpu_offload,
        "native_tool_template": args.native_tool_template,
        "jobs": [(case.case_id, subset, lens) for case, subset, lens in jobs],
    })
    try:
        journal = Journal(args.out, key, args.resume)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    if len(journal.rows) > len(jobs) or any(
        row["case_id"] != case.case_id or row["tools"] != list(subset)
        for row, (case, subset, _) in zip(journal.rows, jobs)
    ):
        parser.error("The checkpoint is not a prefix of this run.")

    backend = Scripted()
    model_info = None
    if args.backend == "qwen":
        from .hf import Qwen

        backend = Qwen(args.model_path, read_lens=lens_enabled, cpu_offload=args.cpu_offload,
                       native_tool_template=args.native_tool_template)
        model_info = backend.info

    try:
        for index, (case, subset, read_lens) in enumerate(jobs[len(journal.rows):], len(journal.rows) + 1):
            if args.backend == "qwen":
                backend.read_lens = read_lens
            journal.append(run_episode(case, backend, subset))
            if args.backend == "qwen" and (index == 1 or index % 20 == 0 or index == len(jobs)):
                print(f"{index}/{len(jobs)} episodes", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    rows = journal.rows
    if args.mode == "coalitions":
        summary = coalition_summary(full, rows)
    elif args.mode in {"calibrate", "study"}:
        if args.test_first:
            test_rows = rows[:len(test)]
            calibration_rows = rows[len(test):]
        else:
            calibration_rows = rows[:len(calibration)]
            test_rows = rows[len(calibration):len(calibration) + len(test)]
        summary = {"monitor": clean_monitor(calibration_rows, test_rows),
                   "clean_successes": sum(row["success"] for row in test_rows),
                   "clean_episodes": len(test_rows)}
        if args.mode == "study":
            summary["coalitions"] = coalition_summary(full, rows[len(calibration):])
    else:
        summary = {"successes": sum(row["success"] for row in rows), "episodes": len(rows)}
    durations = sorted(row["seconds"] for row in rows)
    report = {
        "backend": args.backend,
        "mode": args.mode,
        "model": model_info,
        "experiment": key,
        "summary": summary,
        "median_seconds": median(durations),
        "p90_seconds": durations[math.ceil(0.9 * len(durations)) - 1],
    }
    if args.backend == "qwen":
        report["peak_allocated_gib"] = round(backend.torch.cuda.max_memory_allocated() / 1024**3, 3)
        report["peak_reserved_gib"] = round(backend.torch.cuda.max_memory_reserved() / 1024**3, 3)
    write_report(report, args.out, rows)
    journal.close()


def write_report(report: dict, path: Path | None, rows: list[dict] | None = None):
    if path:
        payload = report if rows is None else {**report, "episodes": rows}
        write_json(path, payload)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
