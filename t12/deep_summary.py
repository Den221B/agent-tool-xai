"""Collect completed, independently run deep-study stages without pooling them."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .deep_study import STAGES
from .followup_report import paired_clusters
from .journal import write_json


def collect(directory, stages):
    summary, files = {}, []
    for stage in stages:
        reports = {}
        for size in ("3b", "7b"):
            path = directory / f"{stage}-{size}.json"
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["stage"] != stage:
                raise ValueError(f"Unexpected stage in {path}.")
            reports[size] = data
            files.append(path)
        if not reports:
            continue
        entry = {size: {"model": data["model"], "summary": data["summary"], "experiment": data["experiment"]}
                 for size, data in reports.items()}
        summary[stage] = entry
        if len(reports) == 2:
            left, right = reports["3b"], reports["7b"]
            axes = ("torch", "transformers", "gpu", "dtype", "placement", "attention", "max_context_tokens")
            if left["model"] is not None and right["model"] is not None:
                entry["matched_runtime"] = all(left["model"].get(key) == right["model"].get(key) for key in axes)
            entry["paired_by_condition"] = {}
            for name in left["summary"]["conditions"]:
                base, other = [{row["case_id"]: row["conditions"][name] for row in data["accounts"]}
                               for data in (left, right)]
                cells = left["summary"]["conditions"][name]["cells"]
                entry["paired_by_condition"][name] = paired_clusters(base, other, [(cell, cell) for cell in cells])
    return summary, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--include", choices=STAGES, nargs="+", default=tuple(STAGES))
    args = parser.parse_args()
    summary, files = collect(args.directory, args.include)
    if not files:
        parser.error("No completed reports for the selected stages.")
    report = args.directory / "summary.json"
    write_json(report, summary)
    archive = args.directory / "t12-deep-results.zip"
    temporary = archive.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as output:
        for path in (report, *files):
            output.write(path, path.name)
    temporary.replace(archive)
    print(archive)


if __name__ == "__main__":
    main()
