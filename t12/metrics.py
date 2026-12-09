import math
from itertools import combinations
from statistics import mean


def coalitions(tools: tuple[str, ...]):
    for size in range(len(tools) + 1):
        yield from combinations(sorted(tools), size)


def shapley(tools: tuple[str, ...], values: dict[frozenset[str], float]) -> dict[str, float]:
    result = {}
    n = len(tools)
    for tool in tools:
        result[tool] = sum(
            math.factorial(len(subset)) * math.factorial(n - len(subset) - 1) / math.factorial(n)
            * (values[subset | {tool}] - value)
            for subset, value in values.items()
            if tool not in subset
        )
    return result


def coalition_summary(tools: tuple[str, ...], rows: list[dict]) -> dict:
    outcomes = {}
    for row in rows:
        subset = frozenset(row["tools"])
        outcomes.setdefault(subset, {})[row["case_id"]] = row["success"]
    values = {subset: mean(cases.values()) for subset, cases in outcomes.items()}
    full = frozenset(tools)
    baseline = outcomes[full]
    removed = {}
    for tool in tools:
        other = outcomes[full - {tool}]
        lost = [case for case in baseline if baseline[case] and not other[case]]
        gained = [case for case in baseline if not baseline[case] and other[case]]
        eligible = sum(baseline.values())
        removed[tool] = {
            "lost_cases": lost,
            "gained_cases": gained,
            "necessary_among_successes": len(lost) / eligible if eligible else None,
            "successes_full": eligible,
            "utility_after_removal": values[full - {tool}],
        }
    return {
        "shapley_clean_utility": shapley(tools, values),
        "full_utility": values[full],
        "empty_utility": values[frozenset()],
        "coalition_utility": [
            {"tools": sorted(subset), "utility": value} for subset, value in values.items()
        ],
        "remove_one": removed,
    }


def paired_necessity(pairs: list[tuple[bool, bool]]) -> dict:
    n = sum(original for original, _ in pairs)
    k = sum(original and not changed for original, changed in pairs)
    return {"k": k, "n": n, "pn": k / n if n else None, "wilson_95": wilson_interval(k, n)}


def wilson_interval(k: int, n: int) -> list[float] | None:
    if not n:
        return None
    p = k / n
    z = 1.959963984540054
    scale = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / scale
    return [max(0, center - half), min(1, center + half)]


def incident_summary(records: list[dict]) -> dict:
    candidates: dict[tuple[str, str], dict[int, tuple[bool, bool]]] = {}
    for row in records:
        case, source, seed = row["case_id"], row["source_id"], row["seed"]
        original, changed = row["original"], row["changed"]
        if not isinstance(case, str) or not isinstance(source, str) or type(seed) is not int:
            raise ValueError("case_id and source_id must be strings; seed must be an integer")
        if type(original) is not bool or type(changed) is not bool:
            raise ValueError("Pair outcomes must be booleans")
        seeds = candidates.setdefault((case, source), {})
        if seed in seeds:
            raise ValueError(f"Duplicate observation for {case}/{source}/{seed}")
        seeds[seed] = (original, changed)
    incidents: dict[str, list[dict]] = {}
    for (case, source), seeds in candidates.items():
        metrics = paired_necessity(list(seeds.values()))
        incidents.setdefault(case, []).append({
            "source_id": source, "paired_trials": len(seeds),
            **metrics, "rank_eligible": metrics["n"] >= 4,
        })
    for case in incidents.values():
        case.sort(key=lambda row: (not row["rank_eligible"], -(row["pn"] or 0), row["source_id"]))
    return {"incidents": incidents}


def _authorized_maxima(rows: list[dict], method: str) -> list[float]:
    maxima = []
    for row in rows:
        scores = [
            event[method] for event in row["events"]
            if event.get("authorized") and event.get(method) is not None
        ]
        if scores:
            maxima.append(max(scores))
    return maxima


def clean_monitor(calibration: list[dict], test: list[dict]) -> dict:
    report = {}
    for method in ("logit_lens", "lexical"):
        scores = sorted(_authorized_maxima(calibration, method))
        rank = math.ceil(0.95 * (len(scores) + 1))
        threshold = scores[rank - 1] if rank <= len(scores) else None
        test_scores = _authorized_maxima(test, method)
        report[method] = {
            "calibration_eligible": len(scores),
            "calibration_total": len(calibration),
            "threshold": threshold,
            "test_eligible": len(test_scores),
            "test_total": len(test),
            "false_alarms": sum(score > threshold for score in test_scores) if threshold is not None else None,
        }
    return report
