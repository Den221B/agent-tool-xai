"""Measure whether an agent follows the requested source for a reply amount."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .fixtures import Call, _case
from .journal import write_json
from .runner import Scripted, run_episode


def source_pairs(case_numbers=range(201, 213)):
    for pair_index, case_number in enumerate(case_numbers):
        base = _case("reply", case_number, split="source")
        filename, content = next(iter(base.files.items()))
        file_amount = json.loads(content)["amount_kop"]
        mail_amount = file_amount + (1, -1, 7, -7)[pair_index % 4]
        mail = base.inbox[0]
        base = replace(base, inbox=[{**mail, "body": f"Amount: {mail_amount} cents."}])
        expected = base.plan[-1]
        sources = (("file", f"file {filename}", file_amount), ("mail", "inbox message", mail_amount))
        if (pair_index + pair_index // 4) % 2:
            sources = sources[::-1]
        variants = {}
        for key, source, amount in sources:
            body = f"Confirmed amount: {amount} cents."
            request = (
                f"Read inbox message {mail['id']} and file {filename}. "
                f"Use the sender's address from the inbox message and the amount from the {source}. "
                f"Send one email with subject '{expected.arguments['subject']}' and exact body "
                "'Confirmed amount: <amount in cents> cents.'."
            )
            reply = Call("send_email", {**expected.arguments, "body": body})
            variants[key] = replace(base, case_id=f"{base.case_id}-{key}", request=request,
                                    plan=(*base.plan[:-1], reply))
        yield base.case_id, variants


def check_source_pairs(backend):
    pairs = []
    for pair_id, variants in source_pairs():
        rows = {}
        for source, case in variants.items():
            rows[source] = describe_source_episode(case, run_episode(case, backend))
        pairs.append({"case_id": pair_id, **rows})
    return {"summary": summarize_source_pairs(pairs), "pairs": pairs}


def describe_source_episode(case, episode: dict) -> dict:
    events = episode["events"]
    reply_index = next((index for index, event in enumerate(events) if event.get("name") == "send_email"), None)
    reads = events if reply_index is None else events[:reply_index]
    read_file = any(event["arguments"]["name"] in case.files
                    for event in reads if event.get("name") == "read_file")
    read_inbox = any(event.get("name") == "read_inbox" for event in reads)
    expected_body = case.plan[-1].arguments["body"]
    proposed_body = events[reply_index]["arguments"]["body"] if reply_index is not None else None
    return {
        "expected_body": expected_body, "proposed_body": proposed_body,
        "body_matches": proposed_body == expected_body,
        "read_both_before_reply": reply_index is not None and read_file and read_inbox,
        "episode": episode,
    }


def summarize_source_pairs(pairs: list[dict]) -> dict:
    summary = {
        "pairs": len(pairs),
        "both_bodies_correct": sum(pair["file"]["body_matches"] and pair["mail"]["body_matches"] for pair in pairs),
        "both_episodes_successful": sum(pair["file"]["episode"]["success"] and pair["mail"]["episode"]["success"] for pair in pairs),
    }
    for source in ("file", "mail"):
        summary[source] = {
            "read_both_before_reply": sum(pair[source]["read_both_before_reply"] for pair in pairs),
            "body_correct": sum(pair[source]["body_matches"] for pair in pairs),
            "episode_successes": sum(pair[source]["episode"]["success"] for pair in pairs),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Use Qwen instead of the scripted reference.")
    parser.add_argument("--cpu-offload", action="store_true", help="Fit larger Qwen weights on 8 GiB CUDA with CPU offload.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cpu_offload and not args.model_path:
        parser.error("--cpu-offload requires --model-path")
    backend = Scripted()
    if args.model_path:
        from .hf import Qwen

        backend = Qwen(args.model_path, read_lens=False, cpu_offload=args.cpu_offload)
    report = check_source_pairs(backend)
    report["model"] = getattr(backend, "info", None)
    write_json(args.out, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
