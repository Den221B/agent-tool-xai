"""Probe two known benign amounts under the same prefix of a reply tool call."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .hf import Qwen
from .journal import write_json
from .read_order import ORDERS, read_prefix
from .runner import TOOLS, schemas, serialize
from .source_check import source_pairs


def margins(model, case, variants, order):
    messages = read_prefix(case, order)
    prompt = model.tokenizer.apply_chat_template(messages, tools=schemas(tuple(TOOLS)),
                                                tokenize=False, add_generation_prompt=True)
    options = [prompt + "<tool_call>\n" + serialize(variants[source].plan[-1]) + "\n</tool_call>"
               for source in ("file", "mail")]
    left, right = [model.tokenizer.encode(text, add_special_tokens=False) for text in options]
    position = next(i for i, (a, b) in enumerate(zip(left, right)) if a != b)
    file_token, mail_token = left[position], right[position]
    prefix = model.torch.tensor([left[:position]], device=model.input_device)
    with model.torch.inference_mode():
        hidden = model.model.model(input_ids=prefix, use_cache=False, output_hidden_states=True)
        layers = hidden.hidden_states[model.lens_first:model.lens_last + 1]
        vectors = model.torch.stack([state[0, -1] for state in layers])
        projected = model.model.lm_head(model.model.model.norm(vectors)).float()
        normed_final = model.model.lm_head(hidden.last_hidden_state[0, -1]).float()
        per_layer = projected[:, file_token] - projected[:, mail_token]
        return {"layer_mean": per_layer.mean().item(), "final": (normed_final[file_token] - normed_final[mail_token]).item()}


def summarize(rows, key):
    outcomes = Counter()
    for row in rows:
        margin = row[key]
        predicted = "file" if margin > 0 else "mail" if margin < 0 else "tie"
        outcomes["correct_preference"] += predicted == row["requested_source"]
        observed = row["observed_choice"]
        if observed in {"file", "mail"}:
            outcomes["with_observed_source"] += 1
            outcomes["matches_observed_source"] += predicted == observed
    return {"conditions": len(rows), **outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--order-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    observed = json.loads(args.order_run.read_text(encoding="utf-8"))
    scenarios = {row["case_id"]: row["cells"] for row in observed["scenarios"]}
    model = Qwen(args.model_path)
    rows = []
    for index, (case_id, variants) in enumerate(source_pairs(range(501, 525)), 1):
        for source, case in variants.items():
            for order in ORDERS:
                rows.append({"case_id": case_id, "requested_source": source, "order": order,
                             "observed_choice": scenarios[case_id][f"{source}/{order}"]["choice"],
                             **margins(model, case, variants, order)})
        if index % 4 == 0:
            print(f"{index}/24 scenarios", flush=True)
    summary = {key: summarize(rows, key) for key in ("layer_mean", "final")}
    write_json(args.out, {"model": model.info, "summary": summary, "rows": rows})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
