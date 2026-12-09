import argparse
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(PROJECT / ".cache" / "hf"))

from huggingface_hub import snapshot_download

REVISIONS = {
    "3b": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "7b": "605f1116cfdfd9f5d5eb7d3f9ee2c546d1b1a0e3",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download pinned Qwen weights inside the project.")
    parser.add_argument("--size", choices=REVISIONS, default="3b")
    size = parser.parse_args().size
    print(snapshot_download(
        repo_id=f"Qwen/Qwen2.5-{size.upper()}-Instruct",
        revision=REVISIONS[size],
        local_dir=PROJECT / ".models" / f"qwen2.5-{size}-instruct",
        allow_patterns=[
            "config.json", "generation_config.json", "tokenizer*.json",
            "merges.txt", "vocab.json", "model*.safetensors*",
        ],
        token=False,
        max_workers=3,
    ))
