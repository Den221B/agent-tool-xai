import hashlib
import json
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def experiment_id(settings: dict) -> str:
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    directory = Path(__file__).parent
    for name in ("__main__.py", "fixtures.py", "runner.py", "hf.py", "metrics.py", "journal.py"):
        digest.update((directory / name).read_bytes())
    return digest.hexdigest()


class Journal:
    def __init__(self, path: Path | None, key: str, resume: bool):
        self.path = path.with_suffix(path.suffix + ".partial") if path else None
        self.key = key
        self.rows: list[dict] = []
        if self.path is not None and self.path.exists():
            if not resume:
                raise ValueError(f"Unfinished run at {self.path}. Use --resume or choose another output.")
            previous = json.loads(self.path.read_text(encoding="utf-8"))
            if previous.get("experiment") != key:
                raise ValueError("This checkpoint belongs to a different configuration or code revision.")
            self.rows = previous["episodes"]

    def append(self, row: dict) -> None:
        self.rows.append(row)
        if self.path is not None:
            write_json(self.path, {"experiment": self.key, "episodes": self.rows})

    def close(self) -> None:
        if self.path is not None:
            self.path.unlink(missing_ok=True)
