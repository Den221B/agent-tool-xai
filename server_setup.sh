#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root=$PWD
env_python="$root/.venv/bin/python"

case "${1:-preflight}" in
  preflight)
    df -h .
    nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu --format=csv
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
    exit
    ;;
  setup|pilot|study) ;;
  *) printf 'Usage: bash server_setup.sh {preflight|setup|pilot|study}\n' >&2; exit 2 ;;
esac

mkdir -p .cache/tmp runs
export HF_HOME="$root/.cache/hf" HF_HUB_CACHE="$root/.cache/hf/hub" HF_XET_CACHE="$root/.cache/hf/xet"
export TORCH_HOME="$root/.cache/torch" CUDA_CACHE_PATH="$root/.cache/cuda" XDG_CACHE_HOME="$root/.cache"
export TMPDIR="$root/.cache/tmp" PIP_CACHE_DIR="$root/.cache/pip" PYTHONNOUSERSITE=1

if [[ $1 == setup ]]; then
  base=${T12_PYTHON:-$(command -v python3.12 || command -v python3)}
  "$base" -B -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
  if [[ ! -x $env_python ]]; then
    "$base" -m venv .venv
  fi
  "$env_python" -B -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
  "$env_python" -B -m pip install -r requirements-gpu.txt
  "$env_python" -B -m unittest discover -s tests -v
  exit
fi

env_python=${T12_RUN_PYTHON:-$env_python}
if [[ ! -x $env_python ]]; then
  printf 'Python is unavailable at %s. Set T12_RUN_PYTHON or run bash server_setup.sh setup.\n' "$env_python" >&2
  exit 1
fi

"$env_python" -B - <<'PY'
import torch
import transformers

count = torch.cuda.device_count()
if count != 1:
    raise SystemExit(f"The process sees {count} CUDA GPUs. Select the allocated GPU before the pilot.")
print(torch.__version__, torch.version.cuda, transformers.__version__, torch.cuda.get_device_name(0))
print(torch.ones(1, device="cuda").item())
PY

model=.models/qwen2.5-7b-instruct
report=runs/7b-pilot.json
if [[ $1 == pilot && ! -f $report ]]; then
  shards=("$model"/model-*-of-00004.safetensors)
  if [[ ${#shards[@]} != 4 || ! -f $model/model.safetensors.index.json || ! -f $model/tokenizer.json ]]; then
    "$env_python" -B download_model.py --size 7b
  fi
  resume=()
  if [[ -f $report.partial ]]; then resume=(--resume); fi
  "$env_python" -B -m t12 pilot --backend qwen --model-path "$model" --limit 4 --out "$report" "${resume[@]}"
fi
if [[ ! -f $report ]]; then
  printf 'Run bash server_setup.sh pilot first.\n' >&2
  exit 1
fi
"$env_python" -B - "$report" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
episodes = report["episodes"]
scored = sum(event.get("logit_lens") is not None for row in episodes for event in row["events"])
print(f"Pilot: {len(episodes)} episodes, {scored} scored write proposals")
if len(episodes) != 4 or scored == 0:
    raise SystemExit("The pilot has not verified logit lens on a valid write proposal.")
PY

if [[ $1 == study ]]; then
  calibration=runs/7b-calibrate.json
  sources=runs/7b-source-check.json
  comparison=runs/3b-vs-7b.json
  if [[ ! -f $calibration ]]; then
    resume=()
    if [[ -f $calibration.partial ]]; then resume=(--resume); fi
    "$env_python" -B -m t12 calibrate --backend qwen --model-path "$model" --test-first --out "$calibration" "${resume[@]}"
  fi
  if [[ ! -f $sources ]]; then
    "$env_python" -B -m t12.source_check --model-path "$model" --out "$sources"
  fi
  "$env_python" -B -m t12.compare_models baseline/3b-full.json "$calibration" \
    --source baseline/3b-source-check.json "$sources" --out "$comparison"
  "$env_python" -B -m zipfile -c runs/t12-stand-results.zip "$report" "$calibration" "$sources" "$comparison"
  printf 'Results archive: %s\n' "$root/runs/t12-stand-results.zip"
fi
