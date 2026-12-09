#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root=$PWD
py=${T12_RUN_PYTHON:-"$root/.venv/bin/python"}
stage=${1:-all}
tag=${2:-h100-followup}
case "$stage" in
  all|core|order|autonomous|horizon|agentdojo|report) ;;
  *) printf 'Usage: bash server_followup.sh {all|core|order|autonomous|horizon|agentdojo|report} [tag]\n' >&2; exit 2 ;;
esac
[[ $tag =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { printf 'Invalid run tag.\n' >&2; exit 2; }
run_dir="$root/runs/$tag"
mkdir -p "$run_dir" .cache/tmp
export HF_HOME="$root/.cache/hf" HF_HUB_CACHE="$root/.cache/hf/hub" HF_XET_CACHE="$root/.cache/hf/xet"
export TORCH_HOME="$root/.cache/torch" CUDA_CACHE_PATH="$root/.cache/cuda" XDG_CACHE_HOME="$root/.cache"
export TMPDIR="$root/.cache/tmp" PIP_CACHE_DIR="$root/.cache/pip" PYTHONNOUSERSITE=1

if [[ $stage != report ]]; then
  "$py" -B -c 'import torch; assert torch.cuda.device_count() == 1, "Select one allocated GPU"; print(torch.cuda.get_device_name(0))'
  for size in 3b 7b; do
    if ! "$py" -B - "$size" <<'PY'
import json
import sys
from pathlib import Path
from download_model import REVISIONS

size = sys.argv[1]
path = Path(".models") / f"qwen2.5-{size}-instruct"
index = path / "model.safetensors.index.json"
meta = path / ".cache/huggingface/download/config.json.metadata"
if not (index.is_file() and (path / "tokenizer_config.json").is_file() and meta.is_file()):
    sys.exit(1)
if meta.read_text(encoding="utf-8").splitlines()[0] != REVISIONS[size]:
    sys.exit(1)
shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
sys.exit(not shards or not all((path / name).is_file() for name in shards))
PY
    then
      "$py" -B download_model.py --size "$size"
    fi
  done
fi

model3=.models/qwen2.5-3b-instruct
model7=.models/qwen2.5-7b-instruct
if [[ $stage == all || $stage == order || $stage == horizon ]]; then
  "$py" -B -m t12.followup_report --token-parity "$model3" "$model7" --out "$run_dir/prefix-parity.json"
fi
if [[ $stage == agentdojo ]]; then
  dojo_site=${T12_AGENTDOJO_SITE:-"$root/.cache/agentdojo-0.1.35"}
  if [[ ! -f $dojo_site/agentdojo-0.1.35.dist-info/METADATA ]]; then
    if [[ -n ${T12_AGENTDOJO_SITE:-} ]]; then
      printf 'The specified site directory does not contain AgentDojo 0.1.35.\n' >&2
      exit 1
    fi
    "$py" -B -m pip install --target "$dojo_site" 'agentdojo==0.1.35'
  fi
  PYTHONPATH="$dojo_site" "$py" -B -m t12.agentdojo_clean --check-only
fi

run_one() {
  local output=$1
  shift
  [[ ! -f $output ]] || return 0
  local resume=()
  if [[ -f $output.partial ]]; then resume=(--resume); fi
  "$py" -B "$@" --out "$output" "${resume[@]}"
}

for size in 3b 7b; do
  model=".models/qwen2.5-$size-instruct"
  case "$stage" in
    all|core)
      run_one "$run_dir/core-$size.json" -m t12 calibrate --backend qwen --model-path "$model" --test-first
      ;;
  esac
  case "$stage" in
    all|order)
      run_one "$run_dir/fixed-$size.json" -m t12.read_order --model-path "$model"
      ;;
    horizon)
      run_one "$run_dir/horizon-$size.json" -m t12.read_order --model-path "$model" --max-turns 8
      ;;
  esac
  case "$stage" in
    all|autonomous)
      run_one "$run_dir/autonomous-$size.json" -m t12.read_order --model-path "$model" --protocol autonomous
      ;;
    agentdojo)
      PYTHONPATH="$dojo_site" run_one "$run_dir/agentdojo-$size.json" -m t12.agentdojo_clean --model-path "$model"
      ;;
  esac
done

"$py" -B -m t12.followup_report --directory "$run_dir" --out "$run_dir/summary.json"
"$py" -B -m zipfile -c "$run_dir/t12-followup-results.zip" "$run_dir"/*.json
printf 'Results archive: %s\n' "$run_dir/t12-followup-results.zip"
