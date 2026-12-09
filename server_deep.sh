#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root=$PWD
py=${T12_RUN_PYTHON:-"$root/.venv/bin/python"}
stage=${1:-}
tag=${2:-h100}
case "$stage" in
  monitor|monitor-reference|format|phrasing|horizon|seeds|bundle) ;;
  *) printf 'Usage: bash server_deep.sh {monitor|monitor-reference|format|phrasing|horizon|seeds|bundle} [tag]\n' >&2; exit 2 ;;
esac
[[ $tag =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { printf 'Invalid run tag.\n' >&2; exit 2; }
directory="$root/runs/deep-study/$tag"
scratch="$root/.cache/deep-study/$tag/$stage"
mkdir -p "$directory" "$scratch/tmp"
export HF_HOME="$root/.cache/hf" HF_HUB_CACHE="$root/.cache/hf/hub" HF_XET_CACHE="$root/.cache/hf/xet"
export TORCH_HOME="$root/.cache/torch" CUDA_CACHE_PATH="$scratch/cuda" XDG_CACHE_HOME="$scratch"
export TMPDIR="$scratch/tmp" PYTHONNOUSERSITE=1

exec 9>"$directory/.$stage.lock"
flock -n 9 || { printf 'This stage is already running for the selected tag.\n' >&2; exit 1; }

if [[ $stage == bundle ]]; then
  "$py" -B -m t12.deep_summary --directory "$directory" "${@:3}"
  exit
fi

"$py" -B -c 'import torch; assert torch.cuda.device_count() == 1, "Select one allocated GPU"; print(torch.cuda.get_device_name(0))'
for size in 3b 7b; do
  path=".models/qwen2.5-$size-instruct"
  output="$directory/$stage-$size.json"
  if [[ -f $output ]]; then continue; fi
  options=()
  if [[ -f $output.partial ]]; then options+=(--resume); fi
  if [[ $stage == monitor* ]]; then options+=(--calibration "baselines/deep-monitor-$size.json"); fi
  "$py" -B -m t12.deep_study "$stage" --model-path "$path" --out "$output" "${options[@]}"
done
