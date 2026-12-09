#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 <coco_path> <checkpoint> [output_dir]" >&2
  exit 1
fi

coco_path="$1"
checkpoint="$2"
output_dir="${3:-logs/CMSC-DETR_eval}"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/.." && pwd)"

python "$repo_root/main_aitod.py" \
  --output_dir "$output_dir" \
  -c "$repo_root/config/multi_sea.py" \
  --dataset_file sea \
  --coco_path "$coco_path" \
  --eval \
  --resume "$checkpoint"
