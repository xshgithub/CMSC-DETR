#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "Usage: $0 <coco_path> [output_dir]" >&2
  exit 1
fi

coco_path="$1"
output_dir="${2:-logs/CMSC-DETR}"

python -m torch.distributed.launch --nproc_per_node=4 main_aitod.py \
  --output_dir "$output_dir" \
  -c config/multi_sea.py \
  --dataset_file sea \
  --coco_path "$coco_path"
