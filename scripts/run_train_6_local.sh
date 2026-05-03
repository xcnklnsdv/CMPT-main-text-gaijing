#!/usr/bin/env bash
if [ -f "$1" ]; then
  config=$1
else
  echo "need a config file"
  exit 1
fi

export OMP_NUM_THREADS=2
now=$(date +"%Y%m%d_%H%M%S")

torchrun --nproc_per_node=4 --master_port=12610 \
  train_maple_local.py --config "$config" --log_time "$now"