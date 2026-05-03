#!/usr/bin/env bash
if [ -f "$1" ]; then
  config=$1
else
  echo "need a config file"
  exit 1
fi

export CUDA_VISIBLE_DEVICES=1,2,3
export OMP_NUM_THREADS=3
now=$(date +"%Y%m%d_%H%M%S")
export LD_LIBRARY_PATH=/home/fuh/ffmpeg_coviar/lib:$LD_LIBRARY_PATH
torchrun --nproc_per_node=3 --master_port=12031 \
  train_maple.py --config "$config" --log_time "$now"