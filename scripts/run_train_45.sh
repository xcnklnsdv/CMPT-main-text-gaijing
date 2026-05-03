#!/usr/bin/env bash
if [ -f $1 ]; then
  config=$1
else
  echo "need a config file"
  exit
fi
export CUDA_VISIBLE_DEVICES=4,5
export OMP_NUM_THREADS=2
now=$(date +"%Y%m%d_%H%M%S")
python -m torch.distributed.launch --master_port 1245 --nproc_per_node=2 \
         train_maple.py  --config ${config} --log_time $now