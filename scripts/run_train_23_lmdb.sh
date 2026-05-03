
#!/usr/bin/env bash
if [ -f "$1" ]; then
  config=$1
else
  echo "need a config file"
  exit 1
fi
export CUDA_VISIBLE_DEVICES=2,3
export OMP_NUM_THREADS=2
now=$(date +"%Y%m%d_%H%M%S")

torchrun --nproc_per_node=2 --master_port=12123 \
  train_maple_lmdb.py --config "$config" --log_time "$now"