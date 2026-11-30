#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a
mkdir -p logs/chapter3_c_local_specificity_v1
exec 9>logs/chapter3_c_local_specificity_v1/run.lock
flock -n 9 || exit 0
if test -s logs/chapter3_c_local_specificity_v1/pitts30k-val_322_hits.npz; then exit 0; fi
echo "Waiting for board power limit <=250 W and free memory >3000 MiB."
while ! nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=power.limit,memory.free --format=csv,noheader,nounits | awk -F, 'NF==2 && $1+0>0 && $1+0<=250 && $2+0>3000 {ok=1} END{exit !ok}'; do
    sleep 30
done
exec /home/wt/.conda/envs/VPR/bin/python -u scripts/chapter3_c_local_specificity.py
