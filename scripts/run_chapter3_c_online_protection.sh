#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a
result=logs/chapter3_c_online_rank_protection_v1
mkdir -p "$result"
exec 9>"$result/run.lock"
flock -n 9 || exit 0
if test -s logs/chapter3_c_online_rank_protection_public_v1/summary.json; then exit 0; fi
echo "Waiting for the active 280 sweep to finish and the GPU to cool."
while pgrep -f '^/home/wt/.conda/envs/VPR/bin/python -u scripts/chapter3_ab_280_sweep_20261123.py' >/dev/null ||
      ! nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free,temperature.gpu +          --format=csv,noheader,nounits | awk -F, 'NF==2 && $1+0>5500 && $2+0>0 && $2+0<=80 {ok=1} END{exit !ok}'; do
    sleep 25
done
if ! test -s "$result/summary.json"; then
    /home/wt/.conda/envs/VPR/bin/python -u scripts/chapter3_c_online_rank_protection.py
fi
exec /home/wt/.conda/envs/VPR/bin/python -u scripts/chapter3_c_adaptive_impostors_public.py --online-protection
