#!/usr/bin/env bash
set -euo pipefail
cd /home/wt/workspace/OpenVPRLab
action=${1:?Choose tests, smoke, train or all explicitly}
case "$action" in tests|smoke|train|all) ;; *) exit 2 ;; esac
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python=/home/wt/.conda/envs/VPR/bin/python
root=logs/chapter3_injection_v2
entry=scripts/chapter3_injection.py
CUDA_VISIBLE_DEVICES='' "$python" -m pytest -q \
    tests/test_chapter3_injection.py tests/test_conditional_complement.py \
    tests/test_official_layer_selection.py tests/test_conv_residual_ablation.py tests/test_official_boq.py
if [[ $action == tests ]]; then exit 0; fi
export CUDA_VISIBLE_DEVICES=1
mkdir -p "$root"
exec 9>logs/query_relation_screen_v1.lock
flock -n 9 || { echo 'Another experiment holds the shared lock; no training started'; exit 1; }
export CHAPTER3_SHARED_LOCK=held
"$python" -u "$entry" wait_gpu
run_cell() {
    local stage=$1 cell=$2 output="$root/${1}_${2}"
    local -a resume=()
    if [[ -e $output ]]; then resume+=(--resume); fi
    if [[ $cell == aggregate ]]; then
        "$python" -u "$entry" aggregate --stage "$stage" --output "$output" "${resume[@]}"
    else
        "$python" -u "$entry" train --stage "$stage" --arm "$cell" --output "$output" "${resume[@]}"
    fi
}
run_stage() {
    local cell
    for cell in last_shared cross_shared last_split cross_split aggregate; do run_cell "$1" "$cell"; done
}
if [[ $action == smoke || $action == all ]]; then run_stage smoke; fi
if [[ $action == train || $action == all ]]; then run_stage train; fi
echo 'Requested chapter 3 stages completed.'
