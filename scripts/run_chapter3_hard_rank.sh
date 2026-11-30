#!/usr/bin/env bash
set -euo pipefail
cd /home/wt/workspace/OpenVPRLab
action=${1:?Choose tests or all}
case "$action" in tests|all) ;; *) exit 2 ;; esac
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
py=/home/wt/.conda/envs/VPR/bin/python
entry=scripts/chapter3_hard_rank.py
root=logs/chapter3_hard_rank_v2
CUDA_VISIBLE_DEVICES='' "$py" -m pytest -q tests/test_chapter3_hard_rank.py tests/test_chapter3_injection.py
if [[ $action == tests ]]; then exit 0; fi
export CUDA_VISIBLE_DEVICES=1
mkdir -p "$root"
exec 9>logs/query_relation_screen_v1.lock
flock -n 9 || { echo 'Another experiment holds the shared lock'; exit 1; }
export CHAPTER3_RANK_SHARED_LOCK=held
"$py" -u "$entry" wait_gpu
run_item() {
    local output=$1
    shift
    local -a resume=()
    if [[ -e $root/$output ]]; then resume+=(--resume); fi
    "$py" -u "$entry" "$@" --output "$root/$output" "${resume[@]}"
}
run_item gallery prepare
for stage in smoke train; do
    for arm in last_ms cross_ms last_rank cross_rank; do
        run_item "${stage}_${arm}" train --stage "$stage" --arm "$arm"
    done
    run_item "${stage}_aggregate" aggregate --stage "$stage"
done
echo 'Chapter 3 hard ranking factorial complete.'
