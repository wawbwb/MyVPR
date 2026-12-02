# MyVPR

The final experiments use DINOv2-B/14 and SALAD for global visual place
recognition, with an optional pure top-20 local reranker. The repository
contains code. Data, checkpoints, experiment outputs and research notes
are stored locally.

## Chapter 3

The final frontend combines SCDN, BCD-MS and three-step DICW.
[src/chapter3_final](src/chapter3_final) contains the modules.
[scripts/chapter3_final](scripts/chapter3_final) exposes training and
322 x 322 FP32 evaluation, including white/nonwhite cluster statistics
and SCDN gate diagnostics.

Set up the official SALAD and Meta DINOv2 source checkouts and their local
data layout first. The scripts use the repository as the default data root.
Set `MYVPR_ROOT` to override it, and `SALAD_SOURCE` to point to a local
official SALAD source checkout. The default layout is
`logs/salad_official_repro_server2_20261201/source`, with the official
training data links under its sibling `data/`. DINOv2 source and its base
weights are expected under `.cache/torch/hub`. Use a fresh run directory
inside `logs/` for new outputs.

```bash
export PYTHONDONTWRITEBYTECODE=1
export MYVPR_RUN_DIR="$PWD/logs/chapter3_final"
python -B scripts/chapter3_final/train.py s25_scdn_bcd_dicw --preflight
python -B scripts/chapter3_final/train.py s25_scdn_bcd_dicw
python -B scripts/chapter3_final/evaluate.py s25_scdn_bcd_dicw
```

## Chapter 4

[src/stage2_rerank](src/stage2_rerank) contains PCA-Res, foreground-weighted
dual-softmax matching and the flow kernels. The original local-flow
score is used by R3_c3 and R3_base. The residual and pure angular
variants have their own matching checkpoints.

[scripts/chapter4_final](scripts/chapter4_final) provides the shared
GSV-Cities schedule, PCA fitting, head training, archived Top-20 evaluation
and the fixed-query CUDA-event latency benchmark. The frozen weights and
coarse candidates are loaded from local archives. To use an existing
schedule and PCA without refitting them, point `MYVPR_STAGE2_ASSETS` to
that archive.

```bash
export PYTHONDONTWRITEBYTECODE=1
export MYVPR_RUN_DIR="$PWD/logs/chapter4_final"
export MYVPR_STAGE2_ASSETS="$PWD/logs/stage3_unified_v1"
python -B scripts/chapter4_final/train_stage3.py train R3_res_scale_flow
python -B scripts/chapter4_final/evaluate_stage3.py Ch3_Final R3_res_scale_flow
```

The chapter pipelines use PyTorch 2.1, torchvision, PyTorch Lightning 2.1,
FAISS CPU, NumPy, SciPy and the dependencies of the official SALAD checkout.
The expected model inputs are RGB images with ImageNet normalization.
The three benchmark splits are Pitts30k-test, MSLS-val and the official
Nordland test split with inclusive ±1 frame tolerance.
