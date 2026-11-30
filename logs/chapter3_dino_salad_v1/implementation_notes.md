# DINOv2 FT2 + SALAD: queued four-arm experiment

All artifacts and new source remain in this directory. Previous experiments and original cached Meta weights stay read-only. No file/tensor/source/history hashing, no weight downloads, no280 public evaluations.

## Queue and baseline scope

queue_launch.py imports standard-library modules only. It waits for chapter3_dino_sgem_ft2_v1/status.json phase=complete, all5 non-skipped scope arms, all5 step2000 completion records and final checkpoints, all15 public322 result JSON/NPZ pairs with expected query counts, and its final report. Checks read small metadata only; do not read old checkpoint bytes. Failed/stopped predecessor never triggers SALAD. After successful completion, acquire the shared GPU file mutex and retain it through exec via an inherited file descriptor. Only then import torch/load models/run smoke. launch.py independently guards predecessor completion, even for direct manual launches. The queue PID remains the training PID after exec. Waiting consumes no GPU memory.

Use the unmodified repository src.models.aggregators.salad.SALAD (CVPR2024) with768channels,64clusters,128cluster_dim,256token_dim,dropout.3. Output dimension8448. This is the official aggregator architecture, retrained under the user FT2/2000-step protocol, not reproduction of the paper's complete training protocol or a published checkpoint's accuracy.

## Model and training

Original local Meta DINOv2-B/14 checkpoint only, source=local/pretrained=False plus strict offline state load. Shared first10 blocks stay eval/frozen/no_grad, provide raw L8 and full L10 tokens. Every arm owns trainable copies of blocks10/11 and official norm; apply norm to both last patch tokens and CLS. A changes patches via full Anchored-CCF (L12 anchor plus parallel L8/L10/L12 conditional complement), rho.25, zero-up. B is2 independently initialized768-channel EMA residual blocks,32groups of24, rho.15 each, zero-up. CLS passes unchanged to SALAD. No GeM or additional fc is registered.

Base/A/AB use GPS50m-filtered standard MS. ABC has identical model and initial weights to AB, only adds .5*mean(ReLU(.10+hardest GPS25m-negative-hardest-positive)). C has no parameters or inference operations. Every arm trains from original Meta initialization, with common seed42 weights and image sequence.

2000 real GSV280 batches,32places x4views if full ABC memory probe fits, otherwise16places; same batch size all4arms. At32places, exactly reuse prior place schedule and SeedSequence view rule. Eight-image microbatches, shared whole-batch loss and one backward/update. Frozen prefix computed once; non-reentrant checkpoint recomputes trainable FT2/norm/A/B/SALAD with preserve_rng_state=True.

SALAD retains official dropout.3 during train and disables it during eval. All arms start with common CUDA RNG; CPU/CUDA/Python/NumPy RNG states saved/restored every50steps alongside model/optimizer/scaler to preserve stochastic dropout on resume. Backbone tail/norm AdamW lr2e-5 wd1e-4; A/B/SALAD lr3e-4 wd1e-3; warmup100 then cosine0 at2000, clip1, BF16/FP16. No anchor or stage switching.

After predecessor completes, smoke validates exact step0 eval identity across4arms, exact AB/ABC full initial state, independent B weights, unit finite8448-d outputs on280/322, three-step gradients for all trainable parameters, frozen grad=None, and zero dead-zone gradient. Step200/2000 residual/loss diagnostics never gate progress. Final2000 weights only,322 only, Pitts-val7608/Pitts-test6816/MSLS-val740. Report R@1/5/10 counts/percentages, trainable params, FP32 single-image full-model latency, adjacent and baseline paired query wins/losses/exact uncorrected tests. No EMA, intermediate public weight selection or seed selection.
