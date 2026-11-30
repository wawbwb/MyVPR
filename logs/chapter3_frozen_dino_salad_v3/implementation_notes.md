# Frozen SALAD v3: two C1-only verification arms

Only train arm_c1 and arm_v1ab_c1; fresh seed42 initialization, not continuation of v1/v2 checkpoints. Reuse v1 base/A/AB metrics, query hits and latency metadata only (7042/6128/639;7060/6118/633;7085/6127/644). No old checkpoint copying, hashes, downloads or historical writes.

All original Meta DINOv2-B/14 blocks+norm frozen/eval/no_grad. Same post-norm L12/CLS and raw L8/L10 as v1. Base SALAD official768/64/128/256/dropout.3, output8448. A full Anchored-CCF unchanged, rho=.25. B2 independent EMA-Res unchanged,rho=.15. C1 depthwise768groups3x3pad1biasFalse/GELU/zero1x1(768,768,biasFalse),score-input RMS-tanh residual rho=.15; SALAD.cluster_features input and original CLS token_features input unchanged. Original scalar dustbin and Sinkhorn3 retained.

C2 code/classes, initialization, parameters and token modifications are completely removed. Head common initial tensors including C1 match v1 directly; both new models give the same FP32 zero-step descriptor as base. Smoke3 full-batch updates verifies finite trainable gradients, frozen source gradNone, 8448-d unit outputs on both grids, independent B weights and CA formula equivalence. CLS relative change is recorded as0.

Exactly reuse v1 place/view schedule, batch_places32,4views/place, microbatch8,2000 live GSV280 steps, BF16,AdamW3e-4/wd1e-3,warmup100/cosine0,clip1,pure GPS50m MS. No margin/anchor/stage switching. Frozen features once per microbatch; checkpoint only trainable head with dropout RNG preservation; full128 descriptors enter one joint loss/backward/update. Save recovery every50steps with model/optimizer/scaler and CPU/CUDA/Python/NumPy RNG. Step200/2000 residual diagnostics only. No activity-based stop gate or persistent feature cache.

Final2000 weights only, public322 only on Pitts-val7608/Pitts-test6816/MSLS-val740. Five-row report shows3 reused and2 fresh models, fullR@1/5/10, params, full-model FP32 latency and exact paired wins/losses/p for AB->AB_C1,base->C1,base->AB_C1. Additional reference pairs included. Single-seed/uncorrected p limits retained. No EMA, intermediate public weight choice or new seed choice.

Prior positive C1 increment was conditional on v2 AB with rhoA=.05. This experiment tests C1 standalone and its transfer to v1 AB at rhoA=.25; general effectiveness is not assumed in advance.
