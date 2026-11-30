# Frozen DINO CAR-SALAD two-arm verification

New training only arm_car,arm_v1ab_car. Reuse v1 base/A/AB metrics and query hits; no old weights copied or trained. Original cached Meta DINOv2-B/14 only, strictly offline;12blocks+norm frozen/eval/no_grad. No file/tensor/history/source hashes or downloads. No C1/C2/token modification in model.

Preserve exact v1 schedule/place IDs/view seeds,batch32x4=128,microbatch8,seed42,2000 live GSV280 steps,BF16,AdamW3e-4/wd1e-3,warmup100/cosine0,clip1. A unchanged rho.25;B2 independent EMA residuals rho.15. Official SALAD768/64/128/256/dropout.3,8448 dimensions. All A/B/SALAD initial tensors match v1 by direct equality. No trained checkpoint transfer between arms.

CAR acts only after original OT-weighted local aggregation, before per-cluster norm. Transpose B128x64 to B64x128;LayerNorm128;Linear64x64 on cluster dimension;GELU;zero Linear128x128,biasFalse;.15*rms(clusters).detach()*tanh(raw) per cluster. Normalize128channels, transpose back B128x64 BEFORE flattening to preserve official layout; concatenate original256-d token branch and finalL2. Adds20,800params. Score,OT,dustbin,CLS/token features unchanged.

Each training microbatch explicitly returns (Z,per-image orthogonal penalty) through checkpoint,preserving dropout RNG. Gram in FP32 from normalized B64x128;all64*63 offdiagonal squared entries mean per image; concatenate all128 penalties then average. Single loss=full-batch GPS50m MS+.1*ortho, single joint backward/update. No margin/anchor loss, no stages. The standard inference path does not calculate ortho.

Smoke: exact FP32 descriptor identity on280/322; preserved v1 shared init; orthonormal clusters penalty0/identical clusters penalty1;three updates finite gradients for LN/mix/up and enabled A/B/SALAD;DINO gradNone. First zero-up step may yield zero upstream CAR gradients;second update checks each group unlocked. Save model/optimizer/scaler plus all RNG states every50steps. Activity200/2000 only,no artificial gates.

Only final2000 weights evaluated at322 on3sets. Pitts-test/MSLS-val query diagnostics extract local8192-d segment, reshape128x64,transpose64x128,renormalize each128-d cluster,report signed offdiagonal mean AND offdiagonal squared mean. This matches prior diagnosis signed metric .2064795/.1643211 for v1AB; it is not the same metric as squared orthogonal loss. Save per-query arrays. Report5model rows,allR@1/5/10,params,paired wins/losses/p and redundancy diagnostics. Single-seed and shared-GPU latency limitations retained.

Signed cosine .206 alone does not prove a harmful redundancy bottleneck; lower cosine does not imply higher recall. Interaction and regularizer are changed together, so this2-arm matrix cannot isolate their individual contributions. No public-result-based tuning,EMA,intermediate checkpoint or seed selection.
