# DINO-GeM v1 implementation contract

- Isolated new experiment; no historical writes, file/tensor hashes, or network downloads.
- Prefer cached original Meta `dinov2_vitb14_pretrain.pth`. Load local torch.hub source with `source=local, pretrained=False`, then strict local checkpoint load. BoQ package extraction is an offline fallback only.
- Twelve DINO blocks remain frozen, eval, and no_grad. Raw spatial block outputs at 8/10/12 match the historical Anchored-CCF input convention. CLS is excluded; feature map size is read from the current image.
- Baseline: GeM p=3 (trainable), LayerNorm(768), Linear(768,768), L2 normalization. FP32 GeM powers/clamp avoid mixed precision overflow. Identical common head initialization for all four arms.
- A: complete historical CleanCRG equivalent of AnchoredConditionalNeck, 1,229,698 parameters, last-layer anchor plus parallel cross-layer ConditionalComplement; only output projections zero; rho=.25.
- B: two independent 768-channel EMA-Res modules, 32 groups of 24, shared axis Conv1x1 within a block, GroupNorm, depthwise Conv3x3, zero output Conv1x1; rho=.15 each.
- C: global GeM plus 2x2 AdaptiveAvgPool2d, per-region shared Linear(768,192), row-major concatenation; sigmoid Linear(1536,768) mixture and common LN/Linear head. C initialization follows the requested formula and is not identity; A/B zero residuals are checked separately.
- C includes both structural pooling and a loss change. The requested four-arm matrix can establish only their combined contribution, not their individual causal effects.
- Same seed42, 2000 live-image batches, 280 only for training, 322 only for public evaluation. Full GSV sampling. The same SeedSequence-based view schedule is used by every arm and resume. Probe 32x4 first using the complete ABC forward/backward; fallback to 16x4 on OOM. Use one common batch size for all arms.
- Frozen DINO features are extracted once per microbatch; non-reentrant checkpoint recomputes only the trainable head. All descriptors in the full batch jointly enter a single metric loss/backward/update; this is not independent small-batch training.
- AdamW lr3e-4 wd1e-3, warmup100 then cosine to zero at2000, clip1, BF16/FP16. No BoQ or anchoring loss. MS uses repository MultiSimilarityLoss/Miner with GPS50m-safe negatives. ABC adds .5*mean(relu(.10+hardestNegative-hardestPositive)), GPS25m.
- Smoke: both grids, common initial parameters, A/B identity, gradients for three updates, frozen grad=None, finite normalized 768-d descriptors. No activity gate. Step200/2000 diagnostics only.
- Save resumable checkpoint every50 steps, final step2000 only. Sequential baseline, A, AB, ABC, each evaluated immediately after training at322 on all three standard public sets. No intermediate public weight selection or EMA.
- FP32 single-image latency includes frozen DINO and the full aggregation head. Ten warmups, fifty timed CUDA forwards; record GPU sharing caveat.
- Final report includes all R@1/5/10 counts and percentages, trainable parameters, latency, baseline comparisons, adjacent-arm wins/losses and uncorrected exact paired tests. The previous BoQ baseline counts are not reused as this trained GeM baseline.
