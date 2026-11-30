# SALAD single-arm reproduction attempt: protocol and implementation

Only `salad_base` is trained. No A/B/C, no original trained SALAD checkpoint, no downloads, no hashes, no Pitts30k-val evaluation. Original Meta DINOv2-B/14 comes from the existing local source and `dinov2_vitb14_pretrain.pth`. First8 blocks, embedding and tokens frozen/eval/no_grad; last4 blocks plus final norm and official repository SALAD trained together at the same learning rate.

## Primary sources and explicit differences

- [SALAD paper, implementation and results](https://arxiv.org/html/2311.15937v2#S4): FT4, 4epochs, 60places x4, lr6e-5, linear decay to20%, train224/test322, 64x128+256 dimensions, dropout.3.
- [Official main.py](https://github.com/serizba/salad/blob/main/main.py): public code currently uses AdamW weight_decay9.5e-9 and no active warmup. The requested experiment instead explicitly uses weight_decay1e-4 and warmup200. This implementation follows those explicit user settings and identifies both differences in the contract/report.
- [Official losses/miner](https://github.com/serizba/salad/blob/main/utils/losses.py): MS alpha1/beta50/base0 with dot product; cosine-similarity miner epsilon.1. Public code has no GPS filtering; user requires the existing50m negative mask, retained here and recorded as a difference.
- [Official data module](https://github.com/serizba/salad/blob/main/dataloaders/GSVCitiesDataloader.py): bilinear Resize/RandAugment3, official23cities, city order retained with in-city shuffle, drop_lastFalse. This implementation matches those high-level choices but uses a saved schedule and deterministic per-place view/augmentation seeds rather than promising the original random trajectory.

Paper table1's full descriptor gives MSLS-val92.2%, Pitts250k-test95.1%; Pitts30k-test is a different benchmark. The requested Pitts30k-test~92% goal is not the paper's tabulated Pitts250k number. The desired recall is a goal, never a promised outcome.

## Complete-epoch data protocol

62,514 local eligible places, each visited exactly once per epoch,4random views per visit. Four epochs give4,168updates. Normally60places/240images; the final batch of every epoch has54places/216images. This follows drop_lastFalse, avoids discarded/repeated/padded places and preserves complete-epoch coverage. No offline fixed small cache.

## GradCache details

1. For each microbatch, deterministic frozen prefix produces detached L8tokens once. Store those tokens, CPU/CUDA RNG state and the no-grad stochastic tail+SALAD output.
2. Concatenate all240descriptors (216at epoch tail), compute exactly one GPS-filtered full-batch MS loss, and differentiate w.r.t. descriptors.
3. Restore the saved RNG per microbatch, replay the trainable4blocks/norm/SALAD with the same dropout masks and differentiate the descriptor-gradient inner product. Accumulate every microbatch into one parameter gradient, then unscale/clip1/update once.
4. Restore the global RNG stream after the first pass so replay does not consume an additional independent stochastic draw.

No retrieval loss is computed separately per microbatch. Mathematical chain-rule equivalence is to direct backward using the same microbatch boundaries and stochastic masks; floating-point accumulation is not bit-identical under AMP. The direct-vs-cache quickcheck records zero descriptor replay difference, FP32relativegradientL2~5.54e-8 and BF16~0.00163. Three240image smoke updates are discarded before recreating clean original Meta weights and the same seeded SALAD initialization.

Selected microbatch60images (15places), BF16. Initial smoke peak allocated5010.15MiB /reserved5290MiB, below the desired8-12GB ceiling. Actual formal peak is logged separately and can change with the GPU environment. Frozen prefix tensors cached only within a step, not across the dataset. No EMA or intermediate public-set selection.

AdamW6e-5/wd1e-4, first200steps linear warmup then linear decrease to1.2e-5 at final4168. Final-only FP32 two-set evaluation, bilinear322+ImageNet normalization. Epoch1-4weights retained but only epoch4evaluated; complete-model FP32 batch1 latency measured on sharedGPU. Checkpoint includes trainable backbone/head tensors, optimizer/scaler/RNG states; frozen prefix is reloaded offline on resume.

## Scope and observed startup correction

Existing data-root shallow metadata scan encountered unreadable `/media/yjh`; it is skipped and recorded in `dataset_inventory.json`, with no permission changes. An initial directory-scan failure is retained as `startup_failure_*.json`. No training updates happened before this correction. Other historical directories remain read-only, except the user-cancelled MixVPR run's own stop record/report.

Dataset directory presence is not a validation of complete images or standard benchmark metadata. Only Pitts30k-test and MSLS-val will run. Nordland, AmsterTime and17Places paths are listed for possible future work, not automatically evaluated.
