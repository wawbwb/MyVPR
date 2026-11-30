# DINOv2 Signed-GeM FT2 v1

All new source, checkpoints, schedules and reports live here. Existing experiments and cached Meta weights are read-only; no file/tensor hashing and no downloads.

## Model and gradient ownership

The original cached Meta DINOv2-B/14 is loaded strictly offline. A shared frozen/eval source computes blocks0..9 under no_grad, returning raw L8 and the full L10 token stream. Each arm owns independent trainable copies of blocks10/11 and the official final norm. The student tail processes all tokens including CLS, applies final norm, and exports post-norm L12 patches. L8/L10 have no gradient; L12 retains gradients through both tail blocks and norm. The unused frozen source tail is never used in predictions. Checkpoints include the trained student tail.

All common A/B/pooling/head parameters share seed42 initialization. ABC_struct and ABC_full have exactly identical state dictionaries. Every arm begins from original Meta initialization; no earlier arm's trained weights are reused.

A/B/C preserve dino_gem_v1 structures. A has the full1,229,698-parameter L12 anchor and parallel cross-layer complement, rho=.25. B has two independent768-channel/32-group EMA residual blocks, rho=.15 each. A/B zero-up projections give exact zero residual starts. C uses the specified global Signed-GeM plus2x2 average pooling/shared768->192 region projection/sigmoid1536->768 mixture, then common LN768/Linear768/L2 head. C is not identity initialized, consistent with its formula.

SignedGeM follows the exact requested signed-power formula, p initialized3, forward-clamped[1,6], magnitude floor1e-6, powers in FP32 under AMP. Tests check oddness, negative retention, zero cancellation, finite gradients, and clamp endpoints. Signed responses can cancel; sign retention does not guarantee better retrieval.

## Matched training and evaluation

All5 arms use seed42,2000 live GSV280 batches,4views/place, preferably32places; probe complete ABC_full forward/backward first and fall back16 only on OOM. At32places, the place schedule exactly equals v1, with the identical SeedSequence view rule. No persistent feature cache. Eight-image microbatches compute the frozen front once and recompute only trainable FT2+norm+head via non-reentrant checkpoint. All128(or64) descriptors jointly enter one loss/backward/update.

AdamW: tail+norm lr2e-5/wd1e-4; new modules+head lr3e-4/wd1e-3; both warmup100 then cosine0 at2000, globalclip1, BF16/FP16. Checkpoint every50steps contains backbone tail, head, optimizer and scaler. Base/A/AB/ABC_struct use GPS50m MS only; ABC_full adds .5*GPS25m batch-hard ReLU(.10+sneg-spos); no anchor. Step200/2000 residuals/loss are diagnostic only.

Smoke validates3 updates, frozen gradients None, all enabled trainable gradients nonempty/finite, both tail blocks/norm active,768-d unit finite descriptors on280/322, shared initialization, and independent B weights. Final2000 weights only,322 only, Pitts-val7608/Pitts-test6816/MSLS-val740; save per-query top20/hits and report R@1/5/10 counts/percentages, trainable params, latency, adjacent and baseline paired flips/tests.

The matrix isolates C structure and subsequent margin loss. It does not separately isolate signed pooling, FT2 and post-norm when compared with v1. No public-result tuning, seed selection, intermediate weight selection or EMA.
