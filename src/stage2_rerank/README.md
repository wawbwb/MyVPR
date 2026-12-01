# Chapter4 pure Stage2 reranking

Self-contained PyTorch/NumPy core extracted from the archived v2 experiment.
No backbone, weight files, public data, feature caches or figures are bundled.
All numerical constants below are inherited from v2; this is not a claim of a
mathematically constant-free method. No new empirical parameter is introduced.

## Inputs and frozen first stage

Keep the trained DINOv2-B/14+SALAD fully frozen and in eval mode. Obtain normed
last-layer patch tokens `[B,N,768]` and Sinkhorn dustbin probabilities `[B,N]`.
`foreground_prior(P_dust)` returns the raw `1-P_dust` map and the per-image
mean-normalized prior used for matching. Read `P_dust` from the last/dustbin row
of `get_matching_probs(scores, dust_bin, 3).exp()` **before** discarding that row.
Sinkhorn column sums are not assumed to be exactly1 after finite iterations.

Training uses224x224(16x16 patches); evaluation uses322x322(23x23),FP32,
autocast/TF32 disabled. v2 readout first unit-normalizes768d patches and rounds
them toFP16 in the CPU cache; `embed` casts them toFP32 and unit-normalizes again.
Preserve this ordering when comparing with archived v2 predictions.

## PCA and heads

`select_training_places` samples1000distinct places from v2's training-only split
with NumPy default_rng42. Supply one deterministic clean image per place, in the
saved manifest order, at224px. `fit_pca128` consumes exactly256000FP32 unit patch
vectors, accumulating FP32 covariance and taking128eigenvectors without whitening.
It does not perform image sampling, preprocessing, feature extraction or downloads.
Reuse archived `pca_128.pt` when reproducing existing runs.

`RerankHead('r1',pca)` has a trainable PCA-initializedLinear768->128 main path
and LN768->Linear768,256->GELU->Linear256,128 residual. Only the last residual
linear(weight+bias) starts at zero. Output128d vectors are unit-normalized.
`r2` enables foreground-weighted dual-softmax matching; `r3` additionally requires
`geo_kind='geo_local_flow'` and performs local-neighborhood displacement consistency.
The archived state_dict names(main,res,log_tau,log_alpha,geometry) are preserved.
Load only a matching r1/r2/r3 checkpoint. PCA main weight AND bias remain trainable
in original v2; freezing `head.main.requires_grad_(False)` is a separate ablation.

## Pure Top20 inference

```python
import torch
from src.stage2_rerank import RerankHead, rerank_top20
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
pca=torch.load(pca_path,map_location='cpu',weights_only=True)
head=RerankHead('r3',pca,'geo_local_flow').to(device).eval()
head.load_state_dict(torch.load(head_path,map_location='cpu',weights_only=True))
with torch.inference_mode():
    ids,scores,order=rerank_top20(head,q_patch,db20_patch,q_prior,db20_prior,
                                 candidate_ids,grid=(23,23))
```

`q_patch` is `[1,529,768]`, `db20_patch` is `[20,529,768]`; priors are `[1,529]`
and `[20,529]`. All tensors share a device; candidate_ids has20entries.
Return `scores` is in original candidate order; returned IDs are sorted by pure
Stage2 score only. The API has no coarse score argument or calibration procedure.

## Exact v2 single-stage loss/schedule

Use the saved same-city61514-place training split and2076-update two-epoch
place/view/augmentation schedule. Frozen backbone extraction uses BF16/no_grad,
chunks60images. Stage2 isFP32. `mine` selects one hardest same-place positive
and4hardest different-place same-city negatives from frozen global descriptors.
PlaceID//100000 encodes city. `chunk_loss` sums5-way CE(log_alpha.exp()*scores)
over selected anchor indices and divides by the **full** image count. Accumulate
all anchor chunks60, clip gradient norm1, then update once per full batch.
Use AdamW3e-4,wd1e-4,warmup100steps then cosine to1e-5; see `learning_rate`.
Call `head.constrain()` after each update to preserve original temperature and
geometric-bandwidth bounds. log_alpha is used by training CE, not an extra
combination term at inference. Loss contains no auxiliary regularizer.

No training is performed by importing this package. R1/R2/R3 must be independently
initialized from the same PCA and seed42 for the corresponding controlled ablation.
Public evaluation retains candidateTop20 and official GT; Nordland uses winter27592,
summer2760,official frame tolerance±1. This package does not ship dataset loaders.
