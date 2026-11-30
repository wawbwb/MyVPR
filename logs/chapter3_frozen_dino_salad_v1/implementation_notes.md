# Fully frozen original Meta DINOv2 + SALAD: structural A/B/C

All artifacts in this independent directory. All historical source/results and cached weights remain read-only; no hashes or downloads. Only local original Meta dinov2_vitb14_pretrain.pth, local hub source/pretrainedFalse, strict local load.

## Backbone and common model

All12 DINO blocks, token/position embeddings, patch embedding and final norm are frozen/eval/no_grad. Raw L8/L10 anchors and post-norm L12/CLS are extracted dynamically for20x20(train280) or23x23(test322). No trainable tail or cloned norm, and no backbone parameter belongs to the optimizer. Frozen features are computed once per live-image microbatch; no persistent feature cache. Only the trainable head is checkpoint-recomputed.

Base/A/AB directly use the unmodified official repository SALAD(768,64,128,256,dropout.3);8448-d normalized output. A preserves full1,229,698-param Anchored-CCF (last-layer anchor plus cross-layer ConditionalComplement),rho.25. B preserves2 independent768-channel,32groups-of24 EMA residual modules,rho.15 each. A/B final projections zero-initialized. All arms instantiate common modules in the same RNG order; shared initial tensors exactly equal.

## C: CA-SALAD

Score-only residual: DWConv768groups3x3pad1biasFalse -> GELU -> zero Conv1x1(768,768,biasFalse);rho.15*rms(X).detach()*tanh(raw) changes only SALAD.score input. cluster_features continues reading X. Original shared scalar dust_bin and3-iteration Sinkhorn remain unchanged. This can change dustbin assignments indirectly but is not a spatially adaptive dustbin scoring head.

Token fusion: pool=mean(X);alpha=sigmoid(Linear1536->768([CLS,pool]));fused=alpha*CLS+(1-alpha)*pool; original token_features reads fused. Both signs retained. C has1,777,152 added parameters. Zero score residual does not make full C identity because token fusion changes the readout initially. C tests these two structural changes together, not independently.

CA uses original SALAD token/cluster normalization and cluster aggregation formula and directly imports its log_optimal_transport. Before training, compare this formula with original SALAD when score residual is zero and CLS equals spatial mean; numerical error must be below1e-5. A/B identity and independent B parameters also checked. All descriptors have8448 finite unit components at280/322 (unit vector norm, not individual component norms).

## Training and reporting

All4 arms use only standard GPS50m-filtered MultiSimilarityLoss/Miner. No margin loss, anchor, distillation or stage switching. seed42,2000 live GSV280 steps,32places x4views preferred after full ABC GPU forward/backward memory probe, otherwise16places consistently across all arms. At32places, match prior place schedule exactly; same deterministic view seeds. Microbatch8, full128(or64) descriptors jointly enter one loss/backward/update. AdamW all trainable params lr3e-4/wd1e-3,warmup100/cosine0,clip1,BF16/FP16.

Official SALAD dropout.3 retained. Non-reentrant checkpoint preserves RNG; every50-step model/optimizer/scaler checkpoint includes CPU/CUDA/Python/NumPy RNG states. Smoke3 updates verifies all enabled gradients nonempty/finite, source DINO gradients None and eval maintained. Step200/2000 loss/residual diagnostics only, no artificial score gates. c.score_context reports spatial score residual; c reports token-change norm versus original CLS.

Train/evaluate sequential base,A,AB,ABC. Only final2000 weights, only322 public evaluation: Pitts-val7608/Pitts-test6816/MSLS-val740. Report R@1/5/10 counts/percentages, trainable params, single-image FP32 full-model latency and adjacent/baseline paired flips/tests. No EMA or public-result weight/seed selection. Official aggregation architecture is retrained with a fully frozen backbone under the user protocol, not a full paper reproduction.

Prior FT2 results did not directly measure or prove gradient competition. Freezing is a new experimental intervention, not confirmation of that prior causal explanation.
