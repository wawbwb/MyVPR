## Completed-run interpretation

The one prescribed arm completed all4168updates/four epochs, followed only by Pitts-test, MSLS-val and official-metadata Nordland322FP32 evaluation. No extra arms or tuning were launched. Final Nordland top20/hit arrays were rechecked directly against the official GT for all2760queries, with exact equality.

R@1 old -> aligned:
- Pitts6272/6816(92.0188%) ->6274/6816(92.0481%):+2,+.02934percentage points,109repairs/107harms,p=.94577.
- MSLS681/740(92.0270%) ->678/740(91.6216%):-3,-.40541points,14/17,p=.72010.
- Nordland1874/2760(67.8986%) ->1912/2760(69.2754%):+38,+1.37681points,236/198,p=.07560.

R@5/R@10 count changes: Pitts+8/+7,MSLS+1/+5,Nordland+41/+25. These are modest improvements in candidate recall, not a decisive recovery of the official pretrained performance. Single-seed/query-wise p values are uncorrected; Nordland frames are correlated.

The independent official-release control was2085/2760=75.54348%. The aligned model remains173hits/6.26812percentage points below it. The old gap was211hits, so this combined alignment closes38/211=18.01% of the original gap. Most of the gap is not resolved by this run. The evidence does not support attributing the original deficit solely to weight_decay,warmup,clipping or GPS filtering. This arm also switched to the exact upstream SALAD numerical path, so even its modest changes cannot be attributed to a unique hyperparameter.

Execution checks:4168finite-loss rows; first lr6e-5; final lr1.2e-5;max observed unscaled gradient norm2.99462 without clipping. Replay descriptor errors at steps1/200/4000/4168 were all0. Both FP32/BF16 direct/pass1/pass2 dropout masks matched exactly in preflight. Thus this run gives no evidence of a missing dropout-replay synchronization bug. Exact replay validates GradCache for its own sampled masks; it does not mean its stochastic masks or arithmetic are bitwise identical to official full240-image FP16 training.

Remaining disclosed deviations/unknowns: required BF16 micro60 GradCache versus upstream directFP16; retained deterministic place/view/RandAugment ordering versus upstream pandas/worker random ordering; fixed seed42/finalepoch4 evaluation versus official main's intermediate validation/top3+last saving. The released checkpoint's exact selected epoch/seed was not established. None of these is proven by this experiment to be the unique cause of the remaining gap.

Efficiency:29.770177M trainable parameters;103.42min training;5010.15MiB peak allocated;FP32 batch1 latency25.04ms on sharedGPU. This is the same model architecture/parameter count as the old baseline; differently timed latency measurements are not evidence of an architectural speed improvement.

The prior SP-CLF result69.3478% and aligned baseline69.2754% are from different training settings; their numerical proximity is not a valid new module ablation. Likewise historical B72.6812% remains a preserved earlier result, not a freshly tested improvement on this aligned baseline. Any future module claims require training-matched controls. This run ends here with all checkpoints/query evidence preserved and no automatic follow-up training.
