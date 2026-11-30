# SALAD SP-CLF / F128 single-factor experiments

Historical baseline and B weights/directories are read-only. Only arm_a_spclf and arm_b_f128 are trained, from original local Meta DINO and the exact same seed42 SALAD initial tensors. No hashes or training-image/model downloads for these arms; official evaluation metadata was downloaded later at explicit user request. No Pitts-val/AmsterTime evaluation, extra runs, or intermediate public checkpoint selection.
Protocol:62514GSVplaces per epoch,4epochs/4168updates;60placesx4images,drop_last=False,micro60 BF16 exact two-pass GradCache; train224 bilinear Resize+RandAugment3,final322 FP32. Frozen blocks0-7; train8-11+norm. AdamW6e-5/wd1e-4,warmup200 then linear to1.2e-5,clip1,seed42. Standard GPS50m MS(alpha1,beta50,base0) + cosine MSMiner(epsilon.1). No Anchored-CCF, orthogonal, anchor, or retrieval-margin loss.
SP-CLF fuses indices8/10/11, NOT layers7/9/11: new LN on indices8/10, native final LN on index11, trainable3x768 logits[-2.2,-2.2,0]. This requested initial mixture is intentionally not an identity initialization. CLS remains original final-norm CLS.
F128: two independent EMARes128/G16/rho.15 after SALAD.cluster_features, strict zero output projections; score, dustbin/Sinkhorn and global token branches retain original structure and clean768-d inputs. These branches are trainable and may learn different weights; unchanged architecture/input routing does not mean fixed training trajectories.

Initialization provenance: no standalone initial SALAD checkpoint exists in the sealed baseline directory. The original seed42 constructor is replayed exactly; new common DINO/SALAD tensors are checked elementwise against it. Baseline schedule/place IDs and view/augmentation seed rule are reused without change.

## Nordland protocol and provenance

Primary: Winter gallery27592 frames; Summer query frames0,10,...,27590 (2760). Positives have abs(frame difference)<2, exactly+/-1 frame. The local directory names are reversed seasonally: queries contains Winter, database contains Summer, verified visually at0/6000/15000/25000. Frame indices are read from provided filenames and checked against the complete aligned0..27591 sequence.
Official SALAD dbImages/qImages/gt.npy and NordlandDataset.py were downloaded at user request into official_nordland/. All2760 official positive sets exactly match the implemented sampling/tolerance; all27592 database IDs match. Thus missing metadata has been resolved and does not require restarting inference/training. Official ref/query filenames do not encode season; seasonal direction follows user specification and local visual evidence. Pixel equivalence with the official VPR-Bench image archive is not verified, which is not evidence of a corrupt local dataset. Official loader: https://github.com/serizba/salad/blob/main/dataloaders/val/NordlandDataset.py .
Appendix: historical Summer-gallery/Winter-query27592 protocol with provided pseudo-UTM25m positives (approximately+/-10 frames), unchanged. Primary and appendix differ in direction, query sampling, and tolerance; their percentages cannot be directly subtracted as model gains.

## Main recalls and exact hits

| Model | Dataset | Queries | R@1 | R@5 | R@10 | Delta R@1 count vs base |
|---|---|---:|---|---|---|---:|
| salad_base | pitts-test | 6816 | 6272 (92.0188%) | 6555 (96.1708%) | 6641 (97.4325%) | +0 |
| salad_base | msls-val | 740 | 681 (92.0270%) | 710 (95.9459%) | 713 (96.3514%) | +0 |
| salad_base | nordland-salad | 2760 | 1874 (67.8986%) | 2278 (82.5362%) | 2398 (86.8841%) | +0 |
| salad_base | nordland-legacy | 27592 | 21807 (79.0338%) | 24727 (89.6166%) | 25600 (92.7805%) | +0 |
| arm_b | pitts-test | 6816 | 6279 (92.1215%) | 6569 (96.3762%) | 6635 (97.3445%) | +7 |
| arm_b | msls-val | 740 | 675 (91.2162%) | 710 (95.9459%) | 719 (97.1622%) | -6 |
| arm_b | nordland-salad | 2760 | 2006 (72.6812%) | 2400 (86.9565%) | 2516 (91.1594%) | +132 |
| arm_b | nordland-legacy | 27592 | 22900 (82.9951%) | 25427 (92.1535%) | 26103 (94.6035%) | +1093 |
| arm_a_spclf | pitts-test | 6816 | 6270 (91.9894%) | 6550 (96.0974%) | 6631 (97.2858%) | -2 |
| arm_a_spclf | msls-val | 740 | 682 (92.1622%) | 713 (96.3514%) | 719 (97.1622%) | +1 |
| arm_a_spclf | nordland-salad | 2760 | 1914 (69.3478%) | 2324 (84.2029%) | 2439 (88.3696%) | +40 |
| arm_a_spclf | nordland-legacy | 27592 | 21882 (79.3056%) | 24680 (89.4462%) | 25564 (92.6500%) | +75 |
| arm_b_f128 | pitts-test | 6816 | 6260 (91.8427%) | 6576 (96.4789%) | 6638 (97.3885%) | -12 |
| arm_b_f128 | msls-val | 740 | 672 (90.8108%) | 714 (96.4865%) | 718 (97.0270%) | -9 |
| arm_b_f128 | nordland-salad | 2760 | 1829 (66.2681%) | 2223 (80.5435%) | 2354 (85.2899%) | -45 |
| arm_b_f128 | nordland-legacy | 27592 | 22063 (79.9616%) | 24813 (89.9282%) | 25665 (93.0161%) | +256 |

## Baseline versus paper Nordland reference

Read-only baseline local-fallback primary Nordland R@1=1874/2760=67.8986%, difference from requested paper76.0% reference -8.1014 percentage points. This is a comparison, not a performance guarantee or proof that mirror/preprocessing equals VPR-Bench.

## Exact paired McNemar tests

| Reference -> candidate | Dataset | Rank | Repairs | Harms | Net | Two-sided p |
|---|---|---:|---:|---:|---:|---:|
| salad_base -> arm_a_spclf | pitts-test | 1 | 103 | 105 | -2 | 0.9447431 |
| salad_base -> arm_a_spclf | pitts-test | 5 | 52 | 57 | -5 | 0.7018112 |
| salad_base -> arm_a_spclf | pitts-test | 10 | 29 | 39 | -10 | 0.2749904 |
| salad_base -> arm_a_spclf | msls-val | 1 | 15 | 14 | +1 | 1 |
| salad_base -> arm_a_spclf | msls-val | 5 | 6 | 3 | +3 | 0.5078125 |
| salad_base -> arm_a_spclf | msls-val | 10 | 7 | 1 | +6 | 0.0703125 |
| salad_base -> arm_a_spclf | nordland-salad | 1 | 242 | 202 | +40 | 0.06406859 |
| salad_base -> arm_a_spclf | nordland-salad | 5 | 165 | 119 | +46 | 0.007470603 |
| salad_base -> arm_a_spclf | nordland-salad | 10 | 132 | 91 | +41 | 0.007256259 |
| salad_base -> arm_a_spclf | nordland-legacy | 1 | 1900 | 1825 | +75 | 0.2253302 |
| salad_base -> arm_a_spclf | nordland-legacy | 5 | 1071 | 1118 | -47 | 0.3255173 |
| salad_base -> arm_a_spclf | nordland-legacy | 10 | 816 | 852 | -36 | 0.391463 |
| salad_base -> arm_b_f128 | pitts-test | 1 | 96 | 108 | -12 | 0.4412858 |
| salad_base -> arm_b_f128 | pitts-test | 5 | 62 | 41 | +21 | 0.04823365 |
| salad_base -> arm_b_f128 | pitts-test | 10 | 36 | 39 | -3 | 0.8175539 |
| salad_base -> arm_b_f128 | msls-val | 1 | 8 | 17 | -9 | 0.1077521 |
| salad_base -> arm_b_f128 | msls-val | 5 | 4 | 0 | +4 | 0.125 |
| salad_base -> arm_b_f128 | msls-val | 10 | 6 | 1 | +5 | 0.125 |
| salad_base -> arm_b_f128 | nordland-salad | 1 | 171 | 216 | -45 | 0.02518317 |
| salad_base -> arm_b_f128 | nordland-salad | 5 | 100 | 155 | -55 | 0.0006904769 |
| salad_base -> arm_b_f128 | nordland-salad | 10 | 83 | 127 | -44 | 0.002914535 |
| salad_base -> arm_b_f128 | nordland-legacy | 1 | 1857 | 1601 | +256 | 1.436232e-05 |
| salad_base -> arm_b_f128 | nordland-legacy | 5 | 1068 | 982 | +86 | 0.06044567 |
| salad_base -> arm_b_f128 | nordland-legacy | 10 | 792 | 727 | +65 | 0.1005364 |
| arm_b -> arm_b_f128 | pitts-test | 1 | 84 | 103 | -19 | 0.1879333 |
| arm_b -> arm_b_f128 | pitts-test | 5 | 58 | 51 | +7 | 0.5657001 |
| arm_b -> arm_b_f128 | pitts-test | 10 | 38 | 35 | +3 | 0.8151212 |
| arm_b -> arm_b_f128 | msls-val | 1 | 12 | 15 | -3 | 0.701108 |
| arm_b -> arm_b_f128 | msls-val | 5 | 5 | 1 | +4 | 0.21875 |
| arm_b -> arm_b_f128 | msls-val | 10 | 3 | 4 | -1 | 1 |
| arm_b -> arm_b_f128 | nordland-salad | 1 | 131 | 308 | -177 | 1.624128e-17 |
| arm_b -> arm_b_f128 | nordland-salad | 5 | 59 | 236 | -177 | 3.117553e-26 |
| arm_b -> arm_b_f128 | nordland-salad | 10 | 43 | 205 | -162 | 1.763711e-26 |
| arm_b -> arm_b_f128 | nordland-legacy | 1 | 1284 | 2121 | -837 | 5.176681e-47 |
| arm_b -> arm_b_f128 | nordland-legacy | 5 | 678 | 1292 | -614 | 4.404445e-44 |
| arm_b -> arm_b_f128 | nordland-legacy | 10 | 480 | 918 | -438 | 4.629298e-32 |
Single seed; p values uncorrected. Nordland frames are correlated, so query-wise binomial p values do not establish independent sequence-level significance.

## SP-CLF final layer weights (across768channels)

| Block index | Mean softmax weight | Population std |
|---|---:|---:|
| 8 | 0.09021097 | 0.00034162 |
| 10 | 0.09027079 | 0.00036027 |
| 11 | 0.81951815 | 0.00069166 |

## Query-only mechanism diagnostics

| Model | Dataset | Signed offdiag cosine | Squared offdiag mean | Nonlast/fused norm | Nonlast/weighted-last norm | B0 residual | B1 residual |
|---|---|---:|---:|---:|---:|---:|---:|
| salad_base | pitts-test | 0.1652084 | 0.095449843 | n/a | n/a | n/a | n/a |
| salad_base | msls-val | 0.1230643 | 0.070033887 | n/a | n/a | n/a | n/a |
| salad_base | nordland-salad | 0.19825601 | 0.11091719 | n/a | n/a | n/a | n/a |
| arm_b | pitts-test | 0.16298551 | 0.094250282 | n/a | n/a | 0.030705305 | 0.034977957 |
| arm_b | msls-val | 0.12181426 | 0.068733356 | n/a | n/a | 0.031479826 | 0.035196473 |
| arm_b | nordland-salad | 0.1792222 | 0.10132289 | n/a | n/a | 0.034147109 | 0.038267568 |
| arm_a_spclf | pitts-test | 0.16638172 | 0.095431251 | 0.10017228 | 0.10559088 | n/a | n/a |
| arm_a_spclf | msls-val | 0.12278625 | 0.068549692 | 0.098315992 | 0.10340455 | n/a | n/a |
| arm_a_spclf | nordland-salad | 0.18700808 | 0.10414322 | 0.096421581 | 0.10154426 | n/a | n/a |
| arm_b_f128 | pitts-test | 0.16888654 | 0.097788845 | n/a | n/a | 0.0081804969 | 0.0080871471 |
| arm_b_f128 | msls-val | 0.12387264 | 0.069874195 | n/a | n/a | 0.0081282211 | 0.0080173128 |
| arm_b_f128 | nordland-salad | 0.18059405 | 0.10553426 | n/a | n/a | 0.0081841312 | 0.0080629884 |
Nonlast contribution is per-query Frobenius norm of the summed weighted indices8/10 features divided by fused features (or weighted index11 features). It is not an additive causal attribution or merely the softmax weight sum. Primary Nordland diagnostics use only2760Summer queries.

## Efficiency

| Model | Trainable M | FP32 batch1 ms | Training min | Peak allocated MiB |
|---|---:|---:|---:|---:|
| salad_base | 29.770177 | 29.0658 | 88.478 | 5010.154 |
| arm_b | 30.951553 | 20.4860 | 77.854 | 5499.308 |
| arm_a_spclf | 29.775553 | 33.7372 | 97.781 | 5145.481 |
| arm_b_f128 | 29.803265 | 26.6800 | 95.400 | 5069.920 |
Historical efficiency values reused from original runs; shared-GPU timing can fluctuate. Compare theoretical structure/parameter differences separately from measured latency.

## Incremental R@1 findings

- salad_base -> arm_a_spclf: pitts-test: -2, msls-val: +1, nordland-salad: +40, nordland-legacy: +75.
- salad_base -> arm_b_f128: pitts-test: -12, msls-val: -9, nordland-salad: -45, nordland-legacy: +256.
- arm_b -> arm_b_f128: pitts-test: -19, msls-val: -3, nordland-salad: -177, nordland-legacy: -837.

## Completed-run analysis

All two requested arms completed4168updates/four epochs and final-only evaluation. No additional training was launched. Every model's stored primary Nordland hit arrays were rechecked directly against downloaded official GT across all2760queries; all are exactly equal (final_official_GT_checks.json). No hashes.

Primary R@1 counts in Pitts/MSLS/Nordland order:
- Baseline6272/681/1874.
- Historical B7686279/675/2006: versus baseline+7/-6/+132.
- SP-CLF6270/682/1914: versus baseline-2/+1/+40.
- F1286260/672/1829: versus baseline-12/-9/-45; versus B768-19/-3/-177.

SP-CLF: Pitts and MSLS R@1 are essentially unchanged; Nordland rises+1.4493percentage points with242repairs/202harms,p=.06407. Nordland R@5/R@10 rise46/41. Its learned layer means.090211/.090271/.819518 remain close to initialization, while actual nonlast/fused feature norm ratio is about10% on Pitts. Thus it participates in forward computation, but broad consistent retrieval gains are not established. Preserve this positive/uncertain direction without presenting it as proven across datasets.

F128: primary Nordland R@1/R@5/R@10 all decrease(-45/-55/-44) versus baseline. Pitts R@5 improves21 and MSLS R@5/R@10 improve4/5, so this is not failure of every metric, but it does fail the primary R@1 objective on all3sets. Nordland R@1 versus baseline171repairs/216harms,p=.02518; versus B768131/308,p=1.62e-17. Query-wise p values are uncorrected and sequential Nordland frames are correlated.

The legacy Nordland protocol gives F128+256 R@1 hits, whereas primary official-metadata protocol gives-45. These protocols change direction, sampling and tolerance jointly; do not substitute legacy gains for the main result or attribute their disagreement exclusively to tolerance.

F128 residual means are only approximately.80-.82% per block, versus about3-4% for B768. Cluster signed cosine/squared means do not support an across-dataset decorrelation claim. Reduced feature-dimensional attention may behave differently, but this run does not uniquely identify why: B768 versus F128 jointly changes insertion location, channel/group width and parameter count. The original score branch receives unmodified768features in F128; this proves clean input routing, not that its learned scores/assignments remain equal to baseline after joint training.

New-parameter counts: SP5376,F12833088,B7681181376. F128 uses97.20% fewer added parameters than B768, but this efficiency saving did not preserve B768 retrieval gains. Total trainable counts29.775553M/29.803265M for SP/F128. Train97.78min/95.40min, peak5145.48/5069.92MiB. Shared-GPU latency33.74/26.68ms must not be treated as isolated hardware speed comparisons against differently timed historical runs.

Independent official-release control (stored only in /tmp/salad_official_nordland_probe_20261130/result.json) scored2085/2760=75.5435%, whereas the local replicated baseline scores1874/2760=67.8986% on the same mapping/GT. This supports a substantial model/replication difference rather than a major8point evaluation error. This control is not a fifth matched training arm and must be reported separately.

Disposition: preserve B768's observed Nordland gain and SP-CLF's limited/uncertain gain; archive this F128 configuration as unsuccessful for the R@1 objective. No successful combined A/B/C model is established by these two independent arms. Resolve the local baseline versus official-release discrepancy before making paper-level absolute-performance claims or assuming that combining the two modules will be beneficial.
