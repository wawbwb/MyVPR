# SALAD matched four-epoch B / BC-margin experiment

Historical baseline and trained A are read-only. Only B and BC-margin are independently trained afresh. No downloads, hashes, AmsterTime or Pitts-val evaluation. Only final epoch4 checkpoint is evaluated; no public-test checkpoint/seed/EMA selection.
62514 GSV places per epoch,4epochs/4168updates;60placesx4images,drop_last=False (last216images),micro60 BF16 two-pass GradCache. Train224 with bilinear Resize and RandAugment3; final322 FP32. Frozen DINO blocks0-7, train8-11+norm and original SALAD8448-d. AdamW6e-5,wd1e-4,warmup200 then linear to1.2e-5,clip1,seed42. MS alpha1,beta50,base0,cosine miner epsilon.1,GPS50m. Original saved place/view/augmentation schedule and SALAD initialization retained.
B: two independent original EMARes768/G32/rho.15, strictly zero output projections. BC-margin has exactly the same architecture and initial tensors; only add .02*mean(relu(abs(offdiag(Fhat@Fhat.T))-.15)^2). Penalty is per-image and added in pass2 weighted micro_bs/full_bs. CLS remains unchanged. No Anchored-CCF in either new arm.
Nordland uses exactly the previous local Patch-NetVLAD mirror with author-provided pseudo-UTM25m labels (27592queries), NOT SALAD VPR-Bench split; do not compare directly with paper Nordland values.

## Recall and exact hits

| Model | Dataset | Queries | R@1 | R@5 | R@10 | R@1 delta vs base |
|---|---|---:|---|---|---|---:|
| salad_base | pitts-test | 6816 | 6272 (92.0188%) | 6555 (96.1708%) | 6641 (97.4325%) | +0 |
| salad_base | msls-val | 740 | 681 (92.0270%) | 710 (95.9459%) | 713 (96.3514%) | +0 |
| salad_base | nordland | 27592 | 21807 (79.0338%) | 24727 (89.6166%) | 25600 (92.7805%) | +0 |
| arm_a | pitts-test | 6816 | 6262 (91.8721%) | 6566 (96.3322%) | 6650 (97.5646%) | -10 |
| arm_a | msls-val | 740 | 672 (90.8108%) | 714 (96.4865%) | 721 (97.4324%) | -9 |
| arm_a | nordland | 27592 | 21402 (77.5660%) | 24394 (88.4097%) | 25359 (91.9071%) | -405 |
| arm_a_off | pitts-test | 6816 | 6262 (91.8721%) | 6566 (96.3322%) | 6650 (97.5646%) | -10 |
| arm_a_off | msls-val | 740 | 672 (90.8108%) | 714 (96.4865%) | 721 (97.4324%) | -9 |
| arm_a_off | nordland | 27592 | 21405 (77.5768%) | 24389 (88.3916%) | 25359 (91.9071%) | -402 |
| arm_b | pitts-test | 6816 | 6279 (92.1215%) | 6569 (96.3762%) | 6635 (97.3445%) | +7 |
| arm_b | msls-val | 740 | 675 (91.2162%) | 710 (95.9459%) | 719 (97.1622%) | -6 |
| arm_b | nordland | 27592 | 22900 (82.9951%) | 25427 (92.1535%) | 26103 (94.6035%) | +1093 |
| arm_bc_margin | pitts-test | 6816 | 6286 (92.2242%) | 6547 (96.0534%) | 6630 (97.2711%) | +14 |
| arm_bc_margin | msls-val | 740 | 676 (91.3514%) | 709 (95.8108%) | 718 (97.0270%) | -5 |
| arm_bc_margin | nordland | 27592 | 22114 (80.1464%) | 24871 (90.1384%) | 25694 (93.1212%) | +307 |

## Paired McNemar exact tests

| Reference -> candidate | Dataset | Rank | Repairs | Harms | Net | Two-sided p |
|---|---|---:|---:|---:|---:|---:|
| salad_base -> arm_a | pitts-test | 1 | 98 | 108 | -10 | 0.5307222 |
| salad_base -> arm_a | pitts-test | 5 | 60 | 49 | +11 | 0.3381854 |
| salad_base -> arm_a | pitts-test | 10 | 37 | 28 | +9 | 0.3210841 |
| salad_base -> arm_a | msls-val | 1 | 13 | 22 | -9 | 0.1754652 |
| salad_base -> arm_a | msls-val | 5 | 5 | 1 | +4 | 0.21875 |
| salad_base -> arm_a | msls-val | 10 | 8 | 0 | +8 | 0.0078125 |
| salad_base -> arm_a | nordland | 1 | 1678 | 2083 | -405 | 4.285592e-11 |
| salad_base -> arm_a | nordland | 5 | 930 | 1263 | -333 | 1.22136e-12 |
| salad_base -> arm_a | nordland | 10 | 685 | 926 | -241 | 2.094318e-09 |
| arm_a_off -> arm_a | pitts-test | 1 | 0 | 0 | +0 | 1 |
| arm_a_off -> arm_a | pitts-test | 5 | 1 | 1 | +0 | 1 |
| arm_a_off -> arm_a | pitts-test | 10 | 0 | 0 | +0 | 1 |
| arm_a_off -> arm_a | msls-val | 1 | 0 | 0 | +0 | 1 |
| arm_a_off -> arm_a | msls-val | 5 | 0 | 0 | +0 | 1 |
| arm_a_off -> arm_a | msls-val | 10 | 0 | 0 | +0 | 1 |
| arm_a_off -> arm_a | nordland | 1 | 8 | 11 | -3 | 0.6476059 |
| arm_a_off -> arm_a | nordland | 5 | 5 | 0 | +5 | 0.0625 |
| arm_a_off -> arm_a | nordland | 10 | 3 | 3 | +0 | 1 |
| salad_base -> arm_a_off | pitts-test | 1 | 98 | 108 | -10 | 0.5307222 |
| salad_base -> arm_a_off | pitts-test | 5 | 59 | 48 | +11 | 0.3337051 |
| salad_base -> arm_a_off | pitts-test | 10 | 37 | 28 | +9 | 0.3210841 |
| salad_base -> arm_a_off | msls-val | 1 | 13 | 22 | -9 | 0.1754652 |
| salad_base -> arm_a_off | msls-val | 5 | 5 | 1 | +4 | 0.21875 |
| salad_base -> arm_a_off | msls-val | 10 | 8 | 0 | +8 | 0.0078125 |
| salad_base -> arm_a_off | nordland | 1 | 1678 | 2080 | -402 | 5.854131e-11 |
| salad_base -> arm_a_off | nordland | 5 | 928 | 1266 | -338 | 5.649963e-13 |
| salad_base -> arm_a_off | nordland | 10 | 685 | 926 | -241 | 2.094318e-09 |
| salad_base -> arm_b | pitts-test | 1 | 96 | 89 | +7 | 0.6592368 |
| salad_base -> arm_b | pitts-test | 5 | 63 | 49 | +14 | 0.2191311 |
| salad_base -> arm_b | pitts-test | 10 | 35 | 41 | -6 | 0.5665734 |
| salad_base -> arm_b | msls-val | 1 | 7 | 13 | -6 | 0.263176 |
| salad_base -> arm_b | msls-val | 5 | 2 | 2 | +0 | 1 |
| salad_base -> arm_b | msls-val | 10 | 6 | 0 | +6 | 0.03125 |
| salad_base -> arm_b | nordland | 1 | 2285 | 1192 | +1093 | 7.681967e-78 |
| salad_base -> arm_b | nordland | 5 | 1329 | 629 | +700 | 1.997887e-57 |
| salad_base -> arm_b | nordland | 10 | 965 | 462 | +503 | 3.941207e-41 |
| arm_b -> arm_bc_margin | pitts-test | 1 | 104 | 97 | +7 | 0.67225 |
| arm_b -> arm_bc_margin | pitts-test | 5 | 56 | 78 | -22 | 0.06925959 |
| arm_b -> arm_bc_margin | pitts-test | 10 | 37 | 42 | -5 | 0.6529644 |
| arm_b -> arm_bc_margin | msls-val | 1 | 13 | 12 | +1 | 1 |
| arm_b -> arm_bc_margin | msls-val | 5 | 4 | 5 | -1 | 1 |
| arm_b -> arm_bc_margin | msls-val | 10 | 1 | 2 | -1 | 1 |
| arm_b -> arm_bc_margin | nordland | 1 | 1391 | 2177 | -786 | 9.311576e-40 |
| arm_b -> arm_bc_margin | nordland | 5 | 723 | 1279 | -556 | 8.995249e-36 |
| arm_b -> arm_bc_margin | nordland | 10 | 508 | 917 | -409 | 1.379438e-27 |
| salad_base -> arm_bc_margin | pitts-test | 1 | 104 | 90 | +14 | 0.3506697 |
| salad_base -> arm_bc_margin | pitts-test | 5 | 58 | 66 | -8 | 0.5297694 |
| salad_base -> arm_bc_margin | pitts-test | 10 | 36 | 47 | -11 | 0.2722689 |
| salad_base -> arm_bc_margin | msls-val | 1 | 11 | 16 | -5 | 0.4420683 |
| salad_base -> arm_bc_margin | msls-val | 5 | 4 | 5 | -1 | 1 |
| salad_base -> arm_bc_margin | msls-val | 10 | 6 | 1 | +5 | 0.125 |
| salad_base -> arm_bc_margin | nordland | 1 | 1989 | 1682 | +307 | 4.34339e-07 |
| salad_base -> arm_bc_margin | nordland | 5 | 1203 | 1059 | +144 | 0.002633287 |
| salad_base -> arm_bc_margin | nordland | 10 | 898 | 804 | +94 | 0.02415175 |

## A parameter update audit

Initial tensors are recreated with the identical seed42 constructor order. Norm alone does not prove learning: both the final norm and absolute/relative update from initialization are reported. Relative update is undefined for zero-initialized outputs; use their absolute update and RMS.

| A parameter | Initial norm | Final norm | Update norm | Relative update | Final RMS |
|---|---:|---:|---:|---:|---:|
| norms.0.weight | 27.71281 | 27.70972 | 0.04076799 | 0.001471088 | 0.9998886 |
| norms.0.bias | 0 | 0.02289559 | 0.02289559 | zero initial | 0.0008261733 |
| norms.1.weight | 27.71281 | 27.7104 | 0.04048743 | 0.001460964 | 0.9999131 |
| norms.1.bias | 0 | 0.02275652 | 0.02275652 | zero initial | 0.0008211551 |
| norms.2.weight | 27.71281 | 27.71465 | 0.05292149 | 0.00190964 | 1.000066 |
| norms.2.bias | 0 | 0.02812964 | 0.02812964 | zero initial | 0.001015041 |
| projections.0.weight | 6.524042 | 6.556304 | 0.6414954 | 0.09832791 | 0.02091094 |
| projections.1.weight | 6.538381 | 6.571086 | 0.6395539 | 0.09781533 | 0.02095808 |
| projections.2.weight | 6.540263 | 6.583868 | 0.6933258 | 0.1060088 | 0.02099885 |
| stages.0.shallow.0.weight | 6.559322 | 6.559122 | 0.008124481 | 0.001238616 | 0.19325 |
| stages.0.shallow.2.weight | 6.52892 | 6.528841 | 0.03257413 | 0.004989207 | 0.05100657 |
| stages.0.norm.weight | 16 | 16.00002 | 0.0004982818 | 3.114261e-05 | 1.000002 |
| stages.0.norm.bias | 0 | 0.0005271104 | 0.0005271104 | zero initial | 3.29444e-05 |
| stages.0.conv_mixer.in_proj.weight | 4.628048 | 4.628167 | 0.01256371 | 0.002714689 | 0.03615756 |
| stages.0.conv_mixer.depthwise.weight | 3.140065 | 3.140106 | 0.001222981 | 0.0003894765 | 0.1850325 |
| stages.0.conv_mixer.depthwise.bias | 1.034665 | 1.034829 | 0.0007301049 | 0.000705644 | 0.1829336 |
| stages.0.conv_mixer.hidden.weight | 3.199886 | 3.199991 | 0.00227621 | 0.000711341 | 0.09999972 |
| stages.0.conv_mixer.hidden.bias | 0.5565468 | 0.5565354 | 0.001888147 | 0.003392611 | 0.09838249 |
| stages.0.conv_mixer.out.weight | 9.220359 | 9.220402 | 0.003927688 | 0.0004259799 | 0.101872 |
| stages.0.symmetric.0.weight | 9.217375 | 9.217401 | 0.00166657 | 0.0001808075 | 0.1920292 |
| stages.0.symmetric.2.weight | 9.240143 | 9.240171 | 0.008752801 | 0.0009472581 | 0.03609442 |
| stages.0.low_delta.weight | 6.564022 | 6.567349 | 0.1848883 | 0.02816692 | 0.03627982 |
| stages.0.high_delta.weight | 6.524117 | 6.527715 | 0.1848882 | 0.02833919 | 0.03606087 |
| stages.1.shallow.0.weight | 6.437918 | 6.437978 | 0.01297766 | 0.002015817 | 0.1896807 |
| stages.1.shallow.2.weight | 6.536518 | 6.536787 | 0.04958708 | 0.007586162 | 0.05106865 |
| stages.1.norm.weight | 16 | 16.00005 | 0.0009691363 | 6.057102e-05 | 1.000003 |
| stages.1.norm.bias | 0 | 0.00122535 | 0.00122535 | zero initial | 7.658439e-05 |
| stages.1.conv_mixer.in_proj.weight | 4.601996 | 4.602225 | 0.02647155 | 0.005752188 | 0.03595489 |
| stages.1.conv_mixer.depthwise.weight | 3.285536 | 3.285702 | 0.002857095 | 0.0008695981 | 0.1936119 |
| stages.1.conv_mixer.depthwise.bias | 1.119569 | 1.119456 | 0.00206699 | 0.001846237 | 0.1978938 |
| stages.1.conv_mixer.hidden.weight | 3.253063 | 3.253197 | 0.006139462 | 0.001887286 | 0.1016624 |
| stages.1.conv_mixer.hidden.bias | 0.5894884 | 0.5895523 | 0.003844464 | 0.006521697 | 0.1042191 |
| stages.1.conv_mixer.out.weight | 9.224288 | 9.224342 | 0.007942623 | 0.0008610555 | 0.1019155 |
| stages.1.symmetric.0.weight | 9.326645 | 9.326695 | 0.002752067 | 0.0002950758 | 0.1943062 |
| stages.1.symmetric.2.weight | 9.212661 | 9.212731 | 0.01534601 | 0.001665752 | 0.03598723 |
| stages.1.low_delta.weight | 6.5444 | 6.550593 | 0.2424598 | 0.03704844 | 0.03618726 |
| stages.1.high_delta.weight | 6.499285 | 6.500991 | 0.2424599 | 0.03730562 | 0.03591324 |
| up.weight | 0 | 0.6102508 | 0.6102508 | zero initial | 0.001946358 |
| complement.norms.0.weight | 27.71281 | 27.7136 | 0.005043079 | 0.0001819764 | 1.000028 |
| complement.norms.0.bias | 0 | 0.002930645 | 0.002930645 | zero initial | 0.0001057505 |
| complement.norms.1.weight | 27.71281 | 27.71406 | 0.005592547 | 0.0002018037 | 1.000045 |
| complement.norms.1.bias | 0 | 0.003597744 | 0.003597744 | zero initial | 0.0001298224 |
| complement.norms.2.weight | 27.71281 | 27.71368 | 0.00767121 | 0.0002768109 | 1.000031 |
| complement.norms.2.bias | 0 | 0.004630557 | 0.004630557 | zero initial | 0.0001670908 |
| complement.projections.0.weight | 6.505508 | 6.509708 | 0.1663124 | 0.02556485 | 0.02076232 |
| complement.projections.1.weight | 6.522633 | 6.529165 | 0.1999367 | 0.03065277 | 0.02082438 |
| complement.projections.2.weight | 6.526015 | 6.532614 | 0.2545308 | 0.03900248 | 0.02083538 |
| complement.branches.0.local.weight | 6.604564 | 6.604588 | 0.0007705573 | 0.0001166704 | 0.1945895 |
| complement.branches.0.mix.weight | 6.527558 | 6.531554 | 0.1430324 | 0.02191208 | 0.02946089 |
| complement.branches.0.mix.bias | 0.3293376 | 0.3286259 | 0.006103673 | 0.01853318 | 0.0290467 |
| complement.branches.0.down.weight | 3.258205 | 3.262982 | 0.06309703 | 0.01936558 | 0.05098409 |
| complement.branches.0.down.bias | 0.2833036 | 0.2780239 | 0.007709734 | 0.02721368 | 0.04914815 |
| complement.branches.0.spatial_gate.weight | 0.5592105 | 0.5676537 | 0.05106805 | 0.09132168 | 0.02896796 |
| complement.branches.0.spatial_gate.bias | 0.01842987 | 0.01749631 | 0.0009335671 | 0.0506551 | 0.01749631 |
| complement.branches.0.channel_gate.0.weight | 3.281393 | 3.281358 | 0.005857985 | 0.001785213 | 0.03625422 |
| complement.branches.0.channel_gate.0.bias | 0.1910294 | 0.1910816 | 0.001222813 | 0.006401174 | 0.03377878 |
| complement.branches.0.channel_gate.2.weight | 3.22971 | 3.229658 | 0.002171194 | 0.0006722567 | 0.1009268 |
| complement.branches.0.channel_gate.2.bias | 0.546761 | 0.5465891 | 0.003412182 | 0.006240719 | 0.09662421 |
| complement.branches.0.up.weight | 0 | 0.2531154 | 0.2531154 | zero initial | 0.001614593 |
| complement.branches.1.local.weight | 6.644263 | 6.644241 | 0.0009015247 | 0.0001356847 | 0.1957578 |
| complement.branches.1.mix.weight | 6.521856 | 6.52795 | 0.1704841 | 0.02614043 | 0.02944464 |
| complement.branches.1.mix.bias | 0.3109267 | 0.3106261 | 0.00582233 | 0.01872573 | 0.02745572 |
| complement.branches.1.down.weight | 3.275186 | 3.281655 | 0.07501164 | 0.02290302 | 0.05127586 |
| complement.branches.1.down.bias | 0.2706145 | 0.2678761 | 0.006389363 | 0.02361057 | 0.04735426 |
| complement.branches.1.spatial_gate.weight | 0.5837206 | 0.5929431 | 0.05508742 | 0.09437293 | 0.0302585 |
| complement.branches.1.spatial_gate.bias | 0.0476942 | 0.04955196 | 0.001857754 | 0.03895136 | 0.04955196 |
| complement.branches.1.channel_gate.0.weight | 3.287573 | 3.287571 | 0.005429851 | 0.001651629 | 0.03632288 |
| complement.branches.1.channel_gate.0.bias | 0.2164944 | 0.2165572 | 0.001065364 | 0.004920978 | 0.03828226 |
| complement.branches.1.channel_gate.2.weight | 3.283516 | 3.28351 | 0.001810613 | 0.0005514251 | 0.1026097 |
| complement.branches.1.channel_gate.2.bias | 0.5395373 | 0.5401141 | 0.003447262 | 0.006389294 | 0.09547959 |
| complement.branches.1.up.weight | 0 | 0.2804588 | 0.2804588 | zero initial | 0.001789013 |

## A readout mechanism (query images only)

| Dataset | Anchor raw RMS | Conditional addition RMS | Combined raw RMS | Residual ratio | abs(raw)>1 fraction | Linear approximation error | Descriptor L2 on/off |
|---|---:|---:|---:|---:|---:|---:|---:|
| pitts-test | 0.017006817 | 0.00055094296 | 0.017238404 | 0.00086742965 | 0 | 0.00067410663 | 0.0025630118 |
| msls-val | 0.016254068 | 0.00056283033 | 0.016449364 | 0.00082466152 | 0 | 0.00064088508 | 0.0025313352 |
| nordland | 0.019066876 | 0.00072234506 | 0.01948513 | 0.0009881877 | 0 | 0.00095839749 | 0.0032090235 |
Normal A and A-off use the SAME trained DINO and SALAD tensors. A-off bypasses only the inference residual. Their paired flips quantify the direct forward readout effect. Baseline versus A-off reflects the remaining jointly trained backbone/head trajectory difference; it does not by itself identify a unique gradient cause. Small learned zero-output projections/low raw RMS can explain a small forward residual; norms alone cannot establish why the optimizer learned those values.

## Cluster and B diagnostics (query images only)

| Model | Dataset | Signed offdiag cosine | Squared offdiag mean | abs(cos)>.15 fraction | B0 residual ratio | B1 residual ratio |
|---|---|---:|---:|---:|---:|---:|
| salad_base | pitts-test | 0.1652084 | 0.095449843 | 0.40613024 | 0 | 0 |
| salad_base | msls-val | 0.1230643 | 0.070033887 | 0.33312422 | 0 | 0 |
| salad_base | nordland | 0.1944659 | 0.11335406 | 0.45498018 | 0 | 0 |
| arm_b | pitts-test | 0.16298551 | 0.094250282 | 0.39823586 | 0.030705305 | 0.034977957 |
| arm_b | msls-val | 0.12181426 | 0.068733356 | 0.33051267 | 0.031479826 | 0.035196473 |
| arm_b | nordland | 0.18558621 | 0.1080798 | 0.43892971 | 0.0339325 | 0.037703321 |
| arm_bc_margin | pitts-test | 0.14338068 | 0.078869607 | 0.37368797 | 0.032698738 | 0.037015096 |
| arm_bc_margin | msls-val | 0.1027774 | 0.056161914 | 0.30056442 | 0.033257786 | 0.037148609 |
| arm_bc_margin | nordland | 0.15821424 | 0.089688204 | 0.38596563 | 0.035833755 | 0.039823383 |

## Efficiency

| Model | Trainable M | FP32 batch1 ms | Training min | Peak allocated MiB |
|---|---:|---:|---:|---:|
| salad_base | 29.770177 | 29.0658 | 88.478 | 5010.154 |
| arm_b | 30.951553 | 20.4860 | 77.854 | 5499.308 |
| arm_bc_margin | 30.951553 | 32.4248 | 122.764 | 5496.921 |
B and BC-margin have identical inference computation/parameter counts; shared-GPU measured latency can fluctuate. Single seed, uncorrected p values, and Nordland sequential-query dependence limit significance claims. No automated tuning or retraining based on these test results.

## Current incremental findings

- salad_base -> arm_a R@1 counts: pitts-test: -10, msls-val: -9, nordland: -405.
- arm_a_off -> arm_a R@1 counts: pitts-test: +0, msls-val: +0, nordland: -3.
- salad_base -> arm_a_off R@1 counts: pitts-test: -10, msls-val: -9, nordland: -402.
- salad_base -> arm_b R@1 counts: pitts-test: +7, msls-val: -6, nordland: +1093.
- arm_b -> arm_bc_margin R@1 counts: pitts-test: +7, msls-val: +1, nordland: -786.
- salad_base -> arm_bc_margin R@1 counts: pitts-test: +14, msls-val: -5, nordland: +307.

## Completed-run interpretation

Both arms completed four full epochs/4168 updates and final322-only evaluation on Pitts-test, MSLS-val and Nordland. No additional runs were launched.

- B versus baseline R@1: Pitts +7 (+0.1027 percentage points), MSLS -6 (-0.8108 pp), Nordland +1093 (+3.9613 pp).
- BC-margin versus B R@1: Pitts +7 (+0.1027 pp), MSLS +1 (+0.1351 pp), Nordland -786 (-2.8487 pp). Exact paired p values: .67225, 1.0, 9.31e-40 respectively. Nordland sequential queries are correlated, so query-wise p values should not be interpreted as independent sequence-level evidence.
- BC-margin versus B R@5: -22/-1/-556; R@10: -5/-1/-409, ordered Pitts/MSLS/Nordland. Thus the small Pitts/MSLS R@1 improvements are not accompanied by consistent higher-rank improvements.
- Query-cluster squared off-diagonal means B -> BC: Pitts .09425028 -> .07886961; MSLS .06873336 -> .05616191; Nordland .10807980 -> .08968820. Fractions abs(cos)>.15: .39823586 -> .37368797, .33051267 -> .30056442, .43892971 -> .38596563. The intended regularizer mechanism is active, but reducing correlation does not guarantee improved retrieval.
- BC remains above baseline on Nordland (+307), but retains only 307/1093 = 28.09% of the B-only net gain. B is the better candidate for retaining the observed Nordland benefit; this margin-ortho C is not supported as a consistently beneficial incremental module.
- The .15 dead zone protects already-low cluster correlations, not already-correct retrieval queries. Higher correlated clusters may also encode useful shared scene information; the present results do not establish exactly which information was lost or that the regularizer coefficient alone is the cause.
- Both models have exactly 30,951,553 trainable parameters and identical inference operations. Measured batch1 FP32 means20.486ms versus32.425ms were obtained under shared-GPU conditions; the discrepancy is not an architectural inference-cost increase from C.
- Training: B77.85min, BC122.76min. Peak allocated GPU memory approximately5.37GiB for both. Final checkpoints and per-query evidence retained in this directory.

Together with A-off diagnostics, this run does not establish a successful additive A/B/C network under the four-epoch SALAD protocol. The measured B-only Nordland improvement is worth preserving, while this C version should be archived as an unsuccessful incremental direction rather than presented as a generally positive module.
