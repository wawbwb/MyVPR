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
