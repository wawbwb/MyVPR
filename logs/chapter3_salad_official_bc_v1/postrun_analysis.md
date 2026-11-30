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
