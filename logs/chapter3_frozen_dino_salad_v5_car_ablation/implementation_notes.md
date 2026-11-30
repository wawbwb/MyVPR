# CAR attribution v5

Train only arm_v1ab_ci and arm_v1ab_ortho002,fresh seed42 heads. Reuse v1base7042/6128/639,v1AB7085/6127/644,v4AB+CAR7086/6139/637 queryhits/results/latency;v4cluster diagnostics also reused. No weights copied/retrained,hashes,downloads or historical writes.

Same original offline Meta DINO12blocks+norm frozen/eval/no_grad,rawL8/L10,post-normL12/CLS. Samev1A rho.25,B2 independent EMA rho.15,officialSALAD768/64/128/256/dropout.3,8448dims,original128x64 localflatten andCLS path. NoC1/C2. Allshared init matchesv1,CI init matchesv4 directly (not hashing).

CI-only: unchangedLN128/Linear64x64/GELU/zeroLinear128x128/rho.15 cluster residual;20,800params;train loss onlyGPS50mMS,orthologNone,weighted0,noGram calculated in training. Ortho-only: interaction=None,noCIparams,exact3,822,083trainableparams;standard aggregation,MS+.02orthogonal loss. FP32normalized-clusterGram,all64*63offdiagonal squared entries mean perimage,then full128image average beforeweight.02. Explicit aux tuple through non-reentrant checkpoint;one joint loss/backward/update. Standard inference skips penalty.

Samev1 place IDs/order/schedule/view seeds,32placesx4views,micro8,2000 liveGSV280 steps,BF16,AdamW3e-4/wd1e-3,warmup100/cosine0,clip1. Saveevery50steps model/optimizer/scaler plusCPU/CUDA/Python/NumPy RNG;dropoutcheckpointpreserved. Smoke bothgrids zero-stepidentity,threeupdate finitegrad/frozenNone,orthobasis0/identical1 tests. Activity200/2000 diagnostics only,no score gates.

Final2000 weights322 three-set eval only. Query signed offdiag and squaredmeans onPitts-test6816/MSLS740 matchdiagnosis definition. Five-row report,fullR@1/5/10,params,pairedflips/p versusAB/base,diagnostics. NoEMA/publiccheckpoint/seed selection.

Attribution: CIvsAB isolates network atlambda0;ortho002vsAB isolates.02regularizer withoutnetwork;v4vsCI isolates.1regularizer withnetwork. Ortho002vsv4 changes BOTH network andweight;cannot independently prove lowering.1to.02 atfixedarchitecture avoidsMSLSdecline. Notcomplete fixedweight2x2. Single-seed/uncorrectedp limits retained;lowercosine not retrievalbenefit byitself.
