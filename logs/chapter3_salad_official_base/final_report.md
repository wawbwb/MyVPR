# DINOv2-B/14 + SALAD, single-arm four-epoch reproduction attempt

Only salad_base. Original local Meta backbone; train final4 blocks+norm and unmodified repository SALAD. No A/B/C, pretrained SALAD weights, extra losses, hashes or downloads.
User-specified protocol takes precedence: AdamW6e-5/wd1e-4, warmup200 then linear decay to1.2e-5, clip1, GPS50m MS(alpha1,beta50,base0)/miner epsilon.1. Official main.py currently uses wd9.5e-9, no active warmup, and no GPS mask. Therefore not an exact all-settings official-code reproduction.
Official paper table1 reports MSLS-val92.2% and Pitts250k-test95.1%; Pitts30k-test is a different benchmark. User target Pitts30k-test~92% and MSLS91.5-92.2% is a comparison goal, not a guaranteed outcome.
Sources: https://arxiv.org/html/2311.15937v2 ; https://github.com/serizba/salad/blob/main/main.py ; https://github.com/serizba/salad/blob/main/dataloaders/GSVCitiesDataloader.py ; https://github.com/serizba/salad/blob/main/utils/losses.py

62514 places; four full-coverage epochs; 4168 updates. Full batch60placesx4=240; last batch of each epoch 54places (official drop_last=False; no repeated/padded places). GradCache micro60images; precision torch.bfloat16. Train224/eval322; no Pitts-val evaluation.

| Dataset | R@1 | R@5 | R@10 |
|---|---:|---:|---:|
| pitts-test | 6272/6816 (92.0188%) | 6555/6816 (96.1708%) | 6641/6816 (97.4325%) |
| msls-val | 681/740 (92.0270%) | 710/740 (95.9459%) | 713/740 (96.3514%) |

complete.json
```json
{
  "epochs": 4,
  "steps": 4168,
  "trainable_parameters": 29770177,
  "dimension": 8448,
  "training_seconds": 5308.68440183904,
  "peak_allocated_MiB": 5010.15380859375,
  "peak_reserved_MiB": 5292.0
}
```

latency.json
```json
{
  "ms_mean": 29.065785598754882,
  "ms_median": 29.867008209228516,
  "batch": 1,
  "precision": "fp32",
  "resolution": 322,
  "repeats": 50,
  "shared_GPU": true
}
```

gradcache_equivalence.json
```json
{
  "None": {
    "loss_direct": 1.7642732858657837,
    "loss_cached": 1.7642732858657837,
    "relative_gradient_L2": 5.542986818450965e-08,
    "max_abs_gradient_error": 1.862645149230957e-09,
    "positive_pairs": 24,
    "negative_pairs": 32,
    "replay_max_abs": 0.0
  },
  "torch.bfloat16": {
    "loss_direct": 1.763659119606018,
    "loss_cached": 1.763659119606018,
    "relative_gradient_L2": 0.0016295629282736608,
    "max_abs_gradient_error": 6.103515625e-05,
    "positive_pairs": 24,
    "negative_pairs": 32,
    "replay_max_abs": 0.0
  }
}
```

## Existing dataset directories

Existing data roots, max two levels, metadata only; path existence does not establish benchmark completeness

- /data
- /data/asr
- /data/asr/FunASR
- /data/asr/models
- /data/asr/web_client
- /data/models
- /data/models/ditto
- /home/wt/workspace/OpenVPRLab/datasets
- /home/wt/workspace/OpenVPRLab/datasets/amstertime
- /home/wt/workspace/OpenVPRLab/datasets/amstertime/new
- /home/wt/workspace/OpenVPRLab/datasets/amstertime/old
- /home/wt/workspace/OpenVPRLab/datasets/amstertime/raw_data
- /home/wt/workspace/OpenVPRLab/datasets/cache
- /home/wt/workspace/OpenVPRLab/datasets/gsv_cities
- /home/wt/workspace/OpenVPRLab/datasets/msls-val
- /home/wt/workspace/OpenVPRLab/datasets/msls-val/cph
- /home/wt/workspace/OpenVPRLab/datasets/msls-val/sf
- /home/wt/workspace/OpenVPRLab/datasets/nordland
- /home/wt/workspace/OpenVPRLab/datasets/nordland/images
- /home/wt/workspace/OpenVPRLab/datasets/pitts30k-test
- /home/wt/workspace/OpenVPRLab/datasets/pitts30k-test/database
- /home/wt/workspace/OpenVPRLab/datasets/pitts30k-test/queries_real
- /home/wt/workspace/OpenVPRLab/datasets/pitts30k-test/raw_data
- /home/wt/workspace/OpenVPRLab/datasets/pitts30k-val
- /home/wt/workspace/OpenVPRLab/datasets/pitts30k-val/000
- /home/wt/workspace/OpenVPRLab/datasets/pitts30k-val/001
- /home/wt/workspace/OpenVPRLab/datasets/pitts30k-val/002
- /home/wt/workspace/OpenVPRLab/datasets/pitts30k-val/003
- /home/wt/workspace/OpenVPRLab/datasets/pitts30k-val/queries_real
- /home/wt/workspace/OpenVPRLab/datasets/segvlad_official
- /home/wt/workspace/OpenVPRLab/datasets/segvlad_official/17places_full
- /media
- /media/yjh
- /mnt

GradCache caches stochastic descriptors and frozen L8 tokens in pass1, computes the complete-batch loss derivative once, restores per-microbatch CPU/CUDA RNG for tail+SALAD replay, accumulates chain-rule gradients, then clips and updates once. Frozen prefix is deterministic and reused read-only in pass2. Replay uses identical dropout masks. Mathematical equivalence is to direct backward with the same microbatch boundaries and random draws, subject to floating-point accumulation. No per-chunk retrieval losses. Formal weights are freshly initialized after discarded smoke updates. Final epoch4 only is evaluated; no test-driven checkpoint selection.
