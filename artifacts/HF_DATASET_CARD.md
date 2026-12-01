---
language:
- en
license: apache-2.0
tags:
- gpu-memory
- benchmark
- pytorch
- reproducibility
- model-training
---

# SHV — GPU memory benchmark and reproducibility records

This dataset-type repository archives measured SHV research records; it does not contain model weights or a training corpus. The companion [GitHub repository](https://github.com/Mr-wuff/Sub-loop-Heterocoding-VRAM) provides the v0.1.0rc2 research runtime, license, source and reproduction notebooks. See [Releases](https://github.com/Mr-wuff/Sub-loop-Heterocoding-VRAM/releases).

SHV studies gradient/state lifetime scheduling. The current path processes tiled output-head VJPs and directly accumulates into the resident tied-weight gradient buffer across microbatches. Native transformer backward remains unchanged.

## Contents

- research_updates/R79_repeated_metrics.csv: two reversed real-text performance blocks, 16 complete updates per worker.
- research_updates/R81B_smoke_metrics.csv and R81B_GPU_QUALIFICATION.md: installed wheel numerical and memory qualification.
- research_updates/R81_RESEARCH_STATUS.md: historical rc1 compatibility HOLD, resolved by rc2 on T4.
- Previous research result archives and manifests remain preserved in their existing locations.

## R79 benchmark
Tesla T4, FP32 GPT-2 Small, WikiText-2, effective B32, sequence 512, AdamW8bit, SDPA, fused GELU, non-reentrant checkpointing. TILED8 allocated/active 1847.59 MiB, reserved 2060; RETURN8 1762.67/1864; DIRECT_SINK8 1640.78/1762. Both reversed blocks reproduced memory values. Median step time 4984.40/4983.15 ms for SINK, 5533.81/5516.21 ms for TILED8 A; 5020.66/4977.93 ms for RETURN8. The 6.92% matched reduction isolates destination reuse within this experiment.

R77 confirms matched-Micro8 capacity under a 1792 MiB post-initialization allocator cap. R81B confirms the exact installed rc2 wheel completes GPU training. These are scope-limited short-run tests. No formal Liger performance win, other hardware qualification or long-run model-quality result is claimed.

## Reuse and reproduce
Use the [R79 benchmark notebook](https://github.com/Mr-wuff/Sub-loop-Heterocoding-VRAM/blob/main/notebooks/R79_WikiText2_Benchmark.ipynb), [R77 capacity notebook](https://github.com/Mr-wuff/Sub-loop-Heterocoding-VRAM/blob/main/notebooks/R77_Capacity.ipynb) or [R81B installed wheel smoke](https://github.com/Mr-wuff/Sub-loop-Heterocoding-VRAM/blob/main/notebooks/R81B_Installed_Wheel_Smoke.ipynb). Record your exact GPU, software versions, baseline and numerical audit. Dataset metadata covers SHV-owned records, not third-party model/data rights. GPT-2 and WikiText-2 are downloaded separately. For code, see GitHub LICENSE and third-party notices.
