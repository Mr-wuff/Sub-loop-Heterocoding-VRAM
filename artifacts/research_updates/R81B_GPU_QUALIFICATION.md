# SHV R81B — installed wheel GPU smoke PASS

2026-12-01. Exact candidate: shv_research_runtime-0.1.0rc2-py3-none-any.whl.

## Verified qualification
- Result ZIP SHA-256: 92a98ea7babfc6a2ada40dd8c69f3ca10096de70db5755a193435d388d1e8e38. ZIP CRC 19/19; outer manifest 18/18; inner manifest 7/7; nested ZIP hash verified; notebook source cells 5/5 match.
- Wheel SHA-256: d49d10ff44825cad5eec5e056b09e5ecc71ff121710ed26f48d7d5c276355523; matches delivered and executed candidate. Frozen R76 sink SHA-256: 89a758a4c41c31135e40151fac15de89ff2ca6d824cbbed04a47302d1f52666e; original R76 and installed wheel source are byte-identical.
- Re-executed the candidate's assess_smoke on all recorded workers and aggregate gradient/delta statistics: **R81_PACKAGE_GPU_SMOKE_PASS**. Raw individual gradient tensors were not retained in the result archive, so they cannot be independently recomputed from it.
- Tesla T4, Linux, Python 3.13.16, torch 2.14.1+cu130, Transformers 5.22.1, bitsandbytes 0.50.2, Triton 3.8.0, driver 580.82.07, native allocator. Single-device eager FP32 GPT-2 Small; B32/S512/Micro8; SDPA, fused tanh GELU, dropout disabled, non-reentrant checkpointing, AdamW8bit. Three isolated workers x two optimizer updates, 148 parameter tensors, 16342 supervised tokens per update.
- All workers loaded the same initial parameter hash (725b2240b83eb088dbb6a2ef8bb48d9516b09d49a0951c8a7e3b0c3c80755590). Framework-owned input-embedding forward hook observed and accepted in every worker. The rc1 hook HOLD is resolved in this environment.
- SINK reused the resident weight-gradient destination three times per update (six total); TILED/RETURN zero.

## Observed installed-package smoke memory (MiB)
| Mode | Update 1 allocated/active | Update 2 allocated/active | Update 2 reserved |
|---|---:|---:|---:|
| TILED | 1613.744629 | 1866.064941 | 2072 |
| RETURN | 1516.245117 | 1771.690430 | 1876 |
| SINK | 1393.431641 | 1648.126953 | 1772 |

SINK update 2: 11.679014% lower allocated than TILED; 6.974327% lower than RETURN; 14.478764% lower reserved than TILED. These are two synthetic updates, not a formal steady-state performance or capacity benchmark. R79 remains the historical real-text performance qualification.

## SINK vs TILED numerical agreement
| Metric | Observed | Limit |
|---|---:|---:|
| Global gradient relative L2 | 9.67938440525e-8 | 1e-5 |
| Worst tensor gradient relative L2 | 6.85174742632e-7 | 1e-4 |
| Global cumulative delta relative L2 | 5.35059991018e-5 | 0.005 |
| Worst tensor cumulative delta relative L2 | 0.000115086568769 | 0.02 |
| Max loss relative difference | 8.21256348106e-8 | 0.01 |

All frozen numerical gates passed. The T4 wheel gate is closed. R80B external comparison remains HOLD; RTX 5080 is not qualified. The Docker/OCI image has not been built or tested on GPU.

## Release status
The exact rc2 wheel is GPU-qualified in this narrow environment. No final software license, ownership/IP or third-party rights approval is recorded. This public research-evidence update does not grant a software license, distribute the private wheel, or qualify a rebuilt stable wheel or GHCR image. Public release and container distribution remain separate gates. No model weights, raw dataset text, credentials or private logs are included.
