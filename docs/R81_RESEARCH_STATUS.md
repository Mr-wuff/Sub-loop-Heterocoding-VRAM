# SHV R76–R81 research status

Updated 2026-12-01. Public evidence update, not a software release.

## Configuration and evidence
R76 and R79: Tesla T4; torch 2.14.1+cu130; transformers 5.22.1; bitsandbytes 0.50.2; GPT-2 Small FP32, effective B32, S512, Micro8, SDPA, public fused GELU, non-reentrant checkpointing and AdamW8bit. R79 used WikiText-2, two reversed blocks, 16 updates per worker, 261632 supervised training tokens and 65408 validation tokens per worker. R79 repeated memory peaks (MiB): TILED8 allocated/active 1847.593, reserved 2060; RETURN8 1762.673, 1864; SINK8 1640.780, 1762. The sink avoids a redundant full output-head weight-gradient buffer; it does not modify the embedding VJP or use CPU offload. Full measurement table: ../benchmarks/R79_repeated_metrics.csv.

R77: native allocator limit 1792 MiB imposed after common initialization; 2 blocks, 9 modes each. SINK8, RETURN4, RETURN2, TILED1 and RETURN1 completed 4 updates per block. TILED8, RETURN8, TILED4 and TILED2 failed in training with CUDA OOM in both blocks. No exact maximum microbatch, physical capacity or exclusive capacity claim. R78: cutting and directly accumulating embedding gradients saved local memory but did not reduce the whole-step peak; that branch is frozen.

## External comparison
R80B: Liger 0.8.5 ran actual CUDA kernels but all three configurations failed the predeclared TILED gradient-agreement thresholds. FP64 selected-row diagnostics favored Liger on the sampled hidden-gradient rows, so agreement is not absolute accuracy. No formal steady-state external performance blocks were run. RTX 5080 remains unqualified.

## R81 installed candidate validation
Archive SHA-256: 8d42027300010ddad9e5394d2e613747a65e33f1812a0304eb2409a565b05d57.
All 14 ZIP entries and 13 manifest hashes verified; notebook source cells 5/5 match the candidate. Installed wheel SHA-256: e67d839f0750ab74c9100a1f86c9ec3cf35c7d1320101ceabb0747b620425627. Tesla T4, Linux, Python 3.13.16, torch 2.14.1+cu130, transformers 5.22.1, bitsandbytes 0.50.2, Triton 3.8.0.
CPU_SELFTEST_PASS; pretrained checkpoint identity check passed. TILED worker stopped before training: ValueError: model hooks unsupported, after prepare_gpt2 enabled checkpointing. No completed GPU updates, no GPU package qualification. This is a wrapper compatibility issue to investigate, not a failure of the historical R76 experiment.

## Release gates
Keep R76 arithmetic frozen. Verify permitted framework-owned hooks without allowing arbitrary user hooks. Repeat installed GPU smoke from a fresh wheel, retain numerical thresholds. Owner must choose software license and review provenance/IP. Do not publish the unqualified training wheel, infer RTX 5080 support, or claim a Liger performance win. No credentials, private logs, model weights or training text are included in this public evidence update.
