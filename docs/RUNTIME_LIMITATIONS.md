# Scope and limitations

- Qualified: exact rc2 wheel, Tesla T4 Linux native allocator, single-device eager first-order FP32 GPT-2 Small, ordinary trainable tied embeddings, biasless head, SDPA, dropout disabled, non-reentrant checkpointing and nonpaged AdamW8bit. Dense unpadded inputs; -100 masks loss only.
- No AMP/BF16/FP16, padding attention masks, KV cache, PEFT, other model architectures, compiled graphs, distributed training, custom optimizers, user gradient hooks, external accumulation or higher-order AD. Some external instrumentation cannot be detected.
- A direct write to .grad bypasses autograd hooks for the output-head contribution. Do not mutate the prepared model or optimizer. After a failed step reload an intact checkpoint; optimizer mutations cannot be rolled back.
- R79 is a short real-text repeated benchmark; R81B is a two-step synthetic installation smoke, not a new timing qualification. R77 is an allocator limit after initialization, not a physical GPU capacity multiplier.
- R80B Liger comparison remained on HOLD under strict predeclared gradient agreement, not proof of vendor error. No formal external performance win. Selected FP64 samples favored Liger. RTX 5080 not qualified.
- Historical compression and CPU offload work are not current runtime features. General scheduling, other architectures and GHCR container testing remain future work.
