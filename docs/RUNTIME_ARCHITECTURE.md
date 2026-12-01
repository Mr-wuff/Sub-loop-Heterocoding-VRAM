# Runtime architecture: gradient destination reuse

The public API is a narrow opt-in GPT-2 Small FP32 trainer, not a general-purpose autograd replacement.

## VJP and destination schedule

For one supervised token tile, let X denote the hidden-state matrix, W the tied embedding/head weight, and D the derivative of cross-entropy with respect to logits. The two VJP results are D^T X (weight gradient) and D W (hidden gradient).

- TILED: checkpointed token-tiled cross-entropy; native autograd accumulates gradients.
- RETURN: explicitly cuts the output-head graph and computes tile-wise VJP, accumulating into a newly materialized dense head-weight gradient before adding it to any resident gradient.
- SINK: initializes weight.grad if absent, then uses addmm_ to accumulate tile contributions directly into it. Subsequent microbatches reuse that storage. The transformer graph is traversed only after the head VJP, using hidden.backward(dx). Native embedding backward contributes to the same tied parameter.

The optimizer consumes the final gradient after all microbatches. Loss normalization uses actual supervised shifted-label counts, including ignored (-100) labels. The tile size is 256. Full gradient clipping happens once before one nonpaged AdamW8bit update; optimizer state is inspected for actual uint8 moments. Fused tanh GELU, SDPA and activation checkpointing are common public mechanisms across comparisons.

The exact R76 sink implementation is frozen in runtime/shv/_frozen/sink.py. The package also includes the TILED baseline and an optimizer compatibility helper. The wrapper validates model identity, tied weight, device/dtype, hooks and gradient boundaries. rc2 recognizes the framework-owned embedding input-requires-grad hook registered during preparation. This is a correctness guard, not a security boundary.

A 50257 x 768 FP32 head-weight gradient is 154,389,504 bytes (~147.24 MiB). Avoiding a second full allocation does not guarantee the same whole-step peak saving: the peak can move to another stage. R76's output-head VJP peak fell about 150 MiB while the complete-step peak fell about 121.89 MiB versus matched RETURN. R78's local embedding VJP improvement did not reduce the step peak. This motivates future whole-graph lifecycle scheduling.

No new CUDA kernel, CPU gradient offload, reduced model/gradient precision, or automatic planner is part of rc2.
