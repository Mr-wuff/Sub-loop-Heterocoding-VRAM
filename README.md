# SHV — Sub-loop Heterocoding VRAM

**GPU state-lifetime optimization for model training. Research preview.**

SHV studies which tensors actually need to exist during forward and backward computation, and how their production, storage and consumption can be scheduled to reduce peak GPU memory. The first runtime implements **gradient destination reuse** for tied-weight FP32 GPT-2 Small training.

The R79 real-text benchmark on a Tesla T4 reduced peak allocated memory by **11.19%** versus an already optimized checkpointed tiled-loss baseline, and by **6.92%** versus a matched implementation that materializes a separate output-head weight gradient. The installed v0.1.0rc2 wheel subsequently passed the R81B GPU smoke test.

[Releases](https://github.com/Mr-wuff/Sub-loop-Heterocoding-VRAM/releases) · [HF experiment records](https://huggingface.co/datasets/wuff-mann/Sub-loop-Heterocoding-VRAM) · [Architecture](docs/RUNTIME_ARCHITECTURE.md) · [Reproduction](docs/RUNTIME_REPRODUCTION.md) · [Limitations](docs/RUNTIME_LIMITATIONS.md)

## What SHV changes

Gradient accumulation reduces the memory cost of activations, but it also means an existing gradient buffer remains live across microbatches. When the language-model head produces another full weight gradient, both buffers may coexist. For GPT-2 Small, one FP32 tied vocabulary-weight gradient occupies about 147.24 MiB.

SHV separates the output-head vector-Jacobian product (VJP) from the transformer's native backward graph. It processes the output projection and cross-entropy in 256-token tiles. Rather than allocating another full head-weight gradient, it accumulates each tile directly into the existing destination:

```python
# Within the output-head graph cut
dest.addmm_(g.t(), x)
torch.mm(g, weight.detach(), out=dh[s:e])
# Then propagate dx through the ordinary transformer backward
hidden.backward(dx)
```

The original embedding path remains native autograd and adds its contribution to the tied parameter. All microbatches are weighted by their supervised-token counts; a single global gradient clip and AdamW8bit update follow the accumulation.

```text
Transformer hidden states
           |
   Tiled output-head VJP
      /               \\
dW tile -> existing    dx -> native Transformer backward
gradient destination                 |
      ^                     tied embedding gradient
      +------------------------------+
                      |
         global clip + optimizer update
```

Tiling, checkpointing, fused GELU, SDPA and in-place GEMM are existing techniques. The contribution investigated here is the graph-level gradient-destination schedule and its measured effect relative to a matched control. SHV does not introduce a new CUDA kernel or lower model/gradient precision on this path.

## Benchmarks

### R79 — real-text repeated benchmark

Tesla T4; Linux; FP32 GPT-2 Small; WikiText-2 Raw; effective batch 32; sequence length 512; AdamW8bit, SDPA, non-reentrant activation checkpointing and fused tanh GELU. PyTorch 2.14.1+cu130, Transformers 5.22.1, bitsandbytes 0.50.2. Two reversed execution blocks, each worker 16 measured optimizer updates after steady-state conditioning.

| Mode | Peak allocated/active (MiB) | Peak reserved (MiB) | Median step (ms), block 1 / 2 |
|---|---:|---:|---:|
| TILED8 A | 1847.59 | 2060 | 5533.81 / 5516.21 |
| TILED4 | 1753.80 | 1866 | 5472.69 / 5480.11 |
| TILED2 | 1710.84 | 1866 | 5559.95 / 5597.82 |
| SPLIT_RETURN8 | 1762.67 | 1864 | 5020.66 / 4977.93 |
| **SHV DIRECT_SINK8** | **1640.78** | **1762** | **4984.40 / 4983.15** |

R79 measured 14.47% lower reserved memory and 9.66–9.93% lower median step time versus TILED8. Compared with SPLIT_RETURN, the time differences were -0.72% and +0.10%; destination reuse therefore provides extra memory savings at essentially the same observed step time. The full timing improvement over TILED includes graph separation. The 16-step cumulative update global relative L2 was 0.0553–0.0595%, and the maximum SINK validation-loss relative difference was 2.76e-8. These are short-run consistency results, not long-run convergence evidence.

### R77 — actual allocator-capacity experiment

With a 1792 MiB PyTorch native allocator limit imposed after initialization, TILED8 and SPLIT_RETURN8 encountered CUDA OOM in both blocks. SINK8 completed all four optimizer updates in each block. RETURN4/2/1 and TILED1 also succeeded. This is matched-Micro8 capacity evidence, not a physical-VRAM multiplier or the exact maximum batch size.

### R81B — installed package verification

The exact v0.1.0rc2 wheel passed a two-update synthetic GPU smoke in three isolated workers, including all 148 parameter tensors. SINK reused the destination three times per update. On the second update it used 1648.13 MiB allocated vs 1866.06 MiB (TILED) and 1771.69 MiB (RETURN); the global gradient relative L2 was 9.68e-8. This qualifies the installed runtime on the tested T4 environment; it is not a new steady-state benchmark.

Read the [R79 metrics](benchmarks/R79_repeated_metrics.csv), [R81B smoke metrics](benchmarks/R81B_smoke_metrics.csv) and [GPU qualification report](docs/R81B_GPU_QUALIFICATION.md). R80B's Liger comparison stopped on the predeclared numerical-agreement gate. Selected FP64 hidden-gradient rows actually favored Liger over TILED; no formal Liger performance win is claimed.

## Installation

Use a dedicated Linux CUDA environment. The verified configuration is Tesla T4, Python 3.13.16, torch 2.14.1+cu130, Transformers 5.22.1, bitsandbytes 0.50.2, Triton 3.8.0 and the native allocator. WSL is a candidate environment, not a qualified GPU platform in this release. Do not blindly upgrade a working CUDA torch stack.

Download the **licensed wheel bundle** for v0.1.0rc2 from [Releases](https://github.com/Mr-wuff/Sub-loop-Heterocoding-VRAM/releases/tag/v0.1.0rc2). Unpack it, read LICENSE and THIRD_PARTY_NOTICES.md, then verify the wheel:

```bash
sha256sum -c shv_research_runtime-0.1.0rc2-py3-none-any.whl.sha256
# In your existing working CUDA environment, preserve its torch/Triton versions.
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pip install --no-deps shv_research_runtime-0.1.0rc2-py3-none-any.whl
# Install missing GPT-2 dependencies in the isolated environment with constraints
# preserving the existing torch/Triton stack (see reproduction instructions).
shv doctor
shv self-test
shv smoke --out runs/smoke
```

The wheel is the exact GPU-tested binary. Its embedded pre-approval description still says “private release candidate”; the accompanying license and release notes supersede that historical status. Source installation: `python -m pip install --no-deps ./runtime` after preparing build dependencies. A locally rebuilt wheel is not the original GPU-qualified binary.

## Quick start

```python
import torch
from transformers import GPT2LMHeadModel
from shv import prepare_gpt2, make_optimizer, GPT2Trainer

torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
model = GPT2LMHeadModel.from_pretrained(
    "gpt2", attn_implementation="sdpa"
).to(device="cuda", dtype=torch.float32)

prepare_gpt2(model)
optimizer = make_optimizer(model)
trainer = GPT2Trainer(model, optimizer, microbatch=8, mode="SINK")
input_ids = torch.randint(0, 50257, (32, 512), device="cuda")
result = trainer.step(input_ids)
print(result)
```

`prepare_gpt2` explicitly disables dropout/KV cache, enables non-reentrant checkpointing and selects fused tanh GELU. `step` owns the complete effective-batch update: loss scaling, backward, clipping, optimizer update and gradient clearing. Do not call a second backward or optimizer step. Use only dense unpadded sequences; optional `-100` labels mask loss, not attention.

## Reproduce the research

| Notebook | What it verifies |
|---|---|
| [R81B installed wheel smoke](notebooks/R81B_Installed_Wheel_Smoke.ipynb) | Install the exact wheel; run TILED, RETURN and SINK for two updates |
| [R79 WikiText-2](notebooks/R79_WikiText2_Benchmark.ipynb) | Repeat the real-text memory, timing and numerical benchmark |
| [R77 allocator capacity](notebooks/R77_Capacity.ipynb) | Reproduce the fixed-budget capacity comparison |

These are output-stripped, self-contained notebooks with frozen embedded payloads and SHA-256 checks. Run all cells on a compatible CUDA GPU. No model weights or WikiText training text are redistributed. See [reproduction details](docs/RUNTIME_REPRODUCTION.md).

## Repository

```text
runtime/shv/       GPU training API and frozen VJP implementation
runtime/examples/  Minimal GPT-2 training example
notebooks/         Frozen reproducibility notebooks
benchmarks/        Curated measurement tables and claims ledger
docs/              Architecture, reproduction, limitations and audit reports
src/shv_preview/   Separate historical evidence-inspection utility
experiments/       Earlier experimental branches and negative results
artifacts/         Research records and checksums
```

## Scope and roadmap

The current runtime supports single-device eager first-order FP32 GPT-2 Small, trainable tied embeddings, SDPA, no dropout, non-reentrant checkpointing and AdamW8bit. AMP, PEFT, padding attention masks, distributed training, user gradient hooks, compiled graphs, other models and higher-order AD are not supported. The direct .grad write bypasses ordinary autograd hooks for the head contribution. A failed step may leave partially updated optimizer state; restart from an intact checkpoint.

Earlier SHV research explored consumer-specific compressed saved states, MLP tiling and gradient residence. Several branches lost to mature public baselines. They remain in the [historical record](docs/HISTORICAL_RESEARCH_PREVIEW.md), rather than being presented as runtime features. A general lifecycle planner, broader model support and mixed-precision/GPU-specific work are future research.

## Contributing and citation

Reproducible issues with hardware and software versions, baseline configuration, allocator peaks, timing records and numerical checks are useful. See [CONTRIBUTING.md](CONTRIBUTING.md). Cite the repository, tag v0.1.0rc2, and the specific experiment (R77/R79/R81B) used in your work. Author handle: Mr-wuff. No paper DOI is asserted.

## License

SHV-owned runtime source, its authored reproduction code and documentation are released under [Apache-2.0](LICENSE) with owner approval. Third-party dependencies, model and dataset retain their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Earlier archives are preserved with their provenance; this license grants only rights SHV owns. The exact wheel is accompanied by the Apache license in the release bundle. No PyPI or GPU-qualified GHCR image is currently provided.
