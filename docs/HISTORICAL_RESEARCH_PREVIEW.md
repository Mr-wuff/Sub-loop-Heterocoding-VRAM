# Historical research snapshot (pre-release)

This preserved README predates Apache-2.0 approval and v0.1.0rc2. Its status statements are historical; see the root README for the current release.

# SHV — Sub-loop Heterocoding VRAM

**Research preview · reproducible GPU-memory experiments, not a production training runtime**

SHV investigates whether a model can retain **smaller, consumer-specific backward states** instead of keeping every original forward intermediate in GPU memory. The research asks what information a later gradient calculation actually needs, how to encode it, and when decoding or recomputation costs outweigh the saved memory.

This repository preserves implementations, measurement protocols, and positive **and negative** results from experiments on GPT-2 Small. Its current Python package provides **evidence-inspection tools**, not a drop-in PyTorch replacement or a general GPU-memory extension. Selected result ZIPs and their hashes are available in this repository under [`artifacts/results/`](artifacts/results/). The companion [Hugging Face dataset repository](https://huggingface.co/datasets/wuff-mann/Sub-loop-Heterocoding-VRAM) also contains the [R79–R81B research-update records](https://huggingface.co/datasets/wuff-mann/Sub-loop-Heterocoding-VRAM/tree/main/research_updates), synchronized in [this verified HF commit](https://huggingface.co/datasets/wuff-mann/Sub-loop-Heterocoding-VRAM/commit/153d00a7b76c48a5d38b39c4e3895c66d864b8ff).

> **Publication status:** this is a public research-preview repository, **not** a released production runtime. The software license is pending confirmation. All benchmarks are historical, scope-limited measurements; no 2× VRAM multiplier, universal inference support, or universal training-speed advantage is claimed.

## Current research update — R76–R81B (2026-12-01)

SHV's recent work focuses on **gradient destination reuse**: a tiled output-head VJP accumulates directly into the existing tied-weight gradient buffer across microbatches, rather than materializing another full weight gradient. The transformer backward remains native PyTorch autograd. This research path uses no CPU gradient offload or reduced precision.

**Historical R79 benchmark (Tesla T4, FP32 GPT-2 Small, WikiText-2, effective batch 32, sequence 512, AdamW8bit, SDPA, fused GELU, non-reentrant checkpointing):** two reversed execution blocks, 16 optimizer updates per worker.

| Mode | Peak allocated/active (MiB) | Peak reserved (MiB) | Median step (ms), block 1 / 2 |
|---|---:|---:|---:|
| TILED Micro8 A | 1847.59 | 2060 | 5533.81 / 5516.21 |
| SPLIT_RETURN Micro8 | 1762.67 | 1864 | 5020.66 / 4977.93 |
| SHV DIRECT_SINK Micro8 | 1640.78 | 1762 | 4984.40 / 4983.15 |
| TILED Micro4 | 1753.80 | 1866 | 5472.69 / 5480.11 |
| TILED Micro2 | 1710.84 | 1866 | 5559.95 / 5597.82 |

DIRECT_SINK reduced peak allocated memory by **11.19%** versus TILED Micro8 and **6.92%** versus matched SPLIT_RETURN. The latter isolates destination reuse in this comparison; the overall latency reduction versus TILED also includes graph separation. The 16-step cumulative parameter-update global relative L2 was 0.0553–0.0595%; maximum validation-loss relative difference was approximately 2.76e-8. This is a short-run consistency test, not a convergence claim.

R77: under a 1792 MiB native PyTorch allocator limit applied after initialization, SINK8 completed four updates in each of two trials, while TILED8 and RETURN8 failed with CUDA OOM. Smaller RETURN configurations and TILED1 succeeded. This establishes matched-Micro8 allocator-capacity evidence, not a physical GPU capacity multiplier.

R80B: the Liger 0.8.5 external comparison remained on HOLD under the predeclared gradient-agreement criterion; selected FP64 hidden-gradient reference rows favored Liger over TILED. No formal external performance winner is established.

**R81B — installed runtime GPU smoke PASS.** The rc2 wheel resolves the rc1 checkpoint-hook issue. Three isolated workers (TILED, RETURN, SINK) each completed two full optimizer updates in the same Tesla T4 environment. SINK reused its gradient destination three times per update. Across 148 tensors, global gradient relative L2 was 9.68e-8 and two-update cumulative parameter delta relative L2 was 5.35e-5. In update 2, peak allocated was 1648.13 MiB versus 1866.06 MiB for TILED and 1771.69 MiB for RETURN. This is a package smoke test, not a new steady-state benchmark.

See the [R81B GPU qualification report](docs/R81B_GPU_QUALIFICATION.md) and [six per-update measurement rows](benchmarks/R81B_smoke_metrics.csv). The exact private 0.1.0rc2 binary is GPU-qualified on the tested T4 configuration; the software license and distribution approval remain pending. RTX 5080 and GHCR container qualification are not established.

See [R76–R81 research status](docs/R81_RESEARCH_STATUS.md) and [R79 measurements](benchmarks/R79_repeated_metrics.csv). The installable evidence-inspection package below remains separate from the private training-runtime candidate. No final software license or runtime release has been granted.

## What is the underlying idea?

In standard autograd, a forward operator may keep tensors for its later backward calculation. SHV explores replacing selected saved tensors with a compact state tailored to that operator's **backward consumer**, then reconstructing or recomputing only what the gradient requires.

```text
Input / model parameters
         |
         v
  Native forward operator   (original forward outputs preserved)
         |
         +--> encode selected backward state
         |         |
         |         v
         |   packed consumer-specific state
         |         |              (alternative saved-state representation)
         v         v
     loss / downstream operations
                   |
             backward consumer
                   |
          decode / recompute
                   |
             gradients
                   |
              optimizer
```

**Example — MLP / LayerNorm 2.** One GPT-2 prototype saved a physically packed 6/7-bit representation of an intermediate activation, group scales, and LayerNorm statistics. A custom autograd backward path reconstructed the information it needed while preserving the native forward result. The resulting gradient was approximate and checked against registered fidelity thresholds; this was **not lossless reconstruction**.

The general representation question is:

\[
C = E(X;\,\text{backward consumer}),\quad \widehat X = D(C),\quad
\nabla L_{\mathrm{SHV}} \approx \nabla L_{\mathrm{native}}.
\]

The compressed carrier must be judged by **actual CUDA allocations, gradient fidelity, and execution time**, not bit rate alone.

## What has been tested?

The following are **different measurement scopes** and must not be conflated. Detailed records and original ZIPs (with SHA-256 checksums) are mirrored in [`artifacts/`](artifacts/), ready for HF synchronization.

| Experiment | Condition and baseline | Measured result | Boundary |
|:--|:--|:--|:--|
| **R5A0, MLP/LN2** | Tesla T4; 12 accumulated GPT-2 MLP/LN2 **subgraphs**, batch 8; native subgraph | 93.11% lower forward-resident allocation; 52.96% lower full-step **subgraph** peak allocated | This is **not** whole-model memory. Throughput ≈0.46× native. |
| **R47, EM4+D9** | GPT-2 Small; T4; batch 4; seq 128; Native+D9 | 14.70% lower peak allocated over 3 disjoint 16-step data orders | Short-run numerical gate; ≈8.7–8.8× slower than the ordinary Native control in that setup. |
| **R57, EM4 activation** | GPT-2 Small; T4; batch 4; seq 512; Native+FP32 AdamW foreach | 30.85% lower peak allocated | Native checkpointing used **less memory and less time** than EM4. |
| **R58-FIX2, D9** | GPT-2 Small; T4; true AdamW8bit; same runtime | D9 persisted 256.82 MiB vs AdamW8bit 241.75 MiB; D9 took 5.33× / 2.46× step time at seq 128/512 | **Strong-baseline failure** for the D9 optimizer. |
| **R60, tiled output loss** | GPT-2 Small; T4; seq 512; AdamW8bit+checkpointing; FULL cross entropy | 2001.27 → 1421.98 MiB (28.95% less peak allocated), with 9.84% more step time | **Existing/public optimization family, not an SHV originality claim.** |
| **R62, tiled vs Liger** | GPT-2 Small; T4; seq 512; 3 paired runs | TILED median step time ≈12.04% lower; memory ≈0.0084% lower | No material (>5%) memory advantage; limited hardware/workload. |

Numerical checks from short runs are not evidence of long-run convergence or equal final model quality. The full provenance, protocols and per-run results are in `benchmarks/` and the [repository artifact mirror](artifacts/manifest.json). The HF dataset is the companion research archive; the latest curated research-update synchronization has been verified. This does not independently certify every historical archive.

### What failed (and why we keep those results)

- **Cross-layer lossless XOR / shared carriers (R41)** did not beat independent coding; sampled joint groups consistently lost or tied.
- **Same-position AdamW m/v reversible predictors (R42)** achieved well under the registered 5% gain target.
- **Synchronous CPU moment offload (R43)** saved GPU memory but made the isolated optimizer update about 4.99× slower.
- **EM4** did not outperform native activation checkpointing in the isolated-process R57 comparisons.
- **D9** used more optimizer-state bytes and ran more slowly than a real 8-bit AdamW implementation in the same-runtime R58-FIX2 test.
- **TILED vs Liger (R62)** yielded no material extra peak-memory saving.

We archive these results to make future design decisions falsifiable rather than repeatedly retuning variants that failed.

## Repository contents (research preview)

```text
src/shv_preview/        Evidence-checking CLI only (CPU / standard library)
experiments/r55_em4_d9/  Frozen historical EM4/D9 research implementation
experiments/r60_consumer_loss/  Public tiled-loss system experiment
experiments/r62_public_baseline/  Tiled-vs-Liger reproducibility / profiler
notebooks/              Curated, output-stripped research notebooks
benchmarks/             Claims ledger + SHA-256 artifact inventory
docs/                   Mechanisms, reproduction, negative results, roadmap
releases/               Draft v0.1 research-preview release notes
```

The experiment modules and notebooks are **research rulers**. They may install GPU packages, download GPT-2/WikiText assets, or require a matching Colab runtime. They are not exposed as a stable end-user `shv` acceleration API.

## Installation and quick start

### CPU-only: inspect measurements and checksums

Python 3.10+ is required for the metadata tooling (this is a packaging check, not a training compatibility claim):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m shv_preview list
python -m unittest discover -s tests -v
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell.

To check a result archive downloaded from this repository’s `artifacts/results/` mirror (or later from HF):

```bash
python -m shv_preview verify \
  SHV_R62_PROFILE_Q33_A0_RESULT_UPLOAD_TO_CHATGPT.zip \
  SHV_R62_PROFILE_Q33_A0_RESULT_UPLOAD_TO_CHATGPT.zip.sha256
```

That verifies file SHA-256 and ZIP CRC; it does **not** independently establish benchmark correctness.

### GPU reproduction

**Tested research environment (for R60/R62):** Tesla T4, PyTorch `2.14.1+cu130`, Transformers `5.22.1`, bitsandbytes `0.50.2`, and Liger Kernel `0.8.5` for R62. These are the versions recorded by the experiments, not a guarantee of support on other versions or accelerators.

For the most direct reproduction, open the corresponding output-stripped Colab notebook with a CUDA GPU, run all cells, and check the exported result ZIP/`.sha256`. The notebooks embed their own source hashes and perform controlled comparisons. In particular:

- `notebooks/R5A0_MLP_LN2_Live_Custom_Autograd.ipynb` — MLP/LN2 **subgraph** memory and numerical checks.
- `notebooks/R47_Fresh_Short_Trajectory.ipynb` — frozen EM4+D9 short fresh-data test.
- `notebooks/R60_Output_Loss_Lifetime.ipynb` — FULL vs TILED output-loss experiment.
- `notebooks/R62_Public_Baseline_Profiler.ipynb` — Liger/TILED three-run comparison.

See [Reproducing the published measurements](docs/REPRODUCTION.md) for dependencies, conditions, scope, and benchmark hygiene. The required pretrained model and datasets are **not redistributed** here.

## Architecture and research status

| Component | Status |
|---|---|
| MLP/LN2 custom autograd + compact saved states | Tested research prototype |
| Attention saved-state representations | Investigated, with both pass and fail cases; not a general API |
| EM4 short-run full-GPT-2 activation path | Tested; weaker than checkpointing on R57 strong baseline |
| D9 compressed AdamW state | Tested; engineering branch frozen after 8-bit strong-baseline fail |
| Token-tiled output loss | Tested public-system technique, not exclusive to SHV |
| Dynamic HOT/ENCODED/RECOMPUTE/COLD scheduler | Proposed, not implemented as a qualified runtime |
| Universal CUDA/Triton fused training engine | Not available |
| LLM inference acceleration / 16→32 GB equivalence | Not demonstrated |

The earlier R63 diagnostic and the subsequent R76–R81 research direction are distinguished above. The immediate priority is qualifying the new training wrapper and completing the release audit; the general lifecycle planner remains future work.

## Contributing

Issues with a minimal reproducer, raw `max_memory_allocated`/reserved data, software and GPU versions, and gradient/quality checks are especially valuable. Contributions happen by **issues and pull requests**, not unrestricted write access. See [CONTRIBUTING](CONTRIBUTING.md).

## License, credit, and publication status

**Software licensing remains pending.** This public repository does not yet grant a code reuse license. Before labeling it as an OSI-licensed release, select and add an approved `LICENSE` file and review third-party copyrights and any patent plans. See [LICENSE_SELECTION_REQUIRED](LICENSE_SELECTION_REQUIRED.md). Do not interpret public source visibility as an open-source reuse grant until that decision is made.

Reproduction sources are provided with SHA-256 provenance. An evidence-only draft (`r81-research-evidence`) has been created in [GitHub Releases](https://github.com/Mr-wuff/Sub-loop-Heterocoding-VRAM/releases); it is not a published software release. The exact training runtime rc2 wheel passed the T4 GPU smoke; public distribution awaits licensing and rights approval. The GHCR container also requires separate build and GPU validation. GitHub Packages does not provide a Python wheel registry; the planned distribution is a wheel in Releases and a separately validated repository-linked GHCR OCI image. Citation metadata will be completed after the author confirms the preferred name/organization. No HF model weights are published by this project.
