# Reproduction and tested environment

Use Tesla T4 with working native CUDA PyTorch on Linux. Recorded: Python 3.13.16, torch 2.14.1+cu130, transformers 5.22.1, bitsandbytes 0.50.2, Triton 3.8.0, driver 580.82.07 (R81B). The historical R79 data loader additionally uses PyArrow 23.0.1. The source package declares torch>=2.10 as a dependency, not a qualification for every version.

Prefer the self-contained output-stripped notebooks in ../notebooks/. R81B installs the exact wheel with --no-deps in an isolated directory; it checks installed dependency versions and preserves torch/Triton. R77 and R79 unpack hashed source archives, verify provenance, download pinned assets and run their frozen contracts.

If installing dependencies manually, freeze the existing CUDA torch/Triton versions using a pip constraints file:
```bash
python -c 'import importlib.metadata as m; print("torch=="+m.version("torch")); print("triton=="+m.version("triton"))' > cuda-constraints.txt
python -m pip install -c cuda-constraints.txt transformers==5.22.1 bitsandbytes==0.50.2
python -m pip install --no-deps shv_research_runtime-0.1.0rc2-py3-none-any.whl
shv doctor
shv self-test
shv smoke --out runs/smoke
```
If dependency resolution fails, do not replace the CUDA stack silently; record the error. The notebook gives a more controlled setup. Smoke downloads GPT-2, checks historical initial parameter hash, runs three isolated workers for two synthetic updates and archives numerical/allocator records. Its PASS is only installation qualification.

R79: run all cells in R79_WikiText2_Benchmark.ipynb. Compare two reversed blocks of 16 measured updates, full numerical gates, separate train/validation token streams and conditioning. R77: run all cells in R77_Capacity.ipynb; native allocator cap is applied after common initialization. Neither experiment changes the frozen R76 source. Source archive and wheel SHA-256 are checked by the notebooks.

Public measurements and aggregate numerical records are in benchmarks/ and the HF dataset. Private logs and model/gradient tensors are not distributed. Review new results before uploading. RTX 5080 and other hardware are not yet GPU-qualified.
