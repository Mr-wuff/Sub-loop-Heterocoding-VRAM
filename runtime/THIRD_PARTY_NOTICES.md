# Third-party notices and license scope

On 2026-12-01 the project owner approved Apache-2.0 for SHV-owned source, confirmed publication rights and consideration of IP/patent strategy, and authorized v0.1.0rc2 public distribution. The root license and notices apply to SHV-owned contributions, including the frozen runtime and authored reproduction code. They do not relicense upstream software, pretrained weights, training data or third-party portions of historical records.

The runtime source/wheel contains SHV Python modules calling external public APIs, not vendored vendor kernels, pretrained weights or dataset files. The reviewed release set comprises the exact R81B wheel, its extracted Python source, output-stripped R77/R79/R81B notebooks, and curated metrics/docs. No authentication secrets or private training logs are intended for distribution. A static credential/provenance scan is not a legal certification of all historical archives; their original rights/notices remain intact.

Dependencies installed separately:
- PyTorch: BSD-3-Clause project with additional component licenses — https://github.com/pytorch/pytorch/blob/main/LICENSE
- Hugging Face Transformers: Apache-2.0 — https://github.com/huggingface/transformers/blob/main/LICENSE
- bitsandbytes: MIT — https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/LICENSE
- Triton: upstream license and component notices — https://github.com/triton-lang/triton/blob/main/LICENSE
- PyArrow (historical data loading): Apache project notices — https://github.com/apache/arrow/blob/main/LICENSE.txt
- Liger Kernel (historical external diagnostic only): upstream terms — https://github.com/linkedin/Liger-Kernel
- GPT-2: https://huggingface.co/openai-community/gpt2 (MIT model card). Download at runtime.
- WikiText-2: https://huggingface.co/datasets/Salesforce/wikitext (CC BY-SA 3.0 / GFDL metadata). Download at runtime; no original corpus redistributed.

The exact tested wheel predates license approval and retains its old package metadata. Distribute it together with LICENSE and these notices; the licensed bundle is the canonical binary distribution. No CUDA base image or vendor binary is included in the release. Re-audit the complete dependency/notice set before distributing a container image.
