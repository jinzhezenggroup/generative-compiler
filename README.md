# Generative Compiler (`generative-compiler`)

[![Documentation Status](https://readthedocs.org/projects/generative-compiler/badge/?version=latest)](https://compiler.jinzhezeng.group/en/latest/?badge=latest)
[![Codecov](https://codecov.io/gh/jinzhezenggroup/generative-compiler/graph/badge.svg)](https://codecov.io/gh/jinzhezenggroup/generative-compiler)

**Domain-agnostic TensorIR, composable automatic differentiation, Array API 2025.12, PyTorch FX (`torch.compile`), JAX Jaxpr, and dynamic AOT CUDA / CPU / WASM / WebGPU compiler** powering:

- **[GenerativeQC](https://github.com/jinzhezenggroup/generativeqc)** — GPU-native batched quantum chemistry (HF, DFT, DF, MP2, CCSD(T), DLPNO)
- **[GenerativeMD](https://github.com/jinzhezenggroup/generativemd)** — High-performance compiled molecular dynamics across MLIPs & empirical potentials

## Key Capabilities

- **7-Layer Modular Architecture**: Clean, AST-enforced DAG separating `common` → `ir` → `ad` → `opt` → `low_ir` → target-isolated `backends.{cpu,cuda,wasm,webgpu}` → frontends (with 100% backwards-compatible `generative_compiler.tensor.*` paths).
- **TensorIR (`generative_compiler.ir`)**: Symbolic dynamic-shape (`N`, `E`, ...) SSA tensor IR with algebraic canonicalization, CSE, arena lifetime packing, and multi-stream CUDA DAG scheduling.
- **Composable Automatic Differentiation (`generative_compiler.ad`)**: Pure IR-to-IR `transpose_program` (reverse-mode VJP) and `linearize` (forward-mode JVP) on TensorIR, including complex Wirtinger/R-linear AD and automatic special-derivative recognition (`SAD001`–`SAD013`).
- **Structured Low-Level Tile/Loop IR (`generative_compiler.low_ir`)**: NumPy-free kernel AST with static safety verification (divergent-barrier and shared-memory checks), composable FMA/LICM/CSE/DCE passes, and unified CUDA / C++17 / WGSL emitters.
- **Dynamic CUDA / CPU / WASM / WebGPU AOT Backends (`generative_compiler.backends`)**:
  - Zero-LibTorch standalone CUDA C++ (`backends.cuda`) with declarative `DynamicFusionPipeline` pass auditing, CUDA Graph capture, NodeLocal/EdgeLocal shared-memory fusion, CSR segmented reductions, and `cublasGemmEx` / `cublasGemmStridedBatchedEx` lowering.
  - Portable C++17 / WASM-SIMD (`backends.cpu`, `backends.wasm`) and WebGPU 1.0 WGSL (`backends.webgpu`) compute shader bundles sharing a byte-identical `weights.bin`.
- **Zero-Rewrite Frontends**:
  - **Array API 2025.12 (`generative_compiler.array_api`)**: Standard `xp` symbolic tracing with zero-copy DLPack interop.
  - **PyTorch Core ATen FX (`generative_compiler.torch_fx`)**: Registered `torch_dynamo_backends` entry point (`torch.compile(model, backend="generative_compiler")`) plus direct `make_fx` + `core_aten_decompositions` lowering to TensorIR.
  - **JAX `ClosedJaxpr` (`generative_compiler.jax_jaxpr`)**: Lower pure JAX / Flax / Equinox functions via `jax.make_jaxpr` directly into dynamic TensorIR.

## Installation

```bash
pip install generative-compiler
# With PyTorch FX / torch.compile backend support:
pip install "generative-compiler[torch]"
# With JAX ClosedJaxpr frontend support:
pip install "generative-compiler[jax]"
```

## Quick Examples

### PyTorch `torch.compile` Backend

```python
import torch

model = torch.nn.Sequential(
    torch.nn.Linear(8, 16),
    torch.nn.SiLU(),
    torch.nn.Linear(16, 1),
)
compiled = torch.compile(model, backend="generative_compiler")
out = compiled(torch.randn(10, 8))
```

## Reproducible Benchmarks

A standalone, zero-download benchmark script compares native compiled TensorIR
against eager PyTorch / NumPy on a QC tensor contraction and a dynamic
``(N, E)`` energy+force graph (including optimizer ablation and effective
execution-path verification):

```bash
python benchmarks/reproducible_compiler_bench.py --quick
```

## Documentation

Full user guides, API reference, and the auto-generated optimization rules catalog are published on Read the Docs:

- **[compiler.jinzhezeng.group](https://compiler.jinzhezeng.group/)**

To build the Sphinx documentation locally:

```bash
pip install -e ".[docs]"
sphinx-build -W --keep-going -b html docs docs/_build/html
```

## License

Licensed under **Apache-2.0 WITH LLVM-exception** (see [LICENSE](LICENSE)). Compatible with GPL-3.0 (`generativeqc`, `generativemd`) and unrestricted distribution of AOT-generated native/CUDA/WASM code.
