# Generative Compiler (`generative-compiler`)

[![Documentation Status](https://readthedocs.org/projects/generative-compiler/badge/?version=latest)](https://compiler.jinzhezeng.group/en/latest/?badge=latest)
[![Codecov](https://codecov.io/gh/jinzhezenggroup/generative-compiler/graph/badge.svg)](https://codecov.io/gh/jinzhezenggroup/generative-compiler)

**Domain-agnostic TensorIR, composable automatic differentiation, Array API 2025.12, PyTorch FX (`torch.compile`), JAX Jaxpr, and dynamic AOT CUDA / CPU / WASM / WebGPU compiler** powering:

- **[GenerativeQC](https://github.com/jinzhezenggroup/generativeqc)** — GPU-native batched quantum chemistry (HF, DFT, DF, MP2, CCSD(T), DLPNO)
- **[GenerativeMD](https://github.com/jinzhezenggroup/generativemd)** — High-performance compiled molecular dynamics across MLIPs & empirical potentials

## Key Capabilities

- **TensorIR (`generative_compiler.tensor`)**: Symbolic dynamic-shape (`N`, `E`, ...) SSA tensor IR with algebraic canonicalization, CSE, arena lifetime packing, and multi-stream CUDA DAG scheduling.
- **Composable Automatic Differentiation**: Pure IR-to-IR `transpose_program` (reverse-mode VJP) and `linearize` (forward-mode JVP) on TensorIR, including complex Wirtinger/R-linear AD and automatic special-derivative recognition (`SAD001`–`SAD013`).
- **Dynamic CUDA / CPU / WASM / WebGPU AOT Emitters**:
  - Zero-LibTorch standalone CUDA C++ with CUDA Graph capture, NodeLocal/EdgeLocal shared-memory fusion, CSR segmented reductions, and `cublasGemmEx` / `cublasGemmStridedBatchedEx` lowering.
  - Portable C++17 / WASM-SIMD and WebGPU 1.0 WGSL compute shader bundles sharing a byte-identical `weights.bin`.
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

### Zero-Code-Change Potential Acceleration (`gc.accelerate`)

Automatically lower unmodified $O(N^2)$ JAX / JAX-MD or PyTorch pairwise potentials into $O(N)$ native C++17 (OpenMP) or zero-sync CUDA XLA FFI kernels—auto-inferring cutoff radius, periodic box, backend, and GPU architecture on first call:

```python
import jax
from jax_md import energy, space
import generative_compiler as gc

disp_fn, shift_fn = space.periodic(box_l)
energy_fn = gc.accelerate(
    energy.morse_pair(disp_fn, r_onset=4.0, r_cutoff=5.0, sigma=2.5, epsilon=0.35, alpha=1.4)
)
force_fn = jax.jit(jax.grad(lambda r: -energy_fn(r)))

# Also works as a decorator for PyTorch or JAX functions:
@gc.accelerate
def my_potential(pos):
    ...
```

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
