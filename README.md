# Generative Compiler (`generative-compiler`)

[![Documentation Status](https://readthedocs.org/projects/generative-compiler/badge/?version=latest)](https://generative-compiler.readthedocs.io/en/latest/?badge=latest)

**Domain-agnostic TensorIR, composable higher-order automatic differentiation, Array API 2024.12, PyTorch FX (`torch.compile`), and dynamic AOT CUDA / CPU / WASM / WebGPU compiler** powering:

- **[GenerativeQC](https://github.com/jinzhezenggroup/generativeqc)** — GPU-native batched quantum chemistry (HF, DFT, DF, MP2, CCSD(T), DLPNO)
- **[GenerativeMD](https://github.com/jinzhezenggroup/generativemd)** — High-performance compiled molecular dynamics across 25+ MLIPs & empirical potentials
- **[DeePMD-kit](https://github.com/deepmodeling/deepmd-kit)** — Zero-rewrite PyTorch FX acceleration for `se_e2_a`, `DPA4`, `E+F` training, and 3rd-order `E+F+H` Hessian training with $O(1)$ peak VRAM

## Key Capabilities

- **TensorIR (`generative_compiler.tensor`)**: Symbolic dynamic-shape (`N`, `E`, ...) tensor IR with algebraic canonicalization, CSE, arena lifetime packing, and multi-stream CUDA DAG scheduling.
- **Composable Higher-Order AD**: Arbitrary-order `transpose_program` (reverse-mode VJP) and `linearize` (forward-mode JVP) composition on TensorIR — supporting 1st-order forces ($\nabla_{\mathbf{R}} E$), 2nd-order HVP ($H\mathbf{v}$), and 3rd-order Hessian training ($\nabla_\theta \mathcal{L}(E, \mathbf{F}, H\mathbf{v})$) with exact $O(1)$ arena VRAM.
- **Dynamic CUDA / CPU / WASM / WebGPU AOT Emitters**:
  - Zero-LibTorch standalone CUDA C++ with CUDA Graph capture, NodeLocal/EdgeLocal shared-memory fusion, CSR segmented reductions, and `cublasGemmEx` / `cublasGemmStridedBatchedEx` lowering for both dynamic-$M$ forward/backward GEMMs and dynamic-$K$ training weight-gradient contractions ($A^T B$).
  - 2D block-cooperative dynamic-axis parallel reductions for bias/norm gradients.
- **Zero-Rewrite Frontends**:
  - **Array API 2024.12 (`generative_compiler.array_api`)**: Standard `xp` symbolic tracing.
  - **PyTorch Core ATen FX (`generative_compiler.torch_fx`)**: Lower unmodified PyTorch modules (`make_fx` + `core_aten_decompositions`) directly into dynamic TensorIR for `E+F` and `E+F+H` inference and training.

## Installation

```bash
pip install generative-compiler
# With PyTorch FX frontend support:
pip install "generative-compiler[torch]"
```

## Documentation

Full user guides, API reference, and the auto-generated optimization rules catalog are published on Read the Docs:

- **[generative-compiler.readthedocs.io](https://generative-compiler.readthedocs.io/)**

To build the Sphinx documentation locally:

```bash
pip install -e ".[docs]"
sphinx-build -W --keep-going -b html docs docs/_build/html
```

## License

Licensed under **Apache-2.0 WITH LLVM-exception** (see [LICENSE](LICENSE)). Compatible with GPL-3.0 (`generativeqc`, `generativemd`), LGPL-3.0 (`deepmd-kit`), and unrestricted distribution of AOT-generated native/CUDA/WASM code.
