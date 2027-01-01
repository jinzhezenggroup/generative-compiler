"""End-to-end tests for GitHub issue #80: versioned native MLIP training C ABI (CPU & CUDA)."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import struct
import subprocess
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generative_compiler.array_api.array import SymbolicArray
from generative_compiler.mlip import (
    ArrayApiTracer,
    build_edge_directional_hessian_training_program,
    build_edge_inference_program,
    build_edge_training_program,
    export_native_mlip_training_artifact,
)
from generative_compiler.mlip._train_export_bridge import (
    TRAIN_WEIGHTS_HEADER_FMT,
    TRAIN_WEIGHTS_HEADER_SIZE,
    fnv1a64,
)
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    TensorSpec,
    execute,
)
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.ir import input_tensor as ir_input

if TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.mlip.array_api_trace import TracedMlipProgram

# ---------------------------------------------------------------------------
# Shared extended active-learning fixture (p_0, p_1, tied p_shared, frozen branch)
# ---------------------------------------------------------------------------


def _build_extended_mlip_fixture(
    n_t: int = 5,
    e_t: int = 8,
    *,
    dtype: str = "float32",
    seed: int = 80,
) -> dict[str, Any]:
    """Build the extended two-parameter MLIP fixture with a tied param and frozen branch.

    Extends ``test_general_ad_and_dynamic_fusion.py`` L527-598 with:
    - ``p_0`` (3, 16) trainable
    - ``p_1`` (16, 1) trainable
    - ``p_shared`` (3,) tied trainable parameter consumed in TWO separate energy branches
    - ``frozen_bias`` (16,) and ``frozen_scale`` () frozen branch whose squares fold statically
    """
    tr = ArrayApiTracer()
    ev = tr.register_input("edge_vec", (e_t, 3), dtype=dtype, differentiable=True)
    dst_idx = tr.register_input("dst_idx", (e_t,), dtype="int64")
    src_idx = tr.register_input("src_idx", (e_t,), dtype="int64")
    e_ref = tr.register_input("e_ref", (), dtype=dtype)
    f_ref = tr.register_input("f_ref", (n_t, 3), dtype=dtype)
    inv_n = tr.register_input("inv_n", (), dtype=dtype)
    w_e = tr.register_input("w_e", (), dtype=dtype)
    w_f = tr.register_input("w_f", (), dtype=dtype)

    p0 = SymbolicArray(
        ir_input(
            "p_0",
            TensorSpec(
                (
                    Index("a0", IndexSpace("_array_extent_3", "matrix", 3)),
                    Index("a1", IndexSpace("_array_extent_16", "matrix", 16)),
                ),
                dtype=dtype,
                role="input",
                differentiable=True,
            ),
        )
    )
    p1 = SymbolicArray(
        ir_input(
            "p_1",
            TensorSpec(
                (
                    Index("b0", IndexSpace("_array_extent_16", "matrix", 16)),
                    Index("b1", IndexSpace("_array_extent_1", "matrix", 1)),
                ),
                dtype=dtype,
                role="input",
                differentiable=True,
            ),
        )
    )
    p_shared = SymbolicArray(
        ir_input(
            "p_shared",
            TensorSpec(
                (Index("s0", IndexSpace("_array_extent_3", "matrix", 3)),),
                dtype=dtype,
                role="input",
                differentiable=True,
            ),
        )
    )
    frozen_bias = tr.register_input(
        "frozen_bias", (16,), dtype=dtype, differentiable=False
    )
    frozen_scale = tr.register_input(
        "frozen_scale", (), dtype=dtype, differentiable=False
    )

    with tr.activate():
        # Main MLP branch with statically foldable frozen_bias * frozen_bias.
        h = tr.tanh(tr.matmul(ev, p0) + frozen_bias * frozen_bias)
        e_mlp = tr.sum(tr.reshape(tr.matmul(h, p1), (e_t,)), axis=0)
        # Tied parameter p_shared used in TWO distinct branches:
        #   Branch A: linear projection of edge_vec
        #   Branch B: quadratic edge-length scaling modulated by frozen_scale * frozen_scale
        e_tied_a = tr.sum(ev * p_shared)
        e_tied_b = tr.sum((ev * ev) * (p_shared * p_shared)) * (
            frozen_scale * frozen_scale
        )
        total_e = e_mlp + e_tied_a + e_tied_b

    rng = np.random.default_rng(seed)
    np_dt = np.dtype(dtype)
    initial_params = {
        "p_0": rng.normal(scale=0.35, size=(3, 16)).astype(np_dt),
        "p_1": rng.normal(scale=0.35, size=(16, 1)).astype(np_dt),
        "p_shared": np.array([0.4, -0.25, 0.3], dtype=np_dt),
    }
    frozen_weights = {
        "frozen_bias": rng.normal(scale=0.2, size=(16,)).astype(np_dt),
        "frozen_scale": np.array(0.6, dtype=np_dt),
    }
    all_weight_feeds = {**tr.weights, **frozen_weights}

    return {
        "energy_node": total_e,
        "trainable_param_names": ("p_0", "p_1", "p_shared"),
        "initial_param_values": initial_params,
        "frozen_weights": frozen_weights,
        "weight_feeds": all_weight_feeds,
        "dst_idx_node": dst_idx,
        "src_idx_node": src_idx,
        "e_ref_node": e_ref,
        "f_ref_node": f_ref,
        "inv_n_node": inv_n,
        "w_e_node": w_e,
        "w_f_node": w_f,
        "dynamic_axes": {
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "src_idx": {0: "E"},
            "f_ref": {0: "N"},
        },
        "symbol_order": ("N", "E"),
        "index_target_symbols": {"dst_idx": "N", "src_idx": "N"},
    }


def _make_sample_batch(
    n_atoms: int,
    n_edges: int,
    *,
    dtype: str,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    np_dt = np.dtype(dtype)
    dst = np.arange(n_edges, dtype=np.int64) % n_atoms
    src = (
        dst + 1 + (np.arange(n_edges, dtype=np.int64) % max(1, n_atoms - 1))
    ) % n_atoms
    return {
        "n_atoms": n_atoms,
        "n_edges": n_edges,
        "edge_vec": rng.normal(scale=0.55, size=(n_edges, 3)).astype(np_dt),
        "dst_idx": dst,
        "src_idx": src,
        "e_ref": np.array(float(rng.normal(scale=0.5)), dtype=np_dt),
        "f_ref": rng.normal(scale=0.4, size=(n_atoms, 3)).astype(np_dt),
        "inv_n": np.array(1.0 / n_atoms, dtype=np_dt),
        "w_e": np.array(1.25, dtype=np_dt),
        "w_f": np.array(2.5, dtype=np_dt),
    }


def _assert_zero_python_or_torch_deps(binary_path: Path) -> None:
    """Confirm via ldd that an exported .so or C++ driver has zero libpython/libtorch linkage."""
    ldd_bin = shutil.which("ldd")
    if ldd_bin is None:
        return
    proc = subprocess.run(
        [ldd_bin, str(binary_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    lower = proc.stdout.lower()
    for forbidden in (
        "libpython",
        "libtorch",
        "libc10",
        "libtorch_cpu",
        "libtorch_cuda",
    ):
        assert forbidden not in lower, (
            f"Forbidden runtime dependency {forbidden!r} linked into {binary_path}:\n{proc.stdout}"
        )


def _write_batch_bin(path: Path, batch: dict[str, Any]) -> None:
    """Serialize one batch in a simple flat binary format for the standalone C++17 driver."""
    with open(path, "wb") as fh:
        fh.write(np.int32(batch["n_atoms"]).tobytes())
        fh.write(np.int32(batch["n_edges"]).tobytes())
        fh.write(np.float64(float(batch["e_ref"])).tobytes())
        fh.write(np.float64(float(batch["inv_n"])).tobytes())
        fh.write(np.float64(float(batch["w_e"])).tobytes())
        fh.write(np.float64(float(batch["w_f"])).tobytes())
        fh.write(np.ascontiguousarray(batch["edge_vec"]).tobytes())
        fh.write(np.ascontiguousarray(batch["dst_idx"], dtype=np.int64).tobytes())
        fh.write(np.ascontiguousarray(batch["src_idx"], dtype=np.int64).tobytes())
        fh.write(np.ascontiguousarray(batch["f_ref"]).tobytes())


def _standalone_cpp17_driver_source(is_fp64: bool) -> str:
    """Return a zero-Python, zero-PyTorch standalone C++17 active-learning driver."""
    real_t = "double" if is_fp64 else "float"
    dtype_enum = "GQC_MLIP_DTYPE_FP64" if is_fp64 else "GQC_MLIP_DTYPE_FP32"
    wrong_dtype_enum = "GQC_MLIP_DTYPE_FP32" if is_fp64 else "GQC_MLIP_DTYPE_FP64"
    return f"""
#include <mlip_train.h>

#include <dlfcn.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using Real = {real_t};

struct BatchData {{
  int32_t n_atoms = 0;
  int32_t n_edges = 0;
  double e_ref = 0.0;
  double inv_n = 0.0;
  double w_e = 0.0;
  double w_f = 0.0;
  std::vector<Real> edge_vec;
  std::vector<int64_t> dst_idx;
  std::vector<int64_t> src_idx;
  std::vector<Real> f_ref;
}};

static BatchData load_batch(const std::string& path) {{
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {{
    std::cerr << "Failed to open batch: " << path << "\\n";
    std::exit(2);
  }}
  BatchData b;
  ifs.read(reinterpret_cast<char*>(&b.n_atoms), sizeof(int32_t));
  ifs.read(reinterpret_cast<char*>(&b.n_edges), sizeof(int32_t));
  ifs.read(reinterpret_cast<char*>(&b.e_ref), sizeof(double));
  ifs.read(reinterpret_cast<char*>(&b.inv_n), sizeof(double));
  ifs.read(reinterpret_cast<char*>(&b.w_e), sizeof(double));
  ifs.read(reinterpret_cast<char*>(&b.w_f), sizeof(double));
  b.edge_vec.resize(static_cast<std::size_t>(b.n_edges) * 3ULL);
  b.dst_idx.resize(static_cast<std::size_t>(b.n_edges));
  b.src_idx.resize(static_cast<std::size_t>(b.n_edges));
  b.f_ref.resize(static_cast<std::size_t>(b.n_atoms) * 3ULL);
  ifs.read(reinterpret_cast<char*>(b.edge_vec.data()), static_cast<std::streamsize>(b.edge_vec.size() * sizeof(Real)));
  ifs.read(reinterpret_cast<char*>(b.dst_idx.data()), static_cast<std::streamsize>(b.dst_idx.size() * sizeof(int64_t)));
  ifs.read(reinterpret_cast<char*>(b.src_idx.data()), static_cast<std::streamsize>(b.src_idx.size() * sizeof(int64_t)));
  ifs.read(reinterpret_cast<char*>(b.f_ref.data()), static_cast<std::streamsize>(b.f_ref.size() * sizeof(Real)));
  return b;
}}

static void write_vec(const std::string& path, const std::vector<Real>& v) {{
  std::ofstream ofs(path, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(Real)));
}}

#define CHECK_EQ(a, b, msg) do {{ \\
  if ((a) != (b)) {{ \\
    std::cerr << "CHECK_EQ failed: " << (msg) << " (" << (a) << " != " << (b) << ")\\n"; \\
    return 10; \\
  }} \\
}} while (0)

#define CHECK_TRUE(cond, msg) do {{ \\
  if (!(cond)) {{ \\
    std::cerr << "CHECK_TRUE failed: " << (msg) << "\\n"; \\
    return 11; \\
  }} \\
}} while (0)

int main(int argc, char** argv) {{
  if (argc < 6) {{
    std::cerr << "Usage: driver <so_path> <batch1.bin> <batch2.bin> <out_dir> <expect_backend> [lr]\\n";
    return 1;
  }}
  const std::string so_path = argv[1];
  const BatchData b1 = load_batch(argv[2]);
  const BatchData b2 = load_batch(argv[3]);
  const std::string out_dir = argv[4];
  const uint32_t expect_backend = static_cast<uint32_t>(std::atoi(argv[5]));
  const double lr = (argc >= 7) ? std::atof(argv[6]) : 0.05;

  void* dl = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!dl) {{
    std::cerr << "dlopen failed: " << dlerror() << "\\n";
    return 2;
  }}
  auto get_caps = reinterpret_cast<gqc_mlip_train_get_capabilities_fn>(dlsym(dl, "gqc_mlip_train_get_capabilities"));
  auto param_count = reinterpret_cast<gqc_mlip_train_param_count_fn>(dlsym(dl, "gqc_mlip_train_param_count"));
  auto param_desc = reinterpret_cast<gqc_mlip_train_param_desc_fn>(dlsym(dl, "gqc_mlip_train_param_desc"));
  auto find_param = reinterpret_cast<gqc_mlip_train_find_param_fn>(dlsym(dl, "gqc_mlip_train_find_param"));
  auto create_fn = reinterpret_cast<gqc_mlip_train_create_fn>(dlsym(dl, "gqc_mlip_train_create"));
  auto clone_fn = reinterpret_cast<gqc_mlip_train_clone_fn>(dlsym(dl, "gqc_mlip_train_clone"));
  auto destroy_fn = reinterpret_cast<gqc_mlip_train_destroy_fn>(dlsym(dl, "gqc_mlip_train_destroy"));
  auto weight_gen = reinterpret_cast<gqc_mlip_train_weight_generation_fn>(dlsym(dl, "gqc_mlip_train_weight_generation"));
  auto get_stats = reinterpret_cast<gqc_mlip_train_get_stats_fn>(dlsym(dl, "gqc_mlip_train_get_stats"));
  auto eval_inf = reinterpret_cast<gqc_mlip_train_eval_inference_fn>(dlsym(dl, "gqc_mlip_train_eval_inference"));
  auto step_ef = reinterpret_cast<gqc_mlip_train_step_ef_fn>(dlsym(dl, "gqc_mlip_train_step_ef"));
  auto get_param = reinterpret_cast<gqc_mlip_train_get_param_fn>(dlsym(dl, "gqc_mlip_train_get_param"));
  auto update_params = reinterpret_cast<gqc_mlip_train_update_params_fn>(dlsym(dl, "gqc_mlip_train_update_params"));
  auto export_wbuf = reinterpret_cast<gqc_mlip_train_export_weights_buffer_fn>(dlsym(dl, "gqc_mlip_train_export_weights_buffer"));
  auto load_wbuf = reinterpret_cast<gqc_mlip_train_load_weights_buffer_fn>(dlsym(dl, "gqc_mlip_train_load_weights_buffer"));
  auto last_err = reinterpret_cast<gqc_mlip_train_last_error_fn>(dlsym(dl, "gqc_mlip_train_last_error"));
  CHECK_TRUE(get_caps && param_count && param_desc && find_param && create_fn && clone_fn &&
             destroy_fn && weight_gen && get_stats && eval_inf && step_ef && get_param &&
             update_params && export_wbuf && load_wbuf && last_err, "All ABI symbols resolved");

  // 1. Capabilities and schema discovery.
  const gqc_mlip_train_capabilities_t* caps = get_caps();
  CHECK_TRUE(caps != nullptr, "capabilities non-null");
  CHECK_EQ(caps->abi_version, GQC_MLIP_TRAIN_ABI_VERSION, "ABI version");
  CHECK_EQ(caps->backend, expect_backend, "backend");
  CHECK_EQ(caps->float_dtype, {dtype_enum}, "float_dtype");
  CHECK_TRUE((caps->flags & GQC_MLIP_TRAIN_CAP_EF_TRAIN) != 0u, "EF train cap");
  CHECK_TRUE((caps->flags & GQC_MLIP_TRAIN_CAP_INFERENCE) != 0u, "inference cap");
  CHECK_TRUE((caps->flags & GQC_MLIP_TRAIN_CAP_MUTABLE_WEIGHTS) != 0u, "mutable weights cap");
  CHECK_TRUE((caps->flags & GQC_MLIP_TRAIN_CAP_GRAD_OVERWRITE) != 0u, "overwrite cap");
  CHECK_TRUE((caps->flags & GQC_MLIP_TRAIN_CAP_GRAD_ACCUMULATE) != 0u, "accumulate cap");
  CHECK_TRUE((caps->flags & GQC_MLIP_TRAIN_CAP_WEIGHT_SERIALIZE) != 0u, "serialize cap");
  CHECK_TRUE((caps->flags & GQC_MLIP_TRAIN_CAP_CONTEXT_ISOLATION) != 0u, "isolation cap");
  if (expect_backend == GQC_MLIP_TRAIN_BACKEND_CUDA) {{
    CHECK_TRUE((caps->flags & GQC_MLIP_TRAIN_CAP_CUDA_GRAPH) != 0u, "CUDA graph cap");
  }}
  CHECK_EQ(param_count(), 5, "total param count (3 trainable + 2 frozen)");
  CHECK_EQ(caps->n_trainable_params, 3, "trainable count");
  CHECK_EQ(caps->n_frozen_params, 2, "frozen count");

  const int32_t id_p0 = find_param("p_0");
  const int32_t id_p1 = find_param("p_1");
  const int32_t id_ps = find_param("p_shared");
  const int32_t id_fb = find_param("frozen_bias");
  const int32_t id_fs = find_param("frozen_scale");
  CHECK_EQ(id_p0, 0, "p_0 id");
  CHECK_EQ(id_p1, 1, "p_1 id");
  CHECK_EQ(id_ps, 2, "p_shared id");
  CHECK_TRUE(id_fb >= 3 && id_fs >= 3, "frozen ids");

  std::vector<gqc_mlip_param_desc_t> descs(5);
  for (int32_t i = 0; i < 5; ++i) {{
    CHECK_EQ(param_desc(i, &descs[i]), GQC_MLIP_TRAIN_OK, "param_desc");
    CHECK_EQ(descs[i].param_id, i, "desc param_id");
    CHECK_EQ(descs[i].dtype, {dtype_enum}, "desc dtype");
    CHECK_EQ(descs[i].layout, GQC_MLIP_LAYOUT_ROW_MAJOR, "desc layout");
  }}
  CHECK_EQ(descs[id_ps].is_trainable, 1, "p_shared trainable");
  CHECK_TRUE(descs[id_ps].tied_group_id >= 0, "p_shared tied_group_id");
  CHECK_TRUE(descs[id_ps].tie_use_count >= 2, "p_shared tie_use_count >= 2");
  CHECK_EQ(descs[id_fb].is_frozen, 1, "frozen_bias is_frozen");
  CHECK_EQ(descs[id_fb].is_trainable, 0, "frozen_bias not trainable");
  CHECK_EQ(descs[id_fs].is_frozen, 1, "frozen_scale is_frozen");
  CHECK_EQ(descs[id_fs].ndim, 0, "frozen_scale scalar ndim=0");

  // 2. Create TWO independent contexts from the same loaded library (auto-locating weights.bin).
  gqc_mlip_train_handle_t ctx_a = nullptr;
  gqc_mlip_train_handle_t ctx_b = nullptr;
  CHECK_EQ(create_fn(nullptr, &ctx_a), GQC_MLIP_TRAIN_OK, "create ctx_a");
  CHECK_EQ(create_fn(nullptr, &ctx_b), GQC_MLIP_TRAIN_OK, "create ctx_b");
  CHECK_EQ(weight_gen(ctx_a), 1ULL, "initial gen ctx_a");
  CHECK_EQ(weight_gen(ctx_b), 1ULL, "initial gen ctx_b");

  auto make_edge_batch = [](const BatchData& b) {{
    gqc_mlip_train_edge_batch_t eb = {{}};
    eb.struct_size = static_cast<uint32_t>(sizeof(eb));
    eb.n_atoms = b.n_atoms;
    eb.n_edges = b.n_edges;
    eb.edge_vec = b.edge_vec.data();
    eb.dst_idx = b.dst_idx.data();
    eb.src_idx = b.src_idx.data();
    eb.dst_type = nullptr;
    eb.inputs_on_device = 0;
    eb.float_dtype = {dtype_enum};
    return eb;
  }};
  const gqc_mlip_train_edge_batch_t eb1 = make_edge_batch(b1);
  const gqc_mlip_train_edge_batch_t eb2 = make_edge_batch(b2);

  // 3. Initial inference on ctx_a and ctx_b (must match identically).
  double e_init_a = 0.0, e_init_b = 0.0;
  std::vector<Real> f_init_a(static_cast<std::size_t>(b1.n_atoms) * 3ULL, 0);
  std::vector<Real> f_init_b(static_cast<std::size_t>(b1.n_atoms) * 3ULL, 0);
  CHECK_EQ(eval_inf(ctx_a, &eb1, &e_init_a, f_init_a.data(), 0, nullptr), GQC_MLIP_TRAIN_OK, "init inf a");
  CHECK_EQ(eval_inf(ctx_b, &eb1, &e_init_b, f_init_b.data(), 0, nullptr), GQC_MLIP_TRAIN_OK, "init inf b");
  CHECK_TRUE(e_init_a == e_init_b, "ctx_a and ctx_b initial energy identical");
  CHECK_TRUE(std::memcmp(f_init_a.data(), f_init_b.data(), f_init_a.size() * sizeof(Real)) == 0,
             "ctx_a and ctx_b initial forces identical");

  // 4. Test GRAD_OVERWRITE + GRAD_ACCUMULATE across (N1, E1) and (N2, E2).
  std::vector<Real> g0(descs[0].numel, 0), g1(descs[1].numel, 0), gs(descs[2].numel, 0);
  void* grad_ptrs[3] = {{ g0.data(), g1.data(), gs.data() }};
  double loss_acc_1 = 0.0, loss_acc_2 = 0.0;

  gqc_mlip_train_step_config_t cfg1 = {{}};
  cfg1.struct_size = static_cast<uint32_t>(sizeof(cfg1));
  cfg1.e_ref = b1.e_ref;
  cfg1.f_ref = b1.f_ref.data();
  cfg1.w_e = b1.w_e;
  cfg1.w_f = b1.w_f;
  cfg1.inv_n = b1.inv_n;
  cfg1.grad_mode = GQC_MLIP_GRAD_OVERWRITE;
  cfg1.buffers_on_device = 0;

  gqc_mlip_train_step_output_t out_acc = {{}};
  out_acc.struct_size = static_cast<uint32_t>(sizeof(out_acc));
  out_acc.out_loss = &loss_acc_1;
  out_acc.grad_ptrs = grad_ptrs;
  out_acc.n_grads = 3;
  CHECK_EQ(step_ef(ctx_a, &eb1, &cfg1, &out_acc, nullptr), GQC_MLIP_TRAIN_OK, "acc probe step 1");

  gqc_mlip_train_step_config_t cfg2 = {{}};
  cfg2.struct_size = static_cast<uint32_t>(sizeof(cfg2));
  cfg2.e_ref = b2.e_ref;
  cfg2.f_ref = b2.f_ref.data();
  cfg2.w_e = b2.w_e;
  cfg2.w_f = b2.w_f;
  cfg2.inv_n = b2.inv_n;
  cfg2.grad_mode = GQC_MLIP_GRAD_ACCUMULATE;
  cfg2.buffers_on_device = 0;
  out_acc.out_loss = &loss_acc_2;
  CHECK_EQ(step_ef(ctx_a, &eb2, &cfg2, &out_acc, nullptr), GQC_MLIP_TRAIN_OK, "acc probe step 2");
  write_vec(out_dir + "/acc_g0.bin", g0);
  write_vec(out_dir + "/acc_g1.bin", g1);
  write_vec(out_dir + "/acc_gs.bin", gs);

  // 5. Perform 2 caller-side SGD steps on ctx_a at (N1, E1), measuring step, refresh, and resumed inference times.
  std::vector<Real> p0_cur(descs[0].numel), p1_cur(descs[1].numel), ps_cur(descs[2].numel);
  CHECK_EQ(get_param(ctx_a, 0, p0_cur.data(), descs[0].nbytes, 0, nullptr), GQC_MLIP_TRAIN_OK, "get p0");
  CHECK_EQ(get_param(ctx_a, 1, p1_cur.data(), descs[1].nbytes, 0, nullptr), GQC_MLIP_TRAIN_OK, "get p1");
  CHECK_EQ(get_param(ctx_a, 2, ps_cur.data(), descs[2].nbytes, 0, nullptr), GQC_MLIP_TRAIN_OK, "get ps");

  double step_losses[2] = {{0.0, 0.0}};
  double step_energies[2] = {{0.0, 0.0}};
  double post_inf_energies[2] = {{0.0, 0.0}};
  double train_step_ms = 0.0, weight_refresh_ms = 0.0, resumed_inf_ms = 0.0;

  for (int step = 0; step < 2; ++step) {{
    std::vector<Real> step_f(static_cast<std::size_t>(b1.n_atoms) * 3ULL, 0);
    gqc_mlip_train_step_output_t out_s = {{}};
    out_s.struct_size = static_cast<uint32_t>(sizeof(out_s));
    out_s.out_loss = &step_losses[step];
    out_s.out_energy = &step_energies[step];
    out_s.out_forces = step_f.data();
    out_s.grad_ptrs = grad_ptrs;
    out_s.n_grads = 3;

    const auto t0 = std::chrono::steady_clock::now();
    CHECK_EQ(step_ef(ctx_a, &eb1, &cfg1, &out_s, nullptr), GQC_MLIP_TRAIN_OK, "sgd train step");
    const auto t1 = std::chrono::steady_clock::now();
    train_step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    write_vec(out_dir + "/step" + std::to_string(step) + "_f.bin", step_f);
    write_vec(out_dir + "/step" + std::to_string(step) + "_g0.bin", g0);
    write_vec(out_dir + "/step" + std::to_string(step) + "_g1.bin", g1);
    write_vec(out_dir + "/step" + std::to_string(step) + "_gs.bin", gs);

    for (std::size_t i = 0; i < p0_cur.size(); ++i) p0_cur[i] = static_cast<Real>(p0_cur[i] - static_cast<Real>(lr) * g0[i]);
    for (std::size_t i = 0; i < p1_cur.size(); ++i) p1_cur[i] = static_cast<Real>(p1_cur[i] - static_cast<Real>(lr) * g1[i]);
    for (std::size_t i = 0; i < ps_cur.size(); ++i) ps_cur[i] = static_cast<Real>(ps_cur[i] - static_cast<Real>(lr) * gs[i]);

    gqc_mlip_param_update_t ups[3] = {{}};
    const void* pdata[3] = {{ p0_cur.data(), p1_cur.data(), ps_cur.data() }};
    for (int k = 0; k < 3; ++k) {{
      ups[k].struct_size = static_cast<uint32_t>(sizeof(ups[k]));
      ups[k].param_id = k;
      ups[k].ndim = descs[k].ndim;
      ups[k].shape = descs[k].shape;
      ups[k].dtype = descs[k].dtype;
      ups[k].nbytes = descs[k].nbytes;
      ups[k].data = pdata[k];
      ups[k].data_on_device = 0;
    }}
    const auto u0 = std::chrono::steady_clock::now();
    CHECK_EQ(update_params(ctx_a, ups, 3, nullptr), GQC_MLIP_TRAIN_OK, "sgd update_params");
    const auto u1 = std::chrono::steady_clock::now();
    weight_refresh_ms = std::chrono::duration<double, std::milli>(u1 - u0).count();
    CHECK_EQ(weight_gen(ctx_a), static_cast<uint64_t>(step + 2), "weight_gen incremented");

    std::vector<Real> post_f(static_cast<std::size_t>(b1.n_atoms) * 3ULL, 0);
    const auto i0 = std::chrono::steady_clock::now();
    CHECK_EQ(eval_inf(ctx_a, &eb1, &post_inf_energies[step], post_f.data(), 0, nullptr),
             GQC_MLIP_TRAIN_OK, "post-sgd inference");
    const auto i1 = std::chrono::steady_clock::now();
    resumed_inf_ms = std::chrono::duration<double, std::milli>(i1 - i0).count();
    write_vec(out_dir + "/post" + std::to_string(step) + "_f.bin", post_f);
  }}

  // Also exercise changed dimensions (N2, E2) for both training and inference (captures + replays CUDA Graphs).
  double e_b2_1 = 0.0, e_b2_2 = 0.0, loss_b2_1 = 0.0, loss_b2_2 = 0.0;
  std::vector<Real> f_b2_1(static_cast<std::size_t>(b2.n_atoms) * 3ULL, 0);
  std::vector<Real> f_b2_2(static_cast<std::size_t>(b2.n_atoms) * 3ULL, 0);
  CHECK_EQ(eval_inf(ctx_a, &eb2, &e_b2_1, f_b2_1.data(), 0, nullptr), GQC_MLIP_TRAIN_OK, "inf b2 #1");
  CHECK_EQ(eval_inf(ctx_a, &eb2, &e_b2_2, f_b2_2.data(), 0, nullptr), GQC_MLIP_TRAIN_OK, "inf b2 #2");
  CHECK_TRUE(e_b2_1 == e_b2_2, "b2 repeated inference consistent");
  write_vec(out_dir + "/post_b2_f.bin", f_b2_2);

  gqc_mlip_train_step_config_t cfg2_ow = cfg2;
  cfg2_ow.grad_mode = GQC_MLIP_GRAD_OVERWRITE;
  gqc_mlip_train_step_output_t out_b2 = {{}};
  out_b2.struct_size = static_cast<uint32_t>(sizeof(out_b2));
  out_b2.out_loss = &loss_b2_1;
  out_b2.grad_ptrs = grad_ptrs;
  out_b2.n_grads = 3;
  CHECK_EQ(step_ef(ctx_a, &eb2, &cfg2_ow, &out_b2, nullptr), GQC_MLIP_TRAIN_OK, "train b2 #1");
  out_b2.out_loss = &loss_b2_2;
  CHECK_EQ(step_ef(ctx_a, &eb2, &cfg2_ow, &out_b2, nullptr), GQC_MLIP_TRAIN_OK, "train b2 #2");
  CHECK_TRUE(std::fabs(loss_b2_1 - loss_b2_2) <= 1e-6, "b2 repeated train step consistent");

  // 6. Verify ctx_b isolation (still gen=1 and exact initial E, F).
  double e_iso_b = 0.0;
  std::vector<Real> f_iso_b(static_cast<std::size_t>(b1.n_atoms) * 3ULL, 0);
  CHECK_EQ(weight_gen(ctx_b), 1ULL, "ctx_b gen unchanged");
  CHECK_EQ(eval_inf(ctx_b, &eb1, &e_iso_b, f_iso_b.data(), 0, nullptr), GQC_MLIP_TRAIN_OK, "ctx_b iso inf");
  CHECK_TRUE(e_iso_b == e_init_b, "ctx_b energy isolated");
  CHECK_TRUE(std::memcmp(f_iso_b.data(), f_init_b.data(), f_init_b.size() * sizeof(Real)) == 0,
             "ctx_b forces isolated");

  // 7. Verify atomic rejection on bad updates leaves ctx_a intact at gen=3.
  const uint64_t gen_before_bad = weight_gen(ctx_a);
  gqc_mlip_param_update_t bad_u = {{}};
  bad_u.struct_size = static_cast<uint32_t>(sizeof(bad_u));
  // 7a. Bad param ID
  bad_u.param_id = 999;
  CHECK_EQ(update_params(ctx_a, &bad_u, 1, nullptr), GQC_MLIP_TRAIN_ERR_BAD_PARAM_ID, "reject bad id");
  // 7b. Frozen parameter
  std::vector<Real> fb_data(descs[id_fb].numel, static_cast<Real>(1.0));
  bad_u.param_id = id_fb;
  bad_u.ndim = descs[id_fb].ndim;
  bad_u.shape = descs[id_fb].shape;
  bad_u.dtype = descs[id_fb].dtype;
  bad_u.nbytes = descs[id_fb].nbytes;
  bad_u.data = fb_data.data();
  CHECK_EQ(update_params(ctx_a, &bad_u, 1, nullptr), GQC_MLIP_TRAIN_ERR_FROZEN_PARAM, "reject frozen");
  // 7c. Wrong shape
  int64_t wrong_shape[2] = {{ 3, 15 }};
  bad_u.param_id = 0;
  bad_u.ndim = 2;
  bad_u.shape = wrong_shape;
  bad_u.dtype = descs[0].dtype;
  bad_u.nbytes = descs[0].nbytes;
  bad_u.data = p0_cur.data();
  CHECK_EQ(update_params(ctx_a, &bad_u, 1, nullptr), GQC_MLIP_TRAIN_ERR_SHAPE_MISMATCH, "reject shape");
  // 7d. Wrong dtype
  bad_u.shape = descs[0].shape;
  bad_u.dtype = {wrong_dtype_enum};
  CHECK_EQ(update_params(ctx_a, &bad_u, 1, nullptr), GQC_MLIP_TRAIN_ERR_DTYPE_MISMATCH, "reject dtype");
  // 7e. Wrong nbytes
  bad_u.dtype = descs[0].dtype;
  bad_u.nbytes = descs[0].nbytes - sizeof(Real);
  CHECK_EQ(update_params(ctx_a, &bad_u, 1, nullptr), GQC_MLIP_TRAIN_ERR_SIZE_MISMATCH, "reject nbytes");
  // 7f. Atomic batch rejection: entry 0 is valid shifted p_0, entry 1 has NaN in p_1 -> neither mutates!
  std::vector<Real> p0_poison_test = p0_cur;
  p0_poison_test[0] += static_cast<Real>(10.0);
  std::vector<Real> p1_nan = p1_cur;
  p1_nan[0] = std::numeric_limits<Real>::quiet_NaN();
  gqc_mlip_param_update_t atomic_bad[2] = {{}};
  atomic_bad[0].struct_size = static_cast<uint32_t>(sizeof(atomic_bad[0]));
  atomic_bad[0].param_id = 0;
  atomic_bad[0].ndim = descs[0].ndim;
  atomic_bad[0].shape = descs[0].shape;
  atomic_bad[0].dtype = descs[0].dtype;
  atomic_bad[0].nbytes = descs[0].nbytes;
  atomic_bad[0].data = p0_poison_test.data();
  atomic_bad[1].struct_size = static_cast<uint32_t>(sizeof(atomic_bad[1]));
  atomic_bad[1].param_id = 1;
  atomic_bad[1].ndim = descs[1].ndim;
  atomic_bad[1].shape = descs[1].shape;
  atomic_bad[1].dtype = descs[1].dtype;
  atomic_bad[1].nbytes = descs[1].nbytes;
  atomic_bad[1].data = p1_nan.data();
  CHECK_EQ(update_params(ctx_a, atomic_bad, 2, nullptr), GQC_MLIP_TRAIN_ERR_NON_FINITE, "reject atomic nan");
  CHECK_EQ(weight_gen(ctx_a), gen_before_bad, "weight_gen unchanged after all rejected updates");

  // Confirm p_0 was NOT partially modified and inference still matches post-SGD-2 bit-for-bit.
  std::vector<Real> p0_check(descs[0].numel);
  CHECK_EQ(get_param(ctx_a, 0, p0_check.data(), descs[0].nbytes, 0, nullptr), GQC_MLIP_TRAIN_OK, "re-get p0");
  CHECK_TRUE(std::memcmp(p0_check.data(), p0_cur.data(), descs[0].nbytes) == 0, "p0 untouched after atomic reject");
  double e_after_reject = 0.0;
  std::vector<Real> f_after_reject(static_cast<std::size_t>(b1.n_atoms) * 3ULL, 0);
  CHECK_EQ(eval_inf(ctx_a, &eb1, &e_after_reject, f_after_reject.data(), 0, nullptr),
           GQC_MLIP_TRAIN_OK, "inf after reject");
  CHECK_TRUE(e_after_reject == post_inf_energies[1], "energy unchanged after rejected updates");

  // 8. Export updated weights from ctx_a -> reload into fresh ctx_c, and clone ctx_a -> ctx_d.
  uint64_t snap_bytes = 0;
  std::vector<uint8_t> snap(caps->weight_snapshot_bytes);
  CHECK_EQ(export_wbuf(ctx_a, snap.data(), snap.size(), &snap_bytes), GQC_MLIP_TRAIN_OK, "export_wbuf");
  CHECK_EQ(snap_bytes, caps->weight_snapshot_bytes, "snap_bytes");

  gqc_mlip_train_handle_t ctx_c = nullptr;
  CHECK_EQ(create_fn(nullptr, &ctx_c), GQC_MLIP_TRAIN_OK, "create ctx_c");
  // Corrupt buffer must be rejected without modifying ctx_c.
  std::vector<uint8_t> corrupt_snap = snap;
  corrupt_snap.back() ^= 0xFFu;
  CHECK_EQ(load_wbuf(ctx_c, corrupt_snap.data(), corrupt_snap.size(), nullptr),
           GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "reject corrupt snapshot");
  CHECK_EQ(weight_gen(ctx_c), 1ULL, "ctx_c gen unchanged after corrupt load");

  CHECK_EQ(load_wbuf(ctx_c, snap.data(), snap.size(), nullptr), GQC_MLIP_TRAIN_OK, "load valid snapshot");
  CHECK_EQ(weight_gen(ctx_c), 2ULL, "ctx_c gen incremented after load");

  double e_c = 0.0;
  std::vector<Real> f_c(static_cast<std::size_t>(b1.n_atoms) * 3ULL, 0);
  CHECK_EQ(eval_inf(ctx_c, &eb1, &e_c, f_c.data(), 0, nullptr), GQC_MLIP_TRAIN_OK, "inf ctx_c");
  CHECK_TRUE(e_c == post_inf_energies[1], "reloaded ctx_c energy matches ctx_a bit-for-bit");
  CHECK_TRUE(std::memcmp(f_c.data(), f_after_reject.data(), f_c.size() * sizeof(Real)) == 0,
             "reloaded ctx_c forces match ctx_a bit-for-bit");

  gqc_mlip_train_handle_t ctx_d = nullptr;
  CHECK_EQ(clone_fn(ctx_a, &ctx_d), GQC_MLIP_TRAIN_OK, "clone ctx_a -> ctx_d");
  CHECK_EQ(weight_gen(ctx_d), weight_gen(ctx_a), "cloned gen matches");
  double e_d = 0.0;
  std::vector<Real> f_d(static_cast<std::size_t>(b1.n_atoms) * 3ULL, 0);
  CHECK_EQ(eval_inf(ctx_d, &eb1, &e_d, f_d.data(), 0, nullptr), GQC_MLIP_TRAIN_OK, "inf ctx_d");
  CHECK_TRUE(e_d == post_inf_energies[1], "cloned ctx_d energy matches bit-for-bit");

  gqc_mlip_train_stats_t stats_a = {{}};
  CHECK_EQ(get_stats(ctx_a, &stats_a), GQC_MLIP_TRAIN_OK, "get_stats ctx_a");

  // Write JSON summary for Python parity checks.
  std::ofstream jfs(out_dir + "/summary.json");
  jfs.precision(17);
  jfs << "{{\\n"
      << "  \\"e_init\\": " << e_init_a << ",\\n"
      << "  \\"step0_loss\\": " << step_losses[0] << ",\\n"
      << "  \\"step0_energy\\": " << step_energies[0] << ",\\n"
      << "  \\"post0_energy\\": " << post_inf_energies[0] << ",\\n"
      << "  \\"step1_loss\\": " << step_losses[1] << ",\\n"
      << "  \\"step1_energy\\": " << step_energies[1] << ",\\n"
      << "  \\"post1_energy\\": " << post_inf_energies[1] << ",\\n"
      << "  \\"post_b2_energy\\": " << e_b2_2 << ",\\n"
      << "  \\"loss_b2\\": " << loss_b2_2 << ",\\n"
      << "  \\"train_step_ms\\": " << train_step_ms << ",\\n"
      << "  \\"weight_refresh_ms\\": " << weight_refresh_ms << ",\\n"
      << "  \\"resumed_inf_ms\\": " << resumed_inf_ms << ",\\n"
      << "  \\"weight_generation\\": " << stats_a.weight_generation << ",\\n"
      << "  \\"rejected_updates\\": " << stats_a.rejected_updates << ",\\n"
      << "  \\"cuda_graph_captures\\": " << stats_a.cuda_graph_captures << ",\\n"
      << "  \\"cuda_graph_replays\\": " << stats_a.cuda_graph_replays << "\\n"
      << "}}\\n";
  write_vec(out_dir + "/init_f.bin", f_init_a);

  destroy_fn(ctx_d);
  destroy_fn(ctx_c);
  destroy_fn(ctx_b);
  destroy_fn(ctx_a);
  dlclose(dl);
  return 0;
}}
"""


def _compute_reference_trajectory(
    fix: dict[str, Any],
    b1: dict[str, Any],
    b2: dict[str, Any],
    *,
    dtype: str,
    lr: float,
    seed: int = 80,
) -> dict[str, Any]:
    """Compute exact TensorIR interpreter reference for initial, accumulated, and 2 SGD steps."""
    ref_cache: dict[tuple[int, int], tuple[Any, Any]] = {}

    def _get_refs(n_a: int, n_e: int) -> tuple[Any, Any]:
        key = (n_a, n_e)
        if key not in ref_cache:
            f_sz = _build_extended_mlip_fixture(
                n_t=n_a, e_t=n_e, dtype=dtype, seed=seed
            )
            inf_r = build_edge_inference_program(
                f_sz["energy_node"],
                trainable_param_names=f_sz["trainable_param_names"],
                dst_idx_node=f_sz["dst_idx_node"],
                src_idx_node=f_sz["src_idx_node"],
                f_ref_node=f_sz["f_ref_node"],
                weight_feeds=f_sz["weight_feeds"],
                dynamic_axes=f_sz["dynamic_axes"],
                symbol_order=f_sz["symbol_order"],
                index_target_symbols=f_sz["index_target_symbols"],
                fold_static_weights=False,
            )
            trn_r, _ = build_edge_training_program(
                f_sz["energy_node"],
                trainable_param_names=f_sz["trainable_param_names"],
                dst_idx_node=f_sz["dst_idx_node"],
                src_idx_node=f_sz["src_idx_node"],
                e_ref_node=f_sz["e_ref_node"],
                f_ref_node=f_sz["f_ref_node"],
                inv_n_node=f_sz["inv_n_node"],
                w_e_node=f_sz["w_e_node"],
                w_f_node=f_sz["w_f_node"],
                weight_feeds=f_sz["weight_feeds"],
                dynamic_axes=f_sz["dynamic_axes"],
                symbol_order=f_sz["symbol_order"],
                index_target_symbols=f_sz["index_target_symbols"],
                fold_static_weights=False,
            )
            ref_cache[key] = (inf_r, trn_r)
        return ref_cache[key]

    def _run_inf(
        params: dict[str, np.ndarray], batch: dict[str, Any]
    ) -> dict[str, np.ndarray]:
        inf_ref, _ = _get_refs(int(batch["n_atoms"]), int(batch["n_edges"]))
        feeds = {
            **inf_ref.weight_feeds,
            **params,
            "edge_vec": batch["edge_vec"],
            "dst_idx": batch["dst_idx"],
            "src_idx": batch["src_idx"],
        }
        return execute(inf_ref.program, feeds).outputs

    def _run_trn(
        params: dict[str, np.ndarray], batch: dict[str, Any]
    ) -> dict[str, np.ndarray]:
        _, trn_ref = _get_refs(int(batch["n_atoms"]), int(batch["n_edges"]))
        feeds = {
            **trn_ref.weight_feeds,
            **params,
            "edge_vec": batch["edge_vec"],
            "dst_idx": batch["dst_idx"],
            "src_idx": batch["src_idx"],
            "e_ref": batch["e_ref"],
            "f_ref": batch["f_ref"],
            "inv_n": batch["inv_n"],
            "w_e": batch["w_e"],
            "w_f": batch["w_f"],
        }
        return execute(trn_ref.program, feeds).outputs

    np_dt = np.dtype(dtype)
    params = {
        k: np.array(v, dtype=np_dt, copy=True)
        for k, v in fix["initial_param_values"].items()
    }
    init_out = _run_inf(params, b1)
    acc1 = _run_trn(params, b1)
    acc2 = _run_trn(params, b2)
    acc_grads = {k: acc1[f"g_{k}"] + acc2[f"g_{k}"] for k in ("p_0", "p_1", "p_shared")}

    steps: list[dict[str, Any]] = []
    for _ in range(2):
        tout = _run_trn(params, b1)
        for k in ("p_0", "p_1", "p_shared"):
            params[k] = (params[k] - np_dt.type(lr) * tout[f"g_{k}"]).astype(np_dt)
        pout = _run_inf(params, b1)
        steps.append({"trn": tout, "post_inf": pout})

    post_b2_inf = _run_inf(params, b2)
    post_b2_trn = _run_trn(params, b2)
    return {
        "init_inf": init_out,
        "acc_grads": acc_grads,
        "steps": steps,
        "post_b2_inf": post_b2_inf,
        "post_b2_trn": post_b2_trn,
    }


def _compile_standalone_cpp_driver(
    driver_src: str, out_dir: Path, header_dir: Path
) -> Path:
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("No C++17 compiler (g++/clang++) available")
    assert cxx is not None
    cpp_path = out_dir / "active_learning_driver.cpp"
    exe_path = out_dir / "active_learning_driver"
    cpp_path.write_text(driver_src, encoding="utf-8")
    proc = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            f"-I{header_dir}",
            str(cpp_path),
            "-o",
            str(exe_path),
            "-ldl",
            "-lm",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Standalone C++17 driver compilation failed:\n{proc.stderr or proc.stdout}"
    )
    return exe_path


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_native_cpu_training_abi_standalone_cpp17_driver(
    tmp_path: Path, dtype: str
) -> None:
    """Standalone C++17 CPU active-learning driver validates full issue #80 contract."""
    fix = _build_extended_mlip_fixture(n_t=5, e_t=8, dtype=dtype, seed=80)
    precision_mode = "fp64" if dtype == "float64" else "fp32"
    art_dir = tmp_path / f"cpu_{dtype}"

    artifact = export_native_mlip_training_artifact(
        fix["energy_node"],
        trainable_param_names=fix["trainable_param_names"],
        initial_param_values=fix["initial_param_values"],
        dst_idx_node=fix["dst_idx_node"],
        src_idx_node=fix["src_idx_node"],
        e_ref_node=fix["e_ref_node"],
        f_ref_node=fix["f_ref_node"],
        inv_n_node=fix["inv_n_node"],
        w_e_node=fix["w_e_node"],
        w_f_node=fix["w_f_node"],
        out_dir=art_dir,
        model_id=f"mlip_al_{dtype}",
        backend="cpu",
        architecture="extended_edge_mlp",
        weight_feeds=fix["weight_feeds"],
        dynamic_axes=fix["dynamic_axes"],
        symbol_order=fix["symbol_order"],
        index_target_symbols=fix["index_target_symbols"],
        precision_mode=precision_mode,
        fold_static_weights=True,
    )

    assert artifact.so_path.is_file()
    assert artifact.weights_path.is_file()
    assert artifact.manifest_path.is_file()
    assert artifact.header_path.is_file()

    # Verify trainable params stayed dynamic while frozen branches folded cleanly (#79).
    trn_plan = artifact.manifest["training_plan"]
    for p_name in ("p_0", "p_1", "p_shared"):
        assert p_name in trn_plan["dynamic_inputs"]
        assert p_name not in trn_plan["packed_frozen_weights"]
    assert any(w.startswith("w_folded_") for w in trn_plan["packed_frozen_weights"])

    # Verify ZERO libpython / libtorch linkage in exported .so.
    _assert_zero_python_or_torch_deps(artifact.so_path)

    # Prepare two batches with distinct (N, E) shapes.
    b1 = _make_sample_batch(5, 8, dtype=dtype, seed=101)
    b2 = _make_sample_batch(7, 13, dtype=dtype, seed=202)
    lr = 0.05
    b1_path = art_dir / "batch1.bin"
    b2_path = art_dir / "batch2.bin"
    _write_batch_bin(b1_path, b1)
    _write_batch_bin(b2_path, b2)

    driver_exe = _compile_standalone_cpp_driver(
        _standalone_cpp17_driver_source(is_fp64=(dtype == "float64")),
        art_dir,
        art_dir,
    )
    _assert_zero_python_or_torch_deps(driver_exe)

    run_out = art_dir / "driver_out"
    run_out.mkdir(exist_ok=True)
    proc = subprocess.run(
        [
            str(driver_exe),
            str(artifact.so_path),
            str(b1_path),
            str(b2_path),
            str(run_out),
            "1",  # GQC_MLIP_TRAIN_BACKEND_CPU
            str(lr),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Standalone CPU driver failed (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    summary = json.loads((run_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["weight_generation"] == 3
    assert summary["rejected_updates"] == 6

    # Compare every single output against fresh TensorIR interpreter references!
    ref = _compute_reference_trajectory(fix, b1, b2, dtype=dtype, lr=lr)
    np_dt = np.dtype(dtype)
    rtol = 1e-11 if dtype == "float64" else 1e-5
    atol = 1e-11 if dtype == "float64" else 1e-5

    def _read_arr(name: str, shape: tuple[int, ...]) -> np.ndarray:
        return np.fromfile(run_out / name, dtype=np_dt).reshape(shape)

    np.testing.assert_allclose(
        summary["e_init"], float(ref["init_inf"]["energy"]), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        _read_arr("init_f.bin", (5, 3)), ref["init_inf"]["forces"], rtol=rtol, atol=atol
    )

    # Check OVERWRITE + ACCUMULATE summed gradients across (5, 8) + (7, 13).
    np.testing.assert_allclose(
        _read_arr("acc_g0.bin", (3, 16)), ref["acc_grads"]["p_0"], rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        _read_arr("acc_g1.bin", (16, 1)), ref["acc_grads"]["p_1"], rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        _read_arr("acc_gs.bin", (3,)),
        ref["acc_grads"]["p_shared"],
        rtol=rtol,
        atol=atol,
    )

    # Check both SGD steps (loss, energy, assembled forces, all parameter grads, post-step resumed inference).
    for s in range(2):
        r_trn = ref["steps"][s]["trn"]
        r_post = ref["steps"][s]["post_inf"]
        np.testing.assert_allclose(
            summary[f"step{s}_loss"], float(r_trn["loss"]), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            summary[f"step{s}_energy"], float(r_trn["energy"]), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            _read_arr(f"step{s}_f.bin", (5, 3)), r_trn["forces"], rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            _read_arr(f"step{s}_g0.bin", (3, 16)), r_trn["g_p_0"], rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            _read_arr(f"step{s}_g1.bin", (16, 1)), r_trn["g_p_1"], rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            _read_arr(f"step{s}_gs.bin", (3,)),
            r_trn["g_p_shared"],
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            summary[f"post{s}_energy"], float(r_post["energy"]), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            _read_arr(f"post{s}_f.bin", (5, 3)), r_post["forces"], rtol=rtol, atol=atol
        )

    # Check changed dimensions (N2=7, E2=13) post-SGD inference and training loss.
    np.testing.assert_allclose(
        summary["post_b2_energy"],
        float(ref["post_b2_inf"]["energy"]),
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        _read_arr("post_b2_f.bin", (7, 3)),
        ref["post_b2_inf"]["forces"],
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        summary["loss_b2"], float(ref["post_b2_trn"]["loss"]), rtol=rtol, atol=atol
    )


# ---------------------------------------------------------------------------
# Optional Directional Hessian Loss & Gradient Accumulation Test (CPU)
# ---------------------------------------------------------------------------


class _EdgeBatchC(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("n_atoms", ctypes.c_int32),
        ("n_edges", ctypes.c_int32),
        ("edge_vec", ctypes.c_void_p),
        ("dst_idx", ctypes.c_void_p),
        ("src_idx", ctypes.c_void_p),
        ("dst_type", ctypes.c_void_p),
        ("inputs_on_device", ctypes.c_int32),
        ("float_dtype", ctypes.c_int32),
    ]


class _DirectionalHessianC(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("n_directions", ctypes.c_int32),
        ("edge_tangents", ctypes.c_void_p),
        ("hvp_ref", ctypes.c_void_p),
        ("w_h", ctypes.c_double),
        ("inputs_on_device", ctypes.c_int32),
    ]


class _StepConfigC(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("e_ref", ctypes.c_double),
        ("f_ref", ctypes.c_void_p),
        ("w_e", ctypes.c_double),
        ("w_f", ctypes.c_double),
        ("inv_n", ctypes.c_double),
        ("grad_mode", ctypes.c_int32),
        ("buffers_on_device", ctypes.c_int32),
        ("directional_hessian", ctypes.POINTER(_DirectionalHessianC)),
    ]


class _StepOutputC(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("out_loss", ctypes.POINTER(ctypes.c_double)),
        ("out_energy", ctypes.POINTER(ctypes.c_double)),
        ("out_forces", ctypes.c_void_p),
        ("grad_param_ids", ctypes.c_void_p),
        ("grad_ptrs", ctypes.POINTER(ctypes.c_void_p)),
        ("n_grads", ctypes.c_int32),
    ]


class _CapabilitiesC(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("backend", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("float_dtype", ctypes.c_int32),
        ("n_params", ctypes.c_int32),
        ("n_trainable_params", ctypes.c_int32),
        ("n_frozen_params", ctypes.c_int32),
        ("has_dst_type", ctypes.c_int32),
        ("has_directional_hessian", ctypes.c_int32),
        ("model_id", ctypes.c_char_p),
        ("architecture", ctypes.c_char_p),
        ("precision_mode", ctypes.c_char_p),
        ("initial_weights_bytes", ctypes.c_uint64),
        ("initial_weights_sha256", ctypes.c_char_p),
        ("weight_snapshot_bytes", ctypes.c_uint64),
        ("required_scratch_bytes", ctypes.c_uint64),
    ]


def test_native_cpu_training_abi_directional_hessian_accumulation(
    tmp_path: Path,
) -> None:
    """Optional matrix-free directional Hessian hook matches exact AD & central FD without dense H."""
    dtype = "float64"
    fix = _build_extended_mlip_fixture(n_t=4, e_t=6, dtype=dtype, seed=81)

    # Confirm the directional Hessian TensorIR program never materializes a dense (3N, 3N) tensor.
    dh_traced, dh_gmap = build_edge_directional_hessian_training_program(
        fix["energy_node"],
        trainable_param_names=fix["trainable_param_names"],
        dst_idx_node=fix["dst_idx_node"],
        src_idx_node=fix["src_idx_node"],
        f_ref_node=fix["f_ref_node"],
        inv_n_node=fix["inv_n_node"],
        weight_feeds=fix["weight_feeds"],
        dynamic_axes=fix["dynamic_axes"],
        symbol_order=fix["symbol_order"],
        index_target_symbols=fix["index_target_symbols"],
        fold_static_weights=True,
    )
    assert set(dh_gmap) == {"p_0", "p_1", "p_shared"}
    for nd in dh_traced.program.live_nodes:
        # No (N, 3, N, 3) or (3N, 3N) dense Hessian intermediate anywhere in the IR!
        assert len(nd.spec.shape) <= 3

    art_dir = tmp_path / "cpu_dh"
    artifact = export_native_mlip_training_artifact(
        fix["energy_node"],
        trainable_param_names=fix["trainable_param_names"],
        initial_param_values=fix["initial_param_values"],
        dst_idx_node=fix["dst_idx_node"],
        src_idx_node=fix["src_idx_node"],
        e_ref_node=fix["e_ref_node"],
        f_ref_node=fix["f_ref_node"],
        inv_n_node=fix["inv_n_node"],
        w_e_node=fix["w_e_node"],
        w_f_node=fix["w_f_node"],
        out_dir=art_dir,
        model_id="mlip_dh_fp64",
        backend="cpu",
        weight_feeds=fix["weight_feeds"],
        dynamic_axes=fix["dynamic_axes"],
        symbol_order=fix["symbol_order"],
        index_target_symbols=fix["index_target_symbols"],
        precision_mode="fp64",
        enable_directional_hessian=True,
    )
    assert artifact.manifest["directional_hessian"] is True

    lib = ctypes.CDLL(str(artifact.so_path))
    lib.gqc_mlip_train_get_capabilities.restype = ctypes.POINTER(_CapabilitiesC)
    lib.gqc_mlip_train_create.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.gqc_mlip_train_create.restype = ctypes.c_int32
    lib.gqc_mlip_train_destroy.argtypes = [ctypes.c_void_p]
    lib.gqc_mlip_train_step_ef.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EdgeBatchC),
        ctypes.POINTER(_StepConfigC),
        ctypes.POINTER(_StepOutputC),
        ctypes.c_void_p,
    ]
    lib.gqc_mlip_train_step_ef.restype = ctypes.c_int32

    caps = lib.gqc_mlip_train_get_capabilities().contents
    assert (caps.flags & (1 << 6)) != 0  # GQC_MLIP_TRAIN_CAP_DIRECTIONAL_HESSIAN
    assert caps.has_directional_hessian == 1

    handle = ctypes.c_void_p()
    assert lib.gqc_mlip_train_create(None, ctypes.byref(handle)) == 0
    try:
        n_a, n_e, k_dirs = 6, 10, 2
        batch = _make_sample_batch(n_a, n_e, dtype=dtype, seed=303)
        rng = np.random.default_rng(404)
        edge_tangents = np.ascontiguousarray(
            rng.normal(scale=0.5, size=(k_dirs, n_e, 3)), dtype=np.float64
        )
        hvp_ref = np.ascontiguousarray(
            rng.normal(scale=0.3, size=(k_dirs, n_a, 3)), dtype=np.float64
        )
        w_h = 1.75

        eb = _EdgeBatchC(
            ctypes.sizeof(_EdgeBatchC),
            n_a,
            n_e,
            batch["edge_vec"].ctypes.data,
            batch["dst_idx"].ctypes.data,
            batch["src_idx"].ctypes.data,
            None,
            0,
            2,  # FP64
        )
        dh_cfg = _DirectionalHessianC(
            ctypes.sizeof(_DirectionalHessianC),
            k_dirs,
            edge_tangents.ctypes.data,
            hvp_ref.ctypes.data,
            w_h,
            0,
        )
        cfg = _StepConfigC(
            ctypes.sizeof(_StepConfigC),
            float(batch["e_ref"]),
            batch["f_ref"].ctypes.data,
            float(batch["w_e"]),
            float(batch["w_f"]),
            float(batch["inv_n"]),
            0,  # OVERWRITE
            0,
            ctypes.pointer(dh_cfg),
        )
        g0 = np.zeros((3, 16), dtype=np.float64)
        g1 = np.zeros((16, 1), dtype=np.float64)
        gs = np.zeros((3,), dtype=np.float64)
        f_out = np.zeros((n_a, 3), dtype=np.float64)
        loss_c = ctypes.c_double(0.0)
        energy_c = ctypes.c_double(0.0)
        g_ptrs = (ctypes.c_void_p * 3)(g0.ctypes.data, g1.ctypes.data, gs.ctypes.data)
        out_c = _StepOutputC(
            ctypes.sizeof(_StepOutputC),
            ctypes.pointer(loss_c),
            ctypes.pointer(energy_c),
            f_out.ctypes.data,
            None,
            g_ptrs,
            3,
        )
        rc = lib.gqc_mlip_train_step_ef(
            handle, ctypes.byref(eb), ctypes.byref(cfg), ctypes.byref(out_c), None
        )
        assert rc == 0

        # Independent TensorIR reference traced at the dynamic test size (n_a=6, n_e=10).
        fix_eval = _build_extended_mlip_fixture(n_t=n_a, e_t=n_e, dtype=dtype, seed=81)
        trn_ref, _ = build_edge_training_program(
            fix_eval["energy_node"],
            trainable_param_names=fix_eval["trainable_param_names"],
            dst_idx_node=fix_eval["dst_idx_node"],
            src_idx_node=fix_eval["src_idx_node"],
            e_ref_node=fix_eval["e_ref_node"],
            f_ref_node=fix_eval["f_ref_node"],
            inv_n_node=fix_eval["inv_n_node"],
            w_e_node=fix_eval["w_e_node"],
            w_f_node=fix_eval["w_f_node"],
            weight_feeds=fix_eval["weight_feeds"],
            dynamic_axes=fix_eval["dynamic_axes"],
            symbol_order=fix_eval["symbol_order"],
            index_target_symbols=fix_eval["index_target_symbols"],
            fold_static_weights=False,
        )
        dh_ref, _ = build_edge_directional_hessian_training_program(
            fix_eval["energy_node"],
            trainable_param_names=fix_eval["trainable_param_names"],
            dst_idx_node=fix_eval["dst_idx_node"],
            src_idx_node=fix_eval["src_idx_node"],
            f_ref_node=fix_eval["f_ref_node"],
            inv_n_node=fix_eval["inv_n_node"],
            weight_feeds=fix_eval["weight_feeds"],
            dynamic_axes=fix_eval["dynamic_axes"],
            symbol_order=fix_eval["symbol_order"],
            index_target_symbols=fix_eval["index_target_symbols"],
            fold_static_weights=False,
        )
        params = fix["initial_param_values"]
        ef_out = execute(
            trn_ref.program,
            {
                **trn_ref.weight_feeds,
                **params,
                "edge_vec": batch["edge_vec"],
                "dst_idx": batch["dst_idx"],
                "src_idx": batch["src_idx"],
                "e_ref": batch["e_ref"],
                "f_ref": batch["f_ref"],
                "inv_n": batch["inv_n"],
                "w_e": batch["w_e"],
                "w_f": batch["w_f"],
            },
        ).outputs
        ref_loss = float(ef_out["loss"])
        ref_grads = {
            k: np.array(ef_out[f"g_{k}"], copy=True) for k in ("p_0", "p_1", "p_shared")
        }
        for k_idx in range(k_dirs):
            dh_out = execute(
                dh_ref.program,
                {
                    **dh_ref.weight_feeds,
                    **params,
                    "edge_vec": batch["edge_vec"],
                    "d_edge_vec": edge_tangents[k_idx],
                    "dst_idx": batch["dst_idx"],
                    "src_idx": batch["src_idx"],
                    "hvp_ref": hvp_ref[k_idx],
                    "inv_n": batch["inv_n"],
                    "w_h": np.array(w_h / k_dirs, dtype=np.float64),
                },
            ).outputs
            ref_loss += float(dh_out["loss_h"])
            for k in ("p_0", "p_1", "p_shared"):
                ref_grads[k] += dh_out[f"g_h_{k}"]

        np.testing.assert_allclose(loss_c.value, ref_loss, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(g0, ref_grads["p_0"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(g1, ref_grads["p_1"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(gs, ref_grads["p_shared"], rtol=1e-11, atol=1e-11)

        # Independent finite-difference check on p_shared[0] proving exact 2nd-order gradient!
        eps = 1e-6
        losses_pm: list[float] = []
        for sign in (+1.0, -1.0):
            p_pert = {k: np.array(v, copy=True) for k, v in params.items()}
            p_pert["p_shared"][0] += sign * eps
            l_tot = float(
                execute(
                    trn_ref.program,
                    {
                        **trn_ref.weight_feeds,
                        **p_pert,
                        "edge_vec": batch["edge_vec"],
                        "dst_idx": batch["dst_idx"],
                        "src_idx": batch["src_idx"],
                        "e_ref": batch["e_ref"],
                        "f_ref": batch["f_ref"],
                        "inv_n": batch["inv_n"],
                        "w_e": batch["w_e"],
                        "w_f": batch["w_f"],
                    },
                ).outputs["loss"]
            )
            for k_idx in range(k_dirs):
                l_tot += float(
                    execute(
                        dh_ref.program,
                        {
                            **dh_ref.weight_feeds,
                            **p_pert,
                            "edge_vec": batch["edge_vec"],
                            "d_edge_vec": edge_tangents[k_idx],
                            "dst_idx": batch["dst_idx"],
                            "src_idx": batch["src_idx"],
                            "hvp_ref": hvp_ref[k_idx],
                            "inv_n": batch["inv_n"],
                            "w_h": np.array(w_h / k_dirs, dtype=np.float64),
                        },
                    ).outputs["loss_h"]
                )
            losses_pm.append(l_tot)
        fd_gs0 = (losses_pm[0] - losses_pm[1]) / (2.0 * eps)
        np.testing.assert_allclose(gs[0], fd_gs0, rtol=1e-6, atol=1e-6)
    finally:
        lib.gqc_mlip_train_destroy(handle)


class _ParamUpdateC(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("param_id", ctypes.c_int32),
        ("ndim", ctypes.c_int32),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("dtype", ctypes.c_int32),
        ("nbytes", ctypes.c_uint64),
        ("data", ctypes.c_void_p),
        ("data_on_device", ctypes.c_int32),
    ]


class _StatsC(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("weight_generation", ctypes.c_uint64),
        ("inference_calls", ctypes.c_uint64),
        ("train_step_calls", ctypes.c_uint64),
        ("weight_updates", ctypes.c_uint64),
        ("rejected_updates", ctypes.c_uint64),
        ("cuda_graph_captures", ctypes.c_uint64),
        ("cuda_graph_replays", ctypes.c_uint64),
    ]


def test_cuda_trainable_silu_residual_mlp_not_packed_into_mlp_wt_arena() -> None:
    """Trainable SiLU residual-MLP weights must NEVER be packed into load-time mlp_wt_arena."""
    from generative_compiler.mlip._graph_builders import (
        build_edge_energy_and_grad_program,
    )

    n_t, d_in, h_width, n_layers = 16, 128, 128, 3

    def _trace(trainable: bool) -> TracedMlipProgram:
        rng = np.random.default_rng(17)
        tr = ArrayApiTracer(weight_min_elements=1)
        x = tr.register_input("x", (n_t, d_in), dtype="float32", differentiable=True)
        param_names: list[str] = []

        def _param(name: str, arr: np.ndarray) -> SymbolicArray:
            if trainable:
                param_names.append(name)
                return tr.register_input(
                    name, arr.shape, dtype="float32", differentiable=True
                )
            return tr.asarray(arr, dtype="float32")

        with tr.activate():
            h = x
            for l_idx in range(n_layers):
                k_in = d_in if l_idx == 0 else h_width
                w_np = (
                    rng.normal(size=(k_in, h_width)) * (0.5 / np.sqrt(k_in))
                ).astype(np.float32)
                b_np = (rng.normal(size=(h_width,)) * 0.05).astype(np.float32)
                z = tr.add(
                    tr.matmul(h, _param(f"w_{l_idx}", w_np)),
                    _param(f"b_{l_idx}", b_np),
                )
                sig = tr.divide(1.0, tr.add(1.0, tr.exp(tr.multiply(z, -1.0))))
                y = tr.multiply(z, sig)
                h = tr.add(h, y) if l_idx > 0 else y
            w_out = (rng.normal(size=(h_width, 1)) * (0.5 / np.sqrt(h_width))).astype(
                np.float32
            )
            b_out = np.array([0.125], dtype=np.float32)
            e_atom = tr.astype(
                tr.reshape(
                    tr.add(
                        tr.matmul(h, _param("w_out", w_out)),
                        _param("b_out", b_out),
                    ),
                    (n_t,),
                ),
                "float64",
            )
            e_tot = tr.sum(e_atom, axis=0)
        return build_edge_energy_and_grad_program(
            e_tot,
            atom_energy_node=e_atom,
            edge_vec_name="x",
            weight_feeds=tr.weights,
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
        )

    # 1. Control: frozen weights SHOULD trigger fused_fp32_mlp and pack mlp_wt_arena.
    frozen_traced = _trace(trainable=False)
    frozen_bundle = compile_dynamic_program(
        frozen_traced.program,
        backend="cuda",
        dynamic_axes=frozen_traced.dynamic_axes,
        symbol_order=frozen_traced.symbol_order,
        weight_feeds=frozen_traced.weight_feeds,
        gemm_precision="fp32",
        target="sm_89",
    )
    assert isinstance(frozen_bundle, CudaResidentDynamicBundle)
    assert frozen_bundle.manifest["fused_fp32_mlp"] is True
    assert frozen_bundle.manifest["workspace_layout"]["persistent"]["mlp_wt_bytes"] > 0

    # 2. Trainable weights MUST NOT be packed into load-time mlp_wt_arena!
    train_traced = _trace(trainable=True)
    train_bundle = compile_dynamic_program(
        train_traced.program,
        backend="cuda",
        dynamic_axes=train_traced.dynamic_axes,
        symbol_order=train_traced.symbol_order,
        weight_feeds=train_traced.weight_feeds,
        gemm_precision="fp32",
        target="sm_89",
    )
    assert isinstance(train_bundle, CudaResidentDynamicBundle)
    assert train_bundle.manifest["fused_fp32_mlp"] is False
    assert train_bundle.manifest["workspace_layout"]["persistent"]["mlp_wt_bytes"] == 0
    assert "kMlpWtArenaBytes = 0ULL;" in train_bundle.cuda_source
    load_fn = train_bundle.cuda_source.split("static int gqc_cuda_load_weights(", 1)[
        1
    ].split("ctx->weights_loaded = true;", 1)[0]
    assert "mlp_wt_arena" not in load_fn
    assert "fused_mlp" not in load_fn


def test_native_cpu_training_abi_edge_cases_and_custom_names(tmp_path: Path) -> None:
    """Cover custom IR input names, ABI struct_size checks, MTW1 hardening, and edge cases."""
    n_t, e_t = 4, 6
    dtype = "float32"
    tr = ArrayApiTracer()
    ev = tr.register_input("evec", (e_t, 3), dtype=dtype, differentiable=True)
    dst_idx = tr.register_input("i_dst", (e_t,), dtype="int64")
    src_idx = tr.register_input("i_src", (e_t,), dtype="int64")
    e_ref = tr.register_input("target_e", (), dtype=dtype)
    f_ref = tr.register_input("target_f", (n_t, 3), dtype=dtype)
    inv_n = tr.register_input("inv_nat", (), dtype=dtype)
    w_e = tr.register_input("we", (), dtype=dtype)
    w_f = tr.register_input("wf", (), dtype=dtype)
    w_param = tr.register_input("w_scale", (3,), dtype=dtype, differentiable=True)

    with tr.activate():
        energy = tr.sum(ev * w_param) + tr.sum((ev * ev) * (w_param * w_param))

    init_vals = {"w_scale": np.array([0.5, -0.25, 0.75], dtype=np.float32)}

    # Validate exporter rejects non-int64 index nodes and unsupported symbol_order entries.
    bad_dst_f32 = tr.register_input("bad_dst", (e_t,), dtype="float32")
    with pytest.raises(ValueError, match="int64"):
        export_native_mlip_training_artifact(
            energy,
            trainable_param_names=("w_scale",),
            initial_param_values=init_vals,
            dst_idx_node=bad_dst_f32,
            src_idx_node=src_idx,
            e_ref_node=e_ref,
            f_ref_node=f_ref,
            inv_n_node=inv_n,
            w_e_node=w_e,
            w_f_node=w_f,
            out_dir=tmp_path / "bad_dtype",
            model_id="bad_dtype",
            edge_vec_name="evec",
            dynamic_axes={
                "evec": {0: "E"},
                "bad_dst": {0: "E"},
                "i_src": {0: "E"},
                "target_f": {0: "N"},
            },
            symbol_order=("N", "E"),
            index_target_symbols={"bad_dst": "N", "i_src": "N"},
        )
    with pytest.raises(ValueError, match="symbol_order"):
        export_native_mlip_training_artifact(
            energy,
            trainable_param_names=("w_scale",),
            initial_param_values=init_vals,
            dst_idx_node=dst_idx,
            src_idx_node=src_idx,
            e_ref_node=e_ref,
            f_ref_node=f_ref,
            inv_n_node=inv_n,
            w_e_node=w_e,
            w_f_node=w_f,
            out_dir=tmp_path / "bad_sym",
            model_id="bad_sym",
            edge_vec_name="evec",
            dynamic_axes={
                "evec": {0: "E"},
                "i_dst": {0: "E"},
                "i_src": {0: "E"},
                "target_f": {0: "N"},
            },
            symbol_order=("N", "E", "M"),
            index_target_symbols={"i_dst": "N", "i_src": "N"},
        )

    art_dir = tmp_path / "custom_names_dh"
    artifact = export_native_mlip_training_artifact(
        energy,
        trainable_param_names=("w_scale",),
        initial_param_values=init_vals,
        dst_idx_node=dst_idx,
        src_idx_node=src_idx,
        e_ref_node=e_ref,
        f_ref_node=f_ref,
        inv_n_node=inv_n,
        w_e_node=w_e,
        w_f_node=w_f,
        out_dir=art_dir,
        model_id="custom_io_dh",
        backend="cpu",
        edge_vec_name="evec",
        dynamic_axes={
            "evec": {0: "E"},
            "i_dst": {0: "E"},
            "i_src": {0: "E"},
            "target_f": {0: "N"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"i_dst": "N", "i_src": "N"},
        enable_directional_hessian=True,
    )

    # Also export a non-DH artifact to verify trailing dh_blob rejection in GQC_MTW1.
    art_nodh_dir = tmp_path / "custom_names_nodh"
    artifact_nodh = export_native_mlip_training_artifact(
        energy,
        trainable_param_names=("w_scale",),
        initial_param_values=init_vals,
        dst_idx_node=dst_idx,
        src_idx_node=src_idx,
        e_ref_node=e_ref,
        f_ref_node=f_ref,
        inv_n_node=inv_n,
        w_e_node=w_e,
        w_f_node=w_f,
        out_dir=art_nodh_dir,
        model_id="custom_io_nodh",
        backend="cpu",
        edge_vec_name="evec",
        dynamic_axes={
            "evec": {0: "E"},
            "i_dst": {0: "E"},
            "i_src": {0: "E"},
            "target_f": {0: "N"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"i_dst": "N", "i_src": "N"},
        enable_directional_hessian=False,
    )

    lib = ctypes.CDLL(str(artifact.so_path))
    lib.gqc_mlip_train_create.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.gqc_mlip_train_create.restype = ctypes.c_int32
    lib.gqc_mlip_train_destroy.argtypes = [ctypes.c_void_p]
    lib.gqc_mlip_train_eval_inference.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EdgeBatchC),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.gqc_mlip_train_eval_inference.restype = ctypes.c_int32
    lib.gqc_mlip_train_step_ef.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_EdgeBatchC),
        ctypes.POINTER(_StepConfigC),
        ctypes.POINTER(_StepOutputC),
        ctypes.c_void_p,
    ]
    lib.gqc_mlip_train_step_ef.restype = ctypes.c_int32
    lib.gqc_mlip_train_update_params.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ParamUpdateC),
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.gqc_mlip_train_update_params.restype = ctypes.c_int32
    lib.gqc_mlip_train_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_StatsC),
    ]
    lib.gqc_mlip_train_get_stats.restype = ctypes.c_int32

    # 1. destroy(nullptr) must be a safe no-op.
    lib.gqc_mlip_train_destroy(None)

    # 2. GQC_MTW1 container hardening tests.
    valid_raw = artifact.weights_path.read_bytes()
    hdr = list(
        struct.unpack(TRAIN_WEIGHTS_HEADER_FMT, valid_raw[:TRAIN_WEIGHTS_HEADER_SIZE])
    )
    payload = valid_raw[TRAIN_WEIGHTS_HEADER_SIZE:]

    # 2a. Truncated container -> ERR_CORRUPT_WEIGHTS (-12).
    trunc_path = art_dir / "trunc.weights.bin"
    trunc_path.write_bytes(valid_raw[:16])
    h_bad = ctypes.c_void_p()
    assert (
        lib.gqc_mlip_train_create(str(trunc_path).encode(), ctypes.byref(h_bad)) == -12
    )

    # 2b. 64-bit unsigned overflow in inf_b_bytes -> ERR_CORRUPT_WEIGHTS (-12).
    ovf_hdr = list(hdr)
    ovf_hdr[7] = 0xFFFFFFFFFFFFFFFF
    ovf_path = art_dir / "overflow.weights.bin"
    ovf_path.write_bytes(struct.pack(TRAIN_WEIGHTS_HEADER_FMT, *ovf_hdr) + payload)
    assert lib.gqc_mlip_train_create(str(ovf_path).encode(), ctypes.byref(h_bad)) == -12

    # 2c. Valid checksummed GQC_MTW1 containing NaN parameter -> ERR_NON_FINITE (-7).
    nan_payload = bytearray(payload)
    nan_payload[0:4] = np.float32(np.nan).tobytes()
    nan_hdr = list(hdr)
    nan_hdr[10] = fnv1a64(bytes(nan_payload))
    nan_path = art_dir / "nan.weights.bin"
    nan_path.write_bytes(
        struct.pack(TRAIN_WEIGHTS_HEADER_FMT, *nan_hdr) + bytes(nan_payload)
    )
    assert lib.gqc_mlip_train_create(str(nan_path).encode(), ctypes.byref(h_bad)) == -7

    # 2d. Unexpected trailing dh_blob in non-DH library -> ERR_CORRUPT_WEIGHTS (-12).
    lib_nodh = ctypes.CDLL(str(artifact_nodh.so_path))
    lib_nodh.gqc_mlip_train_create.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib_nodh.gqc_mlip_train_create.restype = ctypes.c_int32
    nodh_raw = artifact_nodh.weights_path.read_bytes()
    nodh_hdr: list[Any] = list(
        struct.unpack(TRAIN_WEIGHTS_HEADER_FMT, nodh_raw[:TRAIN_WEIGHTS_HEADER_SIZE])
    )
    nodh_payload = nodh_raw[TRAIN_WEIGHTS_HEADER_SIZE:] + b"\x01\x02\x03\x04"
    nodh_hdr[9] = int(nodh_hdr[9]) + 4  # dh_b_bytes
    nodh_hdr[10] = fnv1a64(nodh_payload)
    extra_dh_path = art_nodh_dir / "extra_dh.weights.bin"
    extra_dh_path.write_bytes(
        struct.pack(TRAIN_WEIGHTS_HEADER_FMT, *nodh_hdr) + nodh_payload
    )
    assert (
        lib_nodh.gqc_mlip_train_create(str(extra_dh_path).encode(), ctypes.byref(h_bad))
        == -12
    )

    # 3. Create ctx_a & ctx_b; destroy(ctx_a), then verify ctx_b remains completely functional.
    ctx_a = ctypes.c_void_p()
    ctx_b = ctypes.c_void_p()
    assert lib.gqc_mlip_train_create(None, ctypes.byref(ctx_a)) == 0
    assert lib.gqc_mlip_train_create(None, ctypes.byref(ctx_b)) == 0
    lib.gqc_mlip_train_destroy(ctx_a)
    try:
        ev_arr = np.array([[1.0, 2.0, -1.0], [0.5, -0.5, 0.25]], dtype=np.float32)
        dst_arr = np.array([0, 1], dtype=np.int64)
        src_arr = np.array([1, 2], dtype=np.int64)
        f_ref_arr = np.zeros((3, 3), dtype=np.float32)
        f_out = np.zeros((3, 3), dtype=np.float32)
        e_out = ctypes.c_double(0.0)
        eb = _EdgeBatchC(
            ctypes.sizeof(_EdgeBatchC),
            3,
            2,
            ev_arr.ctypes.data,
            dst_arr.ctypes.data,
            src_arr.ctypes.data,
            None,
            0,
            1,
        )
        assert (
            lib.gqc_mlip_train_eval_inference(
                ctx_b, ctypes.byref(eb), ctypes.byref(e_out), f_out.ctypes.data, 0, None
            )
            == 0
        )
        exp_e = float(
            np.sum(ev_arr * init_vals["w_scale"])
            + np.sum((ev_arr**2) * (init_vals["w_scale"] ** 2))
        )
        np.testing.assert_allclose(e_out.value, exp_e, rtol=1e-5, atol=1e-5)

        # 4. Zero-edge (n_edges == 0) inference, training, and directional Hessian (edge_tangents=NULL).
        eb_zero = _EdgeBatchC(
            ctypes.sizeof(_EdgeBatchC), 3, 0, None, None, None, None, 0, 1
        )
        e_zero = ctypes.c_double(-1.0)
        f_zero = np.ones((3, 3), dtype=np.float32)
        assert (
            lib.gqc_mlip_train_eval_inference(
                ctx_b,
                ctypes.byref(eb_zero),
                ctypes.byref(e_zero),
                f_zero.ctypes.data,
                0,
                None,
            )
            == 0
        )
        np.testing.assert_allclose(e_zero.value, 0.0, atol=1e-6)
        np.testing.assert_allclose(f_zero, 0.0, atol=1e-6)

        hvp_ref_z = np.zeros((1, 3, 3), dtype=np.float32)
        dh_zero = _DirectionalHessianC(
            ctypes.sizeof(_DirectionalHessianC), 1, None, hvp_ref_z.ctypes.data, 1.0, 0
        )
        cfg_zero = _StepConfigC(
            ctypes.sizeof(_StepConfigC),
            0.0,
            f_ref_arr.ctypes.data,
            1.0,
            1.0,
            1.0 / 3.0,
            0,
            0,
            ctypes.pointer(dh_zero),
        )
        g_w = np.ones((3,), dtype=np.float32)
        g_ptrs = (ctypes.c_void_p * 1)(g_w.ctypes.data)
        loss_z = ctypes.c_double(-1.0)
        out_zero = _StepOutputC(
            ctypes.sizeof(_StepOutputC),
            ctypes.pointer(loss_z),
            None,
            None,
            None,
            g_ptrs,
            1,
        )
        assert (
            lib.gqc_mlip_train_step_ef(
                ctx_b,
                ctypes.byref(eb_zero),
                ctypes.byref(cfg_zero),
                ctypes.byref(out_zero),
                None,
            )
            == 0
        )
        np.testing.assert_allclose(loss_z.value, 0.0, atol=1e-6)
        np.testing.assert_allclose(g_w, 0.0, atol=1e-6)

        # 5. Negative dh->n_directions -> ERR_INVALID_ARG (-1).
        dh_neg = _DirectionalHessianC(
            ctypes.sizeof(_DirectionalHessianC), -1, None, hvp_ref_z.ctypes.data, 1.0, 0
        )
        cfg_neg = _StepConfigC(
            ctypes.sizeof(_StepConfigC),
            0.0,
            f_ref_arr.ctypes.data,
            1.0,
            1.0,
            1.0 / 3.0,
            0,
            0,
            ctypes.pointer(dh_neg),
        )
        assert (
            lib.gqc_mlip_train_step_ef(
                ctx_b,
                ctypes.byref(eb_zero),
                ctypes.byref(cfg_neg),
                ctypes.byref(out_zero),
                None,
            )
            == -1
        )

        # 6. Out-of-bounds dst_idx / src_idx -> ERR_INVALID_ARG (-1).
        oob_dst = np.array([0, 3], dtype=np.int64)
        eb_oob = _EdgeBatchC(
            ctypes.sizeof(_EdgeBatchC),
            3,
            2,
            ev_arr.ctypes.data,
            oob_dst.ctypes.data,
            src_arr.ctypes.data,
            None,
            0,
            1,
        )
        assert (
            lib.gqc_mlip_train_eval_inference(
                ctx_b, ctypes.byref(eb_oob), ctypes.byref(e_out), None, 0, None
            )
            == -1
        )

        # 7. struct_size mismatches on every versioned input struct -> ERR_INVALID_ARG (-1).
        eb_bad_sz = _EdgeBatchC(
            4,
            3,
            2,
            ev_arr.ctypes.data,
            dst_arr.ctypes.data,
            src_arr.ctypes.data,
            None,
            0,
            1,
        )
        assert (
            lib.gqc_mlip_train_eval_inference(
                ctx_b, ctypes.byref(eb_bad_sz), ctypes.byref(e_out), None, 0, None
            )
            == -1
        )
        cfg_bad_sz = _StepConfigC(
            4, 0.0, f_ref_arr.ctypes.data, 1.0, 1.0, 1.0 / 3.0, 0, 0, None
        )
        assert (
            lib.gqc_mlip_train_step_ef(
                ctx_b,
                ctypes.byref(eb),
                ctypes.byref(cfg_bad_sz),
                ctypes.byref(out_zero),
                None,
            )
            == -1
        )
        out_bad_sz = _StepOutputC(4, None, None, None, None, g_ptrs, 1)
        cfg_ok = _StepConfigC(
            ctypes.sizeof(_StepConfigC),
            0.0,
            f_ref_arr.ctypes.data,
            1.0,
            1.0,
            1.0 / 3.0,
            0,
            0,
            None,
        )
        assert (
            lib.gqc_mlip_train_step_ef(
                ctx_b,
                ctypes.byref(eb),
                ctypes.byref(cfg_ok),
                ctypes.byref(out_bad_sz),
                None,
            )
            == -1
        )
        dh_bad_sz = _DirectionalHessianC(4, 0, None, None, 0.0, 0)
        cfg_dh_bad = _StepConfigC(
            ctypes.sizeof(_StepConfigC),
            0.0,
            f_ref_arr.ctypes.data,
            1.0,
            1.0,
            1.0 / 3.0,
            0,
            0,
            ctypes.pointer(dh_bad_sz),
        )
        assert (
            lib.gqc_mlip_train_step_ef(
                ctx_b,
                ctypes.byref(eb),
                ctypes.byref(cfg_dh_bad),
                ctypes.byref(out_zero),
                None,
            )
            == -1
        )

        # 8. update_params edge cases: struct_size mismatch, duplicate param_id, +Inf.
        shape_3 = (ctypes.c_int64 * 1)(3)
        good_w = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        inf_w = np.array([1.0, np.inf, 3.0], dtype=np.float32)

        u_bad_sz = _ParamUpdateC(4, 0, 1, shape_3, 1, 12, good_w.ctypes.data, 0)
        assert (
            lib.gqc_mlip_train_update_params(ctx_b, ctypes.byref(u_bad_sz), 1, None)
            == -1
        )

        u_dup = (_ParamUpdateC * 2)(
            _ParamUpdateC(
                ctypes.sizeof(_ParamUpdateC),
                0,
                1,
                shape_3,
                1,
                12,
                good_w.ctypes.data,
                0,
            ),
            _ParamUpdateC(
                ctypes.sizeof(_ParamUpdateC),
                0,
                1,
                shape_3,
                1,
                12,
                good_w.ctypes.data,
                0,
            ),
        )
        assert lib.gqc_mlip_train_update_params(ctx_b, u_dup, 2, None) == -1

        u_inf = _ParamUpdateC(
            ctypes.sizeof(_ParamUpdateC), 0, 1, shape_3, 1, 12, inf_w.ctypes.data, 0
        )
        assert (
            lib.gqc_mlip_train_update_params(ctx_b, ctypes.byref(u_inf), 1, None) == -7
        )

        stats = _StatsC()
        assert lib.gqc_mlip_train_get_stats(ctx_b, ctypes.byref(stats)) == 0
        assert stats.weight_generation == 1
        assert stats.rejected_updates == 3
    finally:
        lib.gqc_mlip_train_destroy(ctx_b)


# ---------------------------------------------------------------------------
# Real CUDA GPU Standalone Active-Learning, Device Buffers & CUDA Graph Replay Test
# ---------------------------------------------------------------------------


def _detect_cuda_arch() -> str | None:
    """Lazily detect an active CUDA GPU SM architecture respecting CUDA_VISIBLE_DEVICES."""
    from generative_compiler.tensor.native_jit import _find_nvcc

    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_vis is not None and cuda_vis.strip() in ("", "-1", "NoDevFiles"):
        return None
    has_gpu_alloc = os.environ.get("GENERATIVEQC_TENSOR_CUDA_TEST") == "1" or any(
        bool(os.environ.get(var, "").strip())
        for var in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "GPU_DEVICE_ORDINAL")
    )
    if not has_gpu_alloc:
        return None
    if _find_nvcc() is None:
        return None
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    cmd = [smi, "--query-gpu=compute_cap", "--format=csv,noheader"]
    if cuda_vis:
        first_dev = cuda_vis.split(",")[0].strip()
        if first_dev:
            cmd.extend(["-i", first_dev])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first = proc.stdout.strip().splitlines()[0].strip()
    digits = first.replace(".", "")
    return digits if digits.isdigit() else None


def _standalone_cuda_device_buffer_driver_source() -> str:
    """Standalone CUDA C++17 driver exercising device-resident buffers & zero-edge edge cases."""
    return r"""
#include <mlip_train.h>

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#define CHECK_EQ(a, b, msg) do { \
  if ((a) != (b)) { \
    std::cerr << "CHECK_EQ failed: " << (msg) << " (" << (a) << " != " << (b) << ")\n"; \
    return 20; \
  } \
} while (0)

#define CHECK_CUDA(expr) do { \
  cudaError_t _err = (expr); \
  if (_err != cudaSuccess) { \
    std::cerr << "CUDA error: " << cudaGetErrorString(_err) << "\n"; \
    return 21; \
  } \
} while (0)

int main(int argc, char** argv) {
  if (argc < 4) return 1;
  const std::string so_path = argv[1];
  const std::string batch_path = argv[2];
  const std::string out_dir = argv[3];

  std::ifstream ifs(batch_path, std::ios::binary);
  if (!ifs.is_open()) return 2;
  int32_t n_atoms = 0, n_edges = 0;
  double e_ref = 0.0, inv_n = 0.0, w_e = 0.0, w_f = 0.0;
  ifs.read(reinterpret_cast<char*>(&n_atoms), sizeof(int32_t));
  ifs.read(reinterpret_cast<char*>(&n_edges), sizeof(int32_t));
  ifs.read(reinterpret_cast<char*>(&e_ref), sizeof(double));
  ifs.read(reinterpret_cast<char*>(&inv_n), sizeof(double));
  ifs.read(reinterpret_cast<char*>(&w_e), sizeof(double));
  ifs.read(reinterpret_cast<char*>(&w_f), sizeof(double));
  std::vector<float> h_ev(static_cast<size_t>(n_edges) * 3ULL);
  std::vector<int64_t> h_dst(static_cast<size_t>(n_edges));
  std::vector<int64_t> h_src(static_cast<size_t>(n_edges));
  std::vector<float> h_fref(static_cast<size_t>(n_atoms) * 3ULL);
  ifs.read(reinterpret_cast<char*>(h_ev.data()), static_cast<std::streamsize>(h_ev.size() * sizeof(float)));
  ifs.read(reinterpret_cast<char*>(h_dst.data()), static_cast<std::streamsize>(h_dst.size() * sizeof(int64_t)));
  ifs.read(reinterpret_cast<char*>(h_src.data()), static_cast<std::streamsize>(h_src.size() * sizeof(int64_t)));
  ifs.read(reinterpret_cast<char*>(h_fref.data()), static_cast<std::streamsize>(h_fref.size() * sizeof(float)));

  void* dl = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!dl) return 3;
  auto param_desc = reinterpret_cast<gqc_mlip_train_param_desc_fn>(dlsym(dl, "gqc_mlip_train_param_desc"));
  auto create_fn = reinterpret_cast<gqc_mlip_train_create_fn>(dlsym(dl, "gqc_mlip_train_create"));
  auto destroy_fn = reinterpret_cast<gqc_mlip_train_destroy_fn>(dlsym(dl, "gqc_mlip_train_destroy"));
  auto eval_inf = reinterpret_cast<gqc_mlip_train_eval_inference_fn>(dlsym(dl, "gqc_mlip_train_eval_inference"));
  auto step_ef = reinterpret_cast<gqc_mlip_train_step_ef_fn>(dlsym(dl, "gqc_mlip_train_step_ef"));
  auto get_param = reinterpret_cast<gqc_mlip_train_get_param_fn>(dlsym(dl, "gqc_mlip_train_get_param"));
  auto update_params = reinterpret_cast<gqc_mlip_train_update_params_fn>(dlsym(dl, "gqc_mlip_train_update_params"));

  // Safe destroy(nullptr) and independent survival after sibling destroy.
  destroy_fn(nullptr);
  gqc_mlip_train_handle_t ctx_tmp = nullptr, ctx = nullptr;
  CHECK_EQ(create_fn(nullptr, &ctx_tmp), GQC_MLIP_TRAIN_OK, "create ctx_tmp");
  CHECK_EQ(create_fn(nullptr, &ctx), GQC_MLIP_TRAIN_OK, "create ctx");
  destroy_fn(ctx_tmp);

  gqc_mlip_param_desc_t d0 = {}, d1 = {}, d2 = {};
  CHECK_EQ(param_desc(0, &d0), GQC_MLIP_TRAIN_OK, "d0");
  CHECK_EQ(param_desc(1, &d1), GQC_MLIP_TRAIN_OK, "d1");
  CHECK_EQ(param_desc(2, &d2), GQC_MLIP_TRAIN_OK, "d2");

  cudaStream_t stream = nullptr;
  CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  float *d_ev = nullptr, *d_fref = nullptr, *d_fout = nullptr;
  int64_t *d_dst = nullptr, *d_src = nullptr;
  float *d_g0 = nullptr, *d_g1 = nullptr, *d_gs = nullptr;
  float *d_p2 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_ev, h_ev.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_dst, h_dst.size() * sizeof(int64_t)));
  CHECK_CUDA(cudaMalloc(&d_src, h_src.size() * sizeof(int64_t)));
  CHECK_CUDA(cudaMalloc(&d_fref, h_fref.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_fout, h_fref.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_g0, static_cast<size_t>(d0.nbytes)));
  CHECK_CUDA(cudaMalloc(&d_g1, static_cast<size_t>(d1.nbytes)));
  CHECK_CUDA(cudaMalloc(&d_gs, static_cast<size_t>(d2.nbytes)));
  CHECK_CUDA(cudaMalloc(&d_p2, static_cast<size_t>(d2.nbytes)));
  CHECK_CUDA(cudaMemcpyAsync(d_ev, h_ev.data(), h_ev.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_dst, h_dst.data(), h_dst.size() * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_src, h_src.data(), h_src.size() * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_fref, h_fref.data(), h_fref.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

  gqc_mlip_train_edge_batch_t eb = {};
  eb.struct_size = static_cast<uint32_t>(sizeof(eb));
  eb.n_atoms = n_atoms;
  eb.n_edges = n_edges;
  eb.edge_vec = d_ev;
  eb.dst_idx = d_dst;
  eb.src_idx = d_src;
  eb.inputs_on_device = 1;
  eb.float_dtype = GQC_MLIP_DTYPE_FP32;

  // 1. Device-resident inference (inputs_on_device=1, outputs_on_device=1).
  double e_dev = 0.0;
  CHECK_EQ(eval_inf(ctx, &eb, &e_dev, d_fout, 1, static_cast<void*>(stream)), GQC_MLIP_TRAIN_OK, "dev inf");

  // 2. Device-resident train_step_ef (OVERWRITE, then ACCUMULATE -> 2x gradients on GPU).
  gqc_mlip_train_step_config_t cfg = {};
  cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
  cfg.e_ref = e_ref;
  cfg.f_ref = d_fref;
  cfg.w_e = w_e;
  cfg.w_f = w_f;
  cfg.inv_n = inv_n;
  cfg.grad_mode = GQC_MLIP_GRAD_OVERWRITE;
  cfg.buffers_on_device = 1;
  void* d_gptrs[3] = { d_g0, d_g1, d_gs };
  double loss_dev = 0.0;
  gqc_mlip_train_step_output_t out = {};
  out.struct_size = static_cast<uint32_t>(sizeof(out));
  out.out_loss = &loss_dev;
  out.out_forces = d_fout;
  out.grad_ptrs = d_gptrs;
  out.n_grads = 3;
  CHECK_EQ(step_ef(ctx, &eb, &cfg, &out, static_cast<void*>(stream)), GQC_MLIP_TRAIN_OK, "dev step overwrite");
  cfg.grad_mode = GQC_MLIP_GRAD_ACCUMULATE;
  CHECK_EQ(step_ef(ctx, &eb, &cfg, &out, static_cast<void*>(stream)), GQC_MLIP_TRAIN_OK, "dev step accumulate");

  std::vector<float> h_gs_2x(static_cast<size_t>(d2.numel));
  CHECK_CUDA(cudaMemcpyAsync(h_gs_2x.data(), d_gs, static_cast<size_t>(d2.nbytes), cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // 3. Device-resident get_param (out_on_device=1) and update_params (data_on_device=1).
  CHECK_EQ(get_param(ctx, 2, d_p2, d2.nbytes, 1, static_cast<void*>(stream)), GQC_MLIP_TRAIN_OK, "dev get_param");
  std::vector<float> h_p2_new = { 0.8f, -0.4f, 0.9f };
  CHECK_CUDA(cudaMemcpyAsync(d_p2, h_p2_new.data(), static_cast<size_t>(d2.nbytes), cudaMemcpyHostToDevice, stream));
  gqc_mlip_param_update_t u_dev = {};
  u_dev.struct_size = static_cast<uint32_t>(sizeof(u_dev));
  u_dev.param_id = 2;
  u_dev.ndim = d2.ndim;
  u_dev.shape = d2.shape;
  u_dev.dtype = d2.dtype;
  u_dev.nbytes = d2.nbytes;
  u_dev.data = d_p2;
  u_dev.data_on_device = 1;
  CHECK_EQ(update_params(ctx, &u_dev, 1, static_cast<void*>(stream)), GQC_MLIP_TRAIN_OK, "dev update_params");

  double e_after_dev_update = 0.0;
  CHECK_EQ(eval_inf(ctx, &eb, &e_after_dev_update, d_fout, 1, static_cast<void*>(stream)), GQC_MLIP_TRAIN_OK, "dev inf after update");
  if (std::fabs(e_after_dev_update - e_dev) < 1e-5) {
    std::cerr << "Device update did not change energy!\n";
    return 22;
  }

  // 4. Zero-edge inference and struct_size mismatch on CUDA.
  gqc_mlip_train_edge_batch_t eb_z = {};
  eb_z.struct_size = static_cast<uint32_t>(sizeof(eb_z));
  eb_z.n_atoms = n_atoms;
  eb_z.n_edges = 0;
  eb_z.inputs_on_device = 1;
  eb_z.float_dtype = GQC_MLIP_DTYPE_FP32;
  double e_zero = -1.0;
  CHECK_EQ(eval_inf(ctx, &eb_z, &e_zero, nullptr, 1, static_cast<void*>(stream)), GQC_MLIP_TRAIN_OK, "cuda zero-edge inf");
  if (std::fabs(e_zero) > 1e-6) return 23;

  eb_z.struct_size = 4u;
  CHECK_EQ(eval_inf(ctx, &eb_z, &e_zero, nullptr, 1, static_cast<void*>(stream)), GQC_MLIP_TRAIN_ERR_INVALID_ARG, "cuda bad struct_size");

  std::ofstream ofs(out_dir + "/dev_gs_2x.bin", std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(h_gs_2x.data()), static_cast<std::streamsize>(h_gs_2x.size() * sizeof(float)));
  std::ofstream jfs(out_dir + "/dev_summary.json");
  jfs.precision(17);
  jfs << "{\"e_dev\": " << e_dev << ", \"loss_dev\": " << loss_dev << ", \"e_after\": " << e_after_dev_update << "}\n";

  CHECK_CUDA(cudaStreamSynchronize(stream));
  cudaFree(d_p2); cudaFree(d_gs); cudaFree(d_g1); cudaFree(d_g0);
  cudaFree(d_fout); cudaFree(d_fref); cudaFree(d_src); cudaFree(d_dst); cudaFree(d_ev);
  cudaStreamDestroy(stream);
  destroy_fn(ctx);
  dlclose(dl);
  return 0;
}
"""


@pytest.mark.gpu
def test_native_cuda_training_abi_standalone_driver(tmp_path: Path) -> None:
    """Real CUDA GPU test: standalone C++17 & device-buffer drivers with CUDA Graph replay."""
    arch = _detect_cuda_arch()
    if arch is None:
        pytest.skip("CUDA GPU or nvcc not available in this environment")
    assert arch is not None

    dtype = "float32"
    fix = _build_extended_mlip_fixture(n_t=5, e_t=8, dtype=dtype, seed=80)
    art_dir = tmp_path / "cuda_fp32"

    artifact = export_native_mlip_training_artifact(
        fix["energy_node"],
        trainable_param_names=fix["trainable_param_names"],
        initial_param_values=fix["initial_param_values"],
        dst_idx_node=fix["dst_idx_node"],
        src_idx_node=fix["src_idx_node"],
        e_ref_node=fix["e_ref_node"],
        f_ref_node=fix["f_ref_node"],
        inv_n_node=fix["inv_n_node"],
        w_e_node=fix["w_e_node"],
        w_f_node=fix["w_f_node"],
        out_dir=art_dir,
        model_id="mlip_al_cuda_fp32",
        backend="cuda",
        architecture="extended_edge_mlp",
        weight_feeds=fix["weight_feeds"],
        dynamic_axes=fix["dynamic_axes"],
        symbol_order=fix["symbol_order"],
        index_target_symbols=fix["index_target_symbols"],
        precision_mode="fp32",
        cuda_archs=(arch,),
        fold_static_weights=True,
    )

    assert artifact.so_path.is_file()
    assert artifact.weights_path.is_file()
    _assert_zero_python_or_torch_deps(artifact.so_path)

    b1 = _make_sample_batch(5, 8, dtype=dtype, seed=101)
    b2 = _make_sample_batch(7, 13, dtype=dtype, seed=202)
    lr = 0.05
    b1_path = art_dir / "batch1.bin"
    b2_path = art_dir / "batch2.bin"
    _write_batch_bin(b1_path, b1)
    _write_batch_bin(b2_path, b2)

    driver_exe = _compile_standalone_cpp_driver(
        _standalone_cpp17_driver_source(is_fp64=False),
        art_dir,
        art_dir,
    )
    _assert_zero_python_or_torch_deps(driver_exe)

    run_out = art_dir / "driver_out"
    run_out.mkdir(exist_ok=True)
    proc = subprocess.run(
        [
            str(driver_exe),
            str(artifact.so_path),
            str(b1_path),
            str(b2_path),
            str(run_out),
            "2",  # GQC_MLIP_TRAIN_BACKEND_CUDA
            str(lr),
        ],
        capture_output=True,
        text=True,
        check=False,
        env=os.environ.copy(),
    )
    assert proc.returncode == 0, (
        f"Standalone CUDA driver failed (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    summary = json.loads((run_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["weight_generation"] == 3
    assert summary["rejected_updates"] == 6
    # Verify CUDA Graph capture AND replay actually ran across stable (5, 8) and changed (7, 13) shapes!
    assert summary["cuda_graph_captures"] >= 2, (
        f"Expected >=2 CUDA Graph captures, got {summary}"
    )
    assert summary["cuda_graph_replays"] >= 2, (
        f"Expected >=2 CUDA Graph replays, got {summary}"
    )

    ref = _compute_reference_trajectory(fix, b1, b2, dtype=dtype, lr=lr)
    rtol, atol = 1e-4, 1e-5

    def _read_arr(name: str, shape: tuple[int, ...]) -> np.ndarray:
        return np.fromfile(run_out / name, dtype=np.float32).reshape(shape)

    np.testing.assert_allclose(
        summary["e_init"], float(ref["init_inf"]["energy"]), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        _read_arr("init_f.bin", (5, 3)), ref["init_inf"]["forces"], rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        _read_arr("acc_g0.bin", (3, 16)), ref["acc_grads"]["p_0"], rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        _read_arr("acc_g1.bin", (16, 1)), ref["acc_grads"]["p_1"], rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        _read_arr("acc_gs.bin", (3,)),
        ref["acc_grads"]["p_shared"],
        rtol=rtol,
        atol=atol,
    )

    for s in range(2):
        r_trn = ref["steps"][s]["trn"]
        r_post = ref["steps"][s]["post_inf"]
        np.testing.assert_allclose(
            summary[f"step{s}_loss"], float(r_trn["loss"]), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            summary[f"step{s}_energy"], float(r_trn["energy"]), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            _read_arr(f"step{s}_f.bin", (5, 3)), r_trn["forces"], rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            _read_arr(f"step{s}_g0.bin", (3, 16)), r_trn["g_p_0"], rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            _read_arr(f"step{s}_g1.bin", (16, 1)), r_trn["g_p_1"], rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            _read_arr(f"step{s}_gs.bin", (3,)),
            r_trn["g_p_shared"],
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            summary[f"post{s}_energy"], float(r_post["energy"]), rtol=rtol, atol=atol
        )
        np.testing.assert_allclose(
            _read_arr(f"post{s}_f.bin", (5, 3)), r_post["forces"], rtol=rtol, atol=atol
        )

    np.testing.assert_allclose(
        summary["post_b2_energy"],
        float(ref["post_b2_inf"]["energy"]),
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        _read_arr("post_b2_f.bin", (7, 3)),
        ref["post_b2_inf"]["forces"],
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        summary["loss_b2"], float(ref["post_b2_trn"]["loss"]), rtol=rtol, atol=atol
    )

    # Also exercise device-resident buffers (inputs_on_device=1, buffers_on_device=1, data_on_device=1).
    from generative_compiler.tensor.native_jit import _find_nvcc

    nvcc_bin = _find_nvcc()
    assert nvcc_bin is not None
    dev_cu = art_dir / "device_buffer_driver.cu"
    dev_exe = art_dir / "device_buffer_driver"
    dev_cu.write_text(_standalone_cuda_device_buffer_driver_source(), encoding="utf-8")
    cproc = subprocess.run(
        [
            nvcc_bin,
            "-std=c++17",
            "-O2",
            f"-I{art_dir}",
            str(dev_cu),
            "-o",
            str(dev_exe),
            "-ldl",
            "-lm",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cproc.returncode == 0, (
        f"Device-buffer CUDA driver compile failed:\n{cproc.stderr or cproc.stdout}"
    )
    _assert_zero_python_or_torch_deps(dev_exe)

    dev_out = art_dir / "dev_driver_out"
    dev_out.mkdir(exist_ok=True)
    dproc = subprocess.run(
        [str(dev_exe), str(artifact.so_path), str(b1_path), str(dev_out)],
        capture_output=True,
        text=True,
        check=False,
        env=os.environ.copy(),
    )
    assert dproc.returncode == 0, (
        f"Device-buffer CUDA driver failed (rc={dproc.returncode}):\n"
        f"stdout:\n{dproc.stdout}\nstderr:\n{dproc.stderr}"
    )
    dev_sum = json.loads((dev_out / "dev_summary.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(
        dev_sum["e_dev"], float(ref["init_inf"]["energy"]), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        dev_sum["loss_dev"], float(ref["steps"][0]["trn"]["loss"]), rtol=rtol, atol=atol
    )
    dev_gs_2x = np.fromfile(dev_out / "dev_gs_2x.bin", dtype=np.float32)
    np.testing.assert_allclose(
        dev_gs_2x, 2.0 * ref["steps"][0]["trn"]["g_p_shared"], rtol=rtol, atol=atol
    )

    print(
        f"[CUDA MLIP Training ABI] arch=sm_{arch} "
        f"train_step={summary['train_step_ms']:.3f}ms "
        f"weight_refresh={summary['weight_refresh_ms']:.3f}ms "
        f"resumed_inf={summary['resumed_inf_ms']:.3f}ms "
        f"graph_captures={summary['cuda_graph_captures']} "
        f"graph_replays={summary['cuda_graph_replays']}"
    )
