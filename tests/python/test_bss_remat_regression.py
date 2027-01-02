"""Regression tests for BilinearSplineScatter matching under MEM004 dynamic remat."""

from __future__ import annotations

import typing

import numpy as np
import pytest
from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program


@pytest.mark.parametrize("edge_dtype", ["float32", "float64"])
def test_bss_fusion_matches_two_layer_gnn_with_default_dynamic_remat(
    edge_dtype: str,
) -> None:
    """BilinearSplineScatter must match both layers even when MEM004 clones B / H_src."""
    rng = np.random.default_rng(11)
    spline_c0 = rng.standard_normal((12, 4 * 32, 4)).astype(edge_dtype)
    spline_c1 = rng.standard_normal((12, 4 * 32, 4)).astype(edge_dtype)
    h0_tab = rng.standard_normal((2, 32)).astype(edge_dtype)
    w_up1 = rng.standard_normal((32, 32)).astype(edge_dtype)
    l_idx = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3], dtype=np.int64)

    def _two_layer_gnn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr: typing.Any = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges
        r = tr.sqrt(tr.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-12)
        sh = tr.concat([tr.reshape(tr.pow(r, 0), (n_e, 1))] + [g.edge_vec] * 5, axis=-1)
        r0 = tr.reshape(
            tr.cubic_spline_1d(
                r, tr.asarray(spline_c0, dtype=edge_dtype), lower=0, inv_step=2
            ),
            (n_e, 4, 32),
        )
        h0 = tr.take(tr.asarray(h0_tab, dtype=edge_dtype), g.src_type_e, axis=0)
        msg0 = (
            tr.take(r0, tr.asarray(l_idx, dtype="int64"), axis=1)
            * tr.reshape(h0, (n_e, 1, 32))
            * tr.reshape(sh, (n_e, 16, 1))
        )
        acc0 = tr.scatter_add(
            tr.zeros((n_a, 16, 32), dtype=edge_dtype), g.dst_idx, msg0, axis=0
        )
        h1 = tr.sum(acc0, axis=1)
        h1_up = tr.matmul(h1, tr.asarray(w_up1, dtype=edge_dtype))
        assert g.src_idx is not None
        h1_src = tr.take(h1_up, g.src_idx, axis=0)
        r1 = tr.reshape(
            tr.cubic_spline_1d(
                r, tr.asarray(spline_c1, dtype=edge_dtype), lower=0, inv_step=2
            ),
            (n_e, 4, 32),
        )
        msg1 = (
            tr.take(r1, tr.asarray(l_idx, dtype="int64"), axis=1)
            * tr.reshape(h1_src, (n_e, 1, 32))
            * tr.reshape(sh, (n_e, 16, 1))
        )
        acc1 = tr.scatter_add(
            tr.zeros((n_a, 16, 32), dtype=edge_dtype), g.dst_idx, msg1, axis=0
        )
        e_atom = tr.sum(tr.sum(acc1 * acc1, axis=-1), axis=-1)
        return tr.sum(e_atom), e_atom

    traced, _ = trace_edge_mlip(
        _two_layer_gnn,
        rcut=4.5,
        species=("O", "H"),
        architecture="test_gnn",
        edge_dtype=edge_dtype,
        include_src_idx=True,
    )
    bundle = compile_dynamic_program(
        traced.program,
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_80",
        enable_node_local_fusion=False,
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    assert bundle.manifest["bilinear_spline_scatter_count"] == 2
    assert "bss_0_fwd_csr" in bundle.cuda_source
    assert "bss_0_bwd_csr" in bundle.cuda_source
    assert "bss_1_fwd_csr" in bundle.cuda_source
    assert "bss_1_bwd_csr" in bundle.cuda_source
    assert "bss_0_fwd_edge" in bundle.cuda_source
    assert "bss_1_bwd_edge" in bundle.cuda_source
