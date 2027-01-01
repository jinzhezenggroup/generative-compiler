"""Tests for direct PyTorch FX -> TensorIR dynamic (N, E) MLIP AOT tracing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.tensor import execute
from generative_compiler.torch_fx import trace_torch_edge_mlip

if TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram

torch = pytest.importorskip("torch")


def _eval_traced(
    traced: TracedMlipProgram,
    ev_np: np.ndarray,
    dst_np: np.ndarray,
    src_np: np.ndarray,
    typ_np: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    feeds = dict(traced.weight_feeds)
    feeds.update(
        {
            "edge_vec": ev_np,
            "dst_idx": dst_np,
            "src_idx": src_np,
            "dst_type": typ_np,
            "dst_type_e": typ_np[dst_np],
            "src_type_e": typ_np[src_np],
        }
    )
    res = execute(traced.program, feeds)
    return (
        float(np.asarray(res.outputs["energy"])),
        np.asarray(res.outputs["atom_energy"]),
        np.asarray(res.outputs["edge_grad"]),
    )


def test_trace_torch_edge_mlip_custom_gnn_module_parity() -> None:
    """An unmodified PyTorch message-passing nn.Module traces cleanly with exact forces."""

    class SimpleTorchMPNN(torch.nn.Module):
        def __init__(
            self, n_species: int = 2, hidden: int = 12, rcut: float = 5.0
        ) -> None:
            super().__init__()
            self.rcut = rcut
            self.emb = torch.nn.Embedding(n_species, hidden)
            self.edge_mlp = torch.nn.Sequential(
                torch.nn.Linear(2 * hidden + 4, hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden, hidden),
            )
            self.node_mlp = torch.nn.Sequential(
                torch.nn.Linear(2 * hidden, hidden),
                torch.nn.Tanh(),
                torch.nn.Linear(hidden, 1),
            )

        def forward(
            self,
            edge_vec: torch.Tensor,
            dst_idx: torch.Tensor,
            src_idx: torch.Tensor,
            dst_type: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            r = torch.linalg.vector_norm(edge_vec, dim=-1, keepdim=True)
            u = torch.clamp(r / self.rcut, max=1.0)
            cutoff = (1.0 - u) ** 2
            h = self.emb(dst_type)
            h_i = h[dst_idx]
            h_j = h[src_idx]
            feats = torch.cat([h_i, h_j, edge_vec, r], dim=-1)
            msg = self.edge_mlp(feats) * cutoff
            agg = torch.zeros_like(h)
            agg = agg.index_add(0, dst_idx, msg)
            atom_e = self.node_mlp(torch.cat([h, agg], dim=-1)).squeeze(-1)
            return atom_e.sum(), atom_e

    torch.manual_seed(7)
    mod = SimpleTorchMPNN().eval()
    traced, spec = trace_torch_edge_mlip(
        mod,
        rcut=5.0,
        species=("H", "O"),
        architecture="simple-torch-mpnn",
        trace_n_atoms=7,
        trace_n_edges=17,
        edge_dtype="float32",
    )
    assert spec.architecture == "simple-torch-mpnn"
    assert spec.type_map == ("H", "O")
    assert spec.rcut == 5.0
    assert traced.symbol_order == ("N", "E")

    rng = np.random.default_rng(11)
    dirs = rng.normal(size=(17, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    ev_np = (dirs * rng.uniform(0.9, 4.1, size=(17, 1))).astype(np.float32)
    dst_np = rng.integers(0, 7, size=(17,), dtype=np.int64)
    src_np = rng.integers(0, 7, size=(17,), dtype=np.int64)
    typ_np = rng.integers(0, 2, size=(7,), dtype=np.int64)

    ev_t = torch.tensor(ev_np, requires_grad=True)
    e_ref, ea_ref = mod(
        ev_t, torch.tensor(dst_np), torch.tensor(src_np), torch.tensor(typ_np)
    )
    (g_ref,) = torch.autograd.grad(e_ref, ev_t)

    e_got, ea_got, g_got = _eval_traced(traced, ev_np, dst_np, src_np, typ_np)
    assert abs(e_got - e_ref.item()) < 1e-5
    np.testing.assert_allclose(ea_got, ea_ref.detach().numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g_got, g_ref.detach().numpy(), rtol=1e-4, atol=1e-5)


def test_trace_torch_edge_mlip_real_mace_parity() -> None:
    """An unmodified mace-torch MACE model traces directly to dynamic (N, E) TensorIR."""
    e3nn = pytest.importorskip("e3nn")
    e3nn_o3 = pytest.importorskip("e3nn.o3")
    mace_modules = pytest.importorskip("mace.modules")
    mace_blocks = pytest.importorskip("mace.modules.blocks")

    e3nn.set_optimization_defaults(jit_script_fx=False)
    torch.manual_seed(0)
    hidden_irreps = e3nn_o3.Irreps("16x0e + 16x1o")
    mlp_irreps = e3nn_o3.Irreps("16x0e")
    assert isinstance(hidden_irreps, e3nn_o3.Irreps)
    assert isinstance(mlp_irreps, e3nn_o3.Irreps)
    model = (
        mace_modules.MACE(
            r_max=5.0,
            num_bessel=8,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=mace_blocks.RealAgnosticResidualInteractionBlock,
            interaction_cls_first=mace_blocks.RealAgnosticInteractionBlock,
            num_interactions=2,
            num_elements=2,
            hidden_irreps=hidden_irreps,
            MLP_irreps=mlp_irreps,
            atomic_energies=np.array([-1.0, -2.0], dtype=np.float32),
            avg_num_neighbors=4.0,
            atomic_numbers=[1, 8],
            correlation=3,
            gate=torch.nn.functional.silu,
        )
        .eval()
        .to(torch.float32)
    )

    eye_sp = torch.eye(2, dtype=torch.float32)

    def _mace_edge_fn(
        edge_vec: torch.Tensor,
        dst_idx: torch.Tensor,
        src_idx: torch.Tensor,
        dst_type: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node_attrs = eye_sp[dst_type]
        edge_index = torch.stack([src_idx, dst_idx], dim=0)
        lengths = torch.linalg.vector_norm(edge_vec, dim=-1, keepdim=True)
        node_feats = model.node_embedding(node_attrs)
        edge_attrs = model.spherical_harmonics(edge_vec)
        edge_feats, cutoff = model.radial_embedding(
            lengths, node_attrs, edge_index, model.atomic_numbers
        )
        node_e0 = model.atomic_energies_fn(node_attrs).squeeze(-1)
        node_es = [node_e0]
        for interaction, product, readout in zip(
            model.interactions, model.products, model.readouts, strict=True
        ):
            node_feats, sc = interaction(
                node_attrs=node_attrs,
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=edge_index,
                cutoff=cutoff,
            )
            node_feats = product(node_feats=node_feats, sc=sc, node_attrs=node_attrs)
            node_es.append(readout(node_feats).squeeze(-1))
        atom_e = torch.stack(node_es, dim=0).sum(dim=0)
        return atom_e.sum(), atom_e

    traced, _ = trace_torch_edge_mlip(
        _mace_edge_fn,
        rcut=5.0,
        species=("H", "O"),
        architecture="mace-torch-fx",
        trace_n_atoms=7,
        trace_n_edges=17,
        edge_dtype="float32",
    )

    rng = np.random.default_rng(123)
    dirs = rng.normal(size=(17, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    ev_np = (dirs * rng.uniform(1.0, 4.2, size=(17, 1))).astype(np.float32)
    dst_np = rng.integers(0, 7, size=(17,), dtype=np.int64)
    src_np = rng.integers(0, 7, size=(17,), dtype=np.int64)
    typ_np = rng.integers(0, 2, size=(7,), dtype=np.int64)

    ev_t = torch.tensor(ev_np, requires_grad=True)
    e_ref, ea_ref = _mace_edge_fn(
        ev_t, torch.tensor(dst_np), torch.tensor(src_np), torch.tensor(typ_np)
    )
    (g_ref,) = torch.autograd.grad(e_ref, ev_t)

    e_got, ea_got, g_got = _eval_traced(traced, ev_np, dst_np, src_np, typ_np)
    assert abs(e_got - e_ref.item()) < 1e-4
    np.testing.assert_allclose(ea_got, ea_ref.detach().numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(g_got, g_ref.detach().numpy(), rtol=1e-4, atol=1e-4)


def test_edge_gradient_respects_detach() -> None:
    def model(
        edge_vec: torch.Tensor,
        dst_idx: torch.Tensor,
        src_idx: torch.Tensor,
        dst_type: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        term = (edge_vec * edge_vec.detach()).sum(dim=-1)
        atom = torch.zeros_like(dst_type, dtype=edge_vec.dtype).index_add(
            0, dst_idx, term
        )
        return atom.sum(), atom

    traced, _ = trace_torch_edge_mlip(
        model, rcut=4.0, species=("H", "O"), trace_n_atoms=7, trace_n_edges=17
    )
    edge = np.random.default_rng(7).normal(size=(17, 3)).astype(np.float32)
    dst = np.arange(17, dtype=np.int64) % 7
    src = (dst + 1) % 7
    typ = np.arange(7, dtype=np.int64) % 2
    total, _, grad = _eval_traced(traced, edge, dst, src, typ)
    np.testing.assert_allclose(total, np.sum(edge * edge), rtol=1e-6)
    np.testing.assert_allclose(grad, edge, atol=1e-6)
