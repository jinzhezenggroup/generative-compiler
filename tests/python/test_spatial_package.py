"""Tests for the domain-agnostic ``generative_compiler.spatial`` package.

Verifies:
- Canonical imports and clean domain-agnostic APIs from ``generative_compiler.spatial``
- Exact object identity (``is``) between ``spatial`` and legacy ``mlip`` shims
  (zero breaking changes for public and internal symbols)
- Order-independent, cycle-free imports (importing ``spatial`` does not eagerly
  import ``mlip``)
- Zero hand-written CUDA ``__global__`` strings anywhere inside ``spatial/``
- End-to-end functional smoke tests for 3D spatial cutoff detection/lowering,
  CSR cell-list construction, and 8x8 cluster nonbonded planning/emission.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import generative_compiler.mlip as mlip_pkg
import generative_compiler.mlip.cluster_nonbonded as mlip_cluster
import generative_compiler.mlip.spatial_cutoff_lowering as mlip_cutoff
import generative_compiler.spatial as spatial_pkg
import generative_compiler.spatial.cluster_nonbonded as spatial_cluster
import generative_compiler.spatial.cutoff_lowering as spatial_cutoff
import numpy as np
import pytest
from generative_compiler.spatial import (
    COULOMB_EV_ANG,
    AllPairsCutoffMatch,
    ClusterNonbondedArtifact,
    ClusterNonbondedPlan,
    ClusterNonbondedSpec,
    SiteSpec,
    build_spatial_cell_list_csr,
    compile_cluster_nonbonded_cuda_bundle,
    detect_all_pairs_cutoff,
    detect_all_pairs_spatial_cutoff,
    emit_cluster_nonbonded_cuda,
    lower_all_pairs_o_n2_to_o_n,
    lower_all_pairs_to_edge_graph,
    plan_cluster_nonbonded,
)
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    constant,
    execute,
    input_tensor,
    multiply,
    reduce_sum,
)
from generative_compiler.tensor import ir as tensor_ir

REPO_ROOT = Path(__file__).resolve().parents[2]
SPATIAL_DIR = REPO_ROOT / "python" / "generative_compiler" / "spatial"
PYTHON_ROOT = REPO_ROOT / "python"


def test_spatial_canonical_exports_and_aliases() -> None:
    """Verify domain-agnostic APIs and backwards-compatible aliases in ``spatial``."""
    expected_public = {
        "AllPairsCutoffMatch",
        "COULOMB_EV_ANG",
        "ClusterNonbondedArtifact",
        "ClusterNonbondedPlan",
        "ClusterNonbondedSpec",
        "SiteSpec",
        "build_spatial_cell_list_csr",
        "compile_cluster_nonbonded_cuda_bundle",
        "detect_all_pairs_cutoff",
        "detect_all_pairs_spatial_cutoff",
        "emit_cluster_nonbonded_cuda",
        "lower_all_pairs_o_n2_to_o_n",
        "lower_all_pairs_to_edge_graph",
        "plan_cluster_nonbonded",
    }
    assert expected_public.issubset(set(spatial_pkg.__all__))
    assert detect_all_pairs_cutoff is detect_all_pairs_spatial_cutoff
    assert lower_all_pairs_to_edge_graph is lower_all_pairs_o_n2_to_o_n
    assert COULOMB_EV_ANG == pytest.approx(14.39964547842567)


def test_mlip_shims_reexport_exact_same_objects() -> None:
    """Verify zero breaking changes: legacy ``mlip`` shims forward exact objects."""
    cutoff_symbols = (
        "AllPairsCutoffMatch",
        "build_spatial_cell_list_csr",
        "detect_all_pairs_cutoff",
        "detect_all_pairs_spatial_cutoff",
        "lower_all_pairs_o_n2_to_o_n",
        "lower_all_pairs_to_edge_graph",
        "_const_scalar",
        "_const_vec3",
        "_is_pos_broadcast_axis",
    )
    for name in cutoff_symbols:
        assert getattr(mlip_cutoff, name) is getattr(spatial_cutoff, name), (
            f"mlip.spatial_cutoff_lowering.{name} is not identical to "
            f"spatial.cutoff_lowering.{name}"
        )

    for name in (
        "AllPairsCutoffMatch",
        "build_spatial_cell_list_csr",
        "detect_all_pairs_spatial_cutoff",
        "lower_all_pairs_o_n2_to_o_n",
    ):
        assert getattr(mlip_pkg, name) is getattr(spatial_pkg, name)

    cluster_symbols = (
        "COULOMB_EV_ANG",
        "ClusterNonbondedArtifact",
        "ClusterNonbondedPlan",
        "ClusterNonbondedSpec",
        "SiteSpec",
        "_ewald_direct_force_over_r_fn",
        "_ewald_psi_r2_fn",
        "_lj_pair_coeffs",
        "compile_cluster_nonbonded_cuda_bundle",
        "emit_cluster_nonbonded_cuda",
        "plan_cluster_nonbonded",
    )
    for name in cluster_symbols:
        assert getattr(mlip_cluster, name) is getattr(spatial_cluster, name), (
            f"mlip.cluster_nonbonded.{name} is not identical to "
            f"spatial.cluster_nonbonded.{name}"
        )

    for name in (
        "ClusterNonbondedArtifact",
        "ClusterNonbondedPlan",
        "ClusterNonbondedSpec",
        "SiteSpec",
        "compile_cluster_nonbonded_cuda_bundle",
        "emit_cluster_nonbonded_cuda",
        "plan_cluster_nonbonded",
    ):
        assert getattr(mlip_pkg, name) is getattr(spatial_pkg, name)

    # Confirm explicit top-level imported symbols match package attributes.
    assert AllPairsCutoffMatch is mlip_cutoff.AllPairsCutoffMatch
    assert ClusterNonbondedArtifact is mlip_cluster.ClusterNonbondedArtifact
    assert ClusterNonbondedPlan is mlip_cluster.ClusterNonbondedPlan
    assert ClusterNonbondedSpec is mlip_cluster.ClusterNonbondedSpec
    assert SiteSpec is mlip_cluster.SiteSpec
    assert (
        compile_cluster_nonbonded_cuda_bundle
        is mlip_cluster.compile_cluster_nonbonded_cuda_bundle
    )
    assert emit_cluster_nonbonded_cuda is mlip_cluster.emit_cluster_nonbonded_cuda
    assert plan_cluster_nonbonded is mlip_cluster.plan_cluster_nonbonded


def test_spatial_contains_zero_cuda_global_strings() -> None:
    """Verify ``generative_compiler/spatial/`` has zero hand-written CUDA kernel strings."""
    py_files = sorted(SPATIAL_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules under generative_compiler/spatial/"
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        assert "__global__" not in text, (
            f"Found forbidden '__global__' token in {path.relative_to(REPO_ROOT)}"
        )
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "__global__" not in node.value


def test_spatial_import_isolation_and_order_independence() -> None:
    """Verify ``spatial`` imports cleanly in both orders without eagerly pulling ``mlip``."""
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{PYTHON_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(PYTHON_ROOT)
    )

    # Order 1: spatial first -> must not eagerly import mlip, then mlip imports cleanly.
    code_spatial_first = (
        "import sys\n"
        "import generative_compiler.spatial as sp\n"
        "assert 'generative_compiler.mlip' not in sys.modules\n"
        "import generative_compiler.mlip as ml\n"
        "assert sp.detect_all_pairs_cutoff is ml.detect_all_pairs_spatial_cutoff\n"
        "assert sp.plan_cluster_nonbonded is ml.plan_cluster_nonbonded\n"
    )
    proc1 = subprocess.run(
        [sys.executable, "-c", code_spatial_first],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc1.returncode == 0, proc1.stderr

    # Order 2: mlip first -> spatial symbols remain identical.
    code_mlip_first = (
        "import generative_compiler.mlip as ml\n"
        "import generative_compiler.spatial as sp\n"
        "assert sp.lower_all_pairs_to_edge_graph is ml.lower_all_pairs_o_n2_to_o_n\n"
        "assert sp.emit_cluster_nonbonded_cuda is ml.emit_cluster_nonbonded_cuda\n"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", code_mlip_first],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc2.returncode == 0, proc2.stderr


def test_spatial_cutoff_lowering_functional_smoke() -> None:
    """Smoke-test domain-agnostic cutoff detection, edge-graph lowering, and CSR builder."""
    n_pts = 8
    rcut = 3.0
    n_space = IndexSpace(f"_array_extent_{n_pts}", "matrix", n_pts)
    d_space = IndexSpace("_array_extent_3", "matrix", 3)
    i_idx = Index("i", n_space)
    j_idx = Index("j", n_space)
    d_idx = Index("d", d_space)

    pos = input_tensor(
        "pos",
        TensorSpec(
            (i_idx, d_idx), dtype="float64", role="parameter", differentiable=True
        ),
    )
    pos_i = broadcast(pos, (i_idx, j_idx, d_idx), axes=(0, 2))
    pos_j = broadcast(pos, (i_idx, j_idx, d_idx), axes=(1, 2))
    diff = add(pos_j, pos_i, coefficients=(Fraction(1, 1), Fraction(-1, 1)))
    r2 = reduce_sum(multiply(diff, diff), axes=(2,))

    pair2 = (i_idx, j_idx)
    rc2 = broadcast(
        constant(
            (Fraction(rcut * rcut),),
            TensorSpec((), dtype="float64", role="constant"),
        ),
        pair2,
        axes=(),
    )
    one = broadcast(
        constant((Fraction(1, 1),), TensorSpec((), dtype="float64", role="constant")),
        pair2,
        axes=(),
    )
    zero = broadcast(
        constant((Fraction(0, 1),), TensorSpec((), dtype="float64", role="constant")),
        pair2,
        axes=(),
    )
    eps = broadcast(
        constant(
            (Fraction(1, 10**10),),
            TensorSpec((), dtype="float64", role="constant"),
        ),
        pair2,
        axes=(),
    )

    u_lin = add(
        one,
        tensor_ir.divide(r2, rc2),
        coefficients=(Fraction(1, 1), Fraction(-1, 1)),
    )
    u_pair = multiply(u_lin, u_lin)
    mask = tensor_ir.logical_and(
        tensor_ir.compare("greater", r2, eps),
        tensor_ir.compare("less", r2, rc2),
    )
    e_ij = tensor_ir.where(mask, u_pair, zero)
    half = constant((Fraction(1, 2),), TensorSpec((), dtype="float64", role="constant"))
    energy = multiply(half, reduce_sum(e_ij, axes=(0, 1)))
    prog = Program({"energy": energy})

    match = detect_all_pairs_cutoff(prog)
    assert isinstance(match, AllPairsCutoffMatch)
    assert match.rcut == pytest.approx(rcut)
    assert match.is_periodic is False

    rng = np.random.default_rng(1234)
    coords = rng.uniform(0.0, 4.0, size=(n_pts, 3))
    pos_ext, row_ptr, col_idx, _ = build_spatial_cell_list_csr(coords, rcut)
    assert col_idx.size > 0

    traced, spec, lowered_match = lower_all_pairs_to_edge_graph(
        prog,
        trace_n_atoms=n_pts,
        trace_n_edges=int(col_idx.size),
    )
    assert spec.rcut == pytest.approx(rcut)
    assert lowered_match.rcut == pytest.approx(rcut)

    dst_idx = np.repeat(np.arange(n_pts, dtype=np.int64), np.diff(row_ptr))
    edge_vec = pos_ext[col_idx] - pos_ext[dst_idx]
    e_ref = float(execute(prog, {"pos": coords}).outputs["energy"])
    e_got = float(
        execute(
            traced.program,
            {
                **traced.weight_feeds,
                "edge_vec": edge_vec,
                "dst_idx": dst_idx,
                traced.seed_input_name: np.ones((), dtype=np.float64),
            },
        ).outputs["energy"]
    )
    assert e_got == pytest.approx(e_ref, rel=1e-12, abs=1e-12)


def test_spatial_cluster_nonbonded_functional_smoke() -> None:
    """Smoke-test domain-agnostic cluster nonbonded planning and CUDA source emission."""
    lj_spec = ClusterNonbondedSpec(
        name="generic_lj",
        sites=(SiteSpec("P", charge=0.0, sigma=3.405, epsilon=0.010323576),),
        rcut=8.5,
        coul_alpha=0.0,
        disp_lrc=True,
    )
    lj_plan = plan_cluster_nonbonded(lj_spec, n_clusters=512, target="sm_120")
    assert isinstance(lj_plan, ClusterNonbondedPlan)
    assert lj_plan.coulomb_surrogate is None
    assert lj_plan.k_split == 8
    lj_src = emit_cluster_nonbonded_cuda(lj_plan, symbol_prefix="generic_lj_nb")
    assert 'extern "C" int generic_lj_nb_eval(' in lj_src

    water_spec = ClusterNonbondedSpec(
        name="generic_3site",
        sites=(
            SiteSpec("O", charge=-0.8476, sigma=3.16557, epsilon=0.006739),
            SiteSpec("H1", charge=0.4238),
            SiteSpec("H2", charge=0.4238),
        ),
        rcut=10.0,
        coul_alpha=0.3123413274340875,
        max_intra_radius=1.0,
    )
    water_plan = plan_cluster_nonbonded(
        water_spec,
        n_clusters=2400,
        box_h_perp=(90.0, 90.0, 90.0),
        target="sm_120",
    )
    assert water_plan.canon_pbc is True
    assert water_plan.coulomb_surrogate is not None
    water_src = emit_cluster_nonbonded_cuda(water_plan, symbol_prefix="generic_3site")
    assert 'extern "C" int generic_3site_eval(' in water_src
    assert "__fdividef(num, den)" in water_src
