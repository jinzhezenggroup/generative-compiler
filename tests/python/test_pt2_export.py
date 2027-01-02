"""Tests for zero-PyTorch ``generative_compiler.pt2_export`` frontend."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from generative_compiler.pt2_export import (
    Pt2Archive,
    compile_pt2_function,
    find_entry_by_suffix,
    inspect_pt2_archive,
    inspect_unsupported_ops,
    load_pt2_archive,
    lower_pt2_to_tensor_ir,
    normalize_aten_target,
    trace_pt2_edge_mlip,
    validate_relative_zip_subpath,
)
from generative_compiler.pt2_export.archive import Pt2TensorMeta, _decode_raw_tensor
from generative_compiler.tensor import compile_dynamic_program, execute
from generative_compiler.tensor.native_jit import compile_and_load

torch = pytest.importorskip("torch")


def _export_to_pt2(
    module: torch.nn.Module,
    example_args: tuple[torch.Tensor, ...],
    out_path: Path,
    *,
    dynamic_shapes: tuple[object, ...] | None = None,
    extra_files: dict[str, str] | None = None,
) -> Path:
    module.eval()
    ep = torch.export.export(module, example_args, dynamic_shapes=dynamic_shapes)
    torch.export.save(ep, str(out_path), extra_files=extra_files)
    return out_path


def test_archive_classification_variants(tmp_path: Path) -> None:
    aoti_path = tmp_path / "pure_aoti.pt2"
    with zipfile.ZipFile(aoti_path, "w") as zf:
        zf.writestr("model/archive_format", "pt2")
        zf.writestr("model/archive_version", "0")
        zf.writestr("model/data/aotinductor/model/abc.wrapper.so", b"\x7fELF")
        zf.writestr(
            "model/data/aotinductor/model/abc.wrapper_metadata.json",
            json.dumps({"AOTI_DEVICE_KEY": "cuda"}),
        )
        zf.writestr(
            "model/extra/metadata.json",
            json.dumps({"rcut": 6.0, "type_map": ["O", "H"]}),
        )
    info = inspect_pt2_archive(aoti_path)
    assert info.kind == "aoti"
    assert not info.has_exported_program
    assert info.has_aoti
    assert not info.has_deepmd_dpmodel
    assert info.has_deepmd_metadata
    assert info.aoti_device_key == "cuda"

    hybrid_path = tmp_path / "hybrid.pt2"
    with zipfile.ZipFile(hybrid_path, "w") as zf:
        zf.writestr("model/data/aotinductor/model/abc.wrapper.so", b"\x7fELF")
        zf.writestr(
            "model/data/aotinductor/model/abc.wrapper_metadata.json",
            json.dumps({"AOTI_DEVICE_KEY": "cpu"}),
        )
        zf.writestr("model/extra/model.json", json.dumps({"model": {}}))
        zf.writestr("model/extra/metadata.json", json.dumps({"rcut": 5.0}))
    hinfo = inspect_pt2_archive(hybrid_path)
    assert hinfo.kind == "deepmd_pt2_hybrid"
    assert hinfo.has_deepmd_dpmodel and hinfo.has_aoti
    assert hinfo.aoti_device_key == "cpu"

    with pytest.raises(ValueError, match="AOTInductor"):
        load_pt2_archive(aoti_path)


def test_raw_tensor_decoding_and_validation() -> None:
    buf = np.arange(20, dtype="<f4").tobytes()
    meta = Pt2TensorMeta(
        dtype_code=7,
        dtype_name="float32",
        sizes=(2, 3),
        strides=(1, 2),
        storage_offset=4,
    )
    arr = _decode_raw_tensor(buf, meta, byteorder="little")
    expected = np.array([[4, 6, 8], [5, 7, 9]], dtype=np.float32)
    np.testing.assert_array_equal(arr, expected)

    vals = [1.25, -3.5, 42.0]
    be_bytes = struct.pack(">3d", *vals)
    be_meta = Pt2TensorMeta(
        dtype_code=8, dtype_name="float64", sizes=(3,), strides=(1,), storage_offset=0
    )
    np.testing.assert_allclose(
        _decode_raw_tensor(be_bytes, be_meta, byteorder="big"), vals
    )

    f32_ref = np.array([1.5, -2.25, 0.0, 3.5], dtype=np.float32)
    bf16_u16 = np.right_shift(f32_ref.view(np.uint32), np.uint32(16)).astype("<u2")
    bf_meta = Pt2TensorMeta(
        dtype_code=13, dtype_name="bfloat16", sizes=(4,), strides=(1,), storage_offset=0
    )
    np.testing.assert_allclose(
        _decode_raw_tensor(bf16_u16.tobytes(), bf_meta, byteorder="little"),
        f32_ref,
        rtol=0,
        atol=0,
    )

    # Validation edge cases must fail closed
    with pytest.raises(ValueError, match="exceeds raw buffer length"):
        _decode_raw_tensor(
            buf,
            Pt2TensorMeta(
                dtype_code=7,
                dtype_name="float32",
                sizes=(10,),
                strides=(2,),
                storage_offset=5,
            ),
        )
    with pytest.raises(ValueError, match="negative dimension"):
        _decode_raw_tensor(
            buf,
            Pt2TensorMeta(
                dtype_code=7,
                dtype_name="float32",
                sizes=(-1, 4),
                strides=(),
                storage_offset=0,
            ),
        )
    with pytest.raises(ValueError, match="non-concrete symbolic storage_offset"):
        _decode_raw_tensor(
            buf,
            Pt2TensorMeta(
                dtype_code=7,
                dtype_name="float32",
                sizes=(2,),
                strides=(1,),
                storage_offset="s0",
            ),
        )
    with pytest.raises(ValueError, match="strides length"):
        _decode_raw_tensor(
            buf,
            Pt2TensorMeta(
                dtype_code=7,
                dtype_name="float32",
                sizes=(2, 2),
                strides=(1,),
                storage_offset=0,
            ),
        )


def test_pickle_and_traversal_entries_rejected(tmp_path: Path) -> None:
    empty_model = json.dumps(
        {
            "graph_module": {
                "graph": {
                    "inputs": [],
                    "nodes": [],
                    "outputs": [],
                    "tensor_values": {},
                },
                "signature": {"input_specs": [], "output_specs": []},
            }
        }
    )

    p = tmp_path / "pickled.pt2"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("m/models/model.json", empty_model)
        zf.writestr(
            "m/data/weights/model_weights_config.json",
            json.dumps(
                {
                    "config": {
                        "w": {
                            "path_name": "weight_0",
                            "use_pickle": True,
                            "tensor_meta": {
                                "dtype": 7,
                                "sizes": [{"as_int": 2}],
                                "strides": [{"as_int": 1}],
                                "storage_offset": {"as_int": 0},
                            },
                        }
                    }
                }
            ),
        )
    with pytest.raises(ValueError, match="use_pickle"):
        load_pt2_archive(p)

    # Path traversal in path_name must fail closed
    trav = tmp_path / "traversal.pt2"
    with zipfile.ZipFile(trav, "w") as zf:
        zf.writestr("m/models/model.json", empty_model)
        zf.writestr("m/secret.bin", b"\x00" * 16)
        zf.writestr(
            "m/data/weights/model_weights_config.json",
            json.dumps(
                {
                    "config": {
                        "w": {
                            "path_name": "../../secret.bin",
                            "use_pickle": False,
                            "tensor_meta": {
                                "dtype": 7,
                                "sizes": [{"as_int": 2}],
                                "strides": [{"as_int": 1}],
                                "storage_offset": {"as_int": 0},
                            },
                        }
                    }
                }
            ),
        )
    with pytest.raises(ValueError, match="Unsafe traversal"):
        load_pt2_archive(trav)

    # Legacy PyTorch 2.4-2.5 pickle archive must fail with actionable error
    legacy = tmp_path / "legacy.pt2"
    with zipfile.ZipFile(legacy, "w") as zf:
        zf.writestr("m/models/model.json", empty_model)
        zf.writestr("m/serialized_state_dict.pt", b"PK\x03\x04")
    with pytest.raises(ValueError, match="legacy pickle"):
        load_pt2_archive(legacy)


def test_compile_pt2_function_rich_ops_and_regression_fixes(tmp_path: Path) -> None:
    torch.manual_seed(0)

    class RichNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(4, 6)
            self.ln = torch.nn.LayerNorm(6)
            self.fc1 = torch.nn.Linear(6, 8)
            self.fc2 = torch.nn.Linear(4, 3)
            self.register_buffer("bias_buf", torch.linspace(-0.2, 0.3, 6))

        def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            h = self.ln(x + self.emb(idx) + self.bias_buf)
            z = torch.nn.functional.gelu(self.fc1(h))
            a, b = torch.split(z, [4, 4], dim=-1)
            m = torch.nn.functional.silu(a) * torch.sigmoid(b)
            # Exercise narrow with negative start, negative-pad crop, atan, sign, max.values, copy_
            cropped = torch.nn.functional.pad(m, (-1, 1), mode="constant", value=0.25)
            narr = cropped.narrow(-1, -4, 4)
            buf = torch.zeros_like(narr)
            buf.copy_(torch.atan(narr) + 0.1 * torch.sign(narr))
            logits = self.fc2(buf)
            mx = logits.max(dim=-1).values
            return torch.softmax(logits, dim=-1).sum(dim=0) + mx.mean()

    model = RichNet().eval()
    x_ex = torch.randn(5, 6, dtype=torch.float32)
    idx_ex = torch.tensor([0, 1, 2, 3, 1], dtype=torch.long)
    pt2_path = _export_to_pt2(model, (x_ex, idx_ex), tmp_path / "rich.pt2")

    assert inspect_pt2_archive(pt2_path).kind == "exported_program"
    assert inspect_unsupported_ops(pt2_path) == []

    fn = compile_pt2_function(pt2_path, (x_ex.numpy(), idx_ex.numpy()), backend="cpu")

    x_test = torch.randn(5, 6, dtype=torch.float32)
    idx_test = torch.tensor([3, 2, 1, 0, 2], dtype=torch.long)
    with torch.no_grad():
        ref = model(x_test, idx_test).numpy()
    got = fn(x_test.numpy(), idx_test.numpy())
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)

    # Verify float32 purity: atan and sign must NOT leak float64 nodes into float32 programs
    prog = cast("Any", fn)._generative_compiler_program
    f64_nodes = [nd for nd in prog.live_nodes if nd.spec.dtype == "float64"]
    assert f64_nodes == [], f"Unexpected float64 leak in float32 graph: {f64_nodes}"


def test_operator_normalization_and_fail_closed_ops(tmp_path: Path) -> None:
    assert normalize_aten_target("_operator.mul") == "operator.mul"
    assert normalize_aten_target("_operator.getitem") == "operator.getitem"
    assert normalize_aten_target("torch.ops.aten.sin.default") == "aten.sin"

    class Simple(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sin(x) + 1.0

    pt2_path = _export_to_pt2(Simple(), (torch.randn(4),), tmp_path / "simple.pt2")
    archive = load_pt2_archive(pt2_path)

    fn = compile_pt2_function(
        archive,
        (np.zeros(4, dtype=np.float32),),
        backend="cpu",
        custom_op_handlers={
            "aten.sin": lambda low, node, args, by_name: (
                low.as_symbolic(by_name["self"]) * 2.0
            )
        },
    )
    x = np.array([1.0, 2.0, -3.0, 0.5], dtype=np.float32)
    np.testing.assert_allclose(fn(x), 2.0 * x + 1.0, rtol=1e-5, atol=1e-6)

    # Non-uniform 2D scatter_add must fail closed rather than silently slicing column 0
    class NonUniformScatter(torch.nn.Module):
        def forward(self, src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            dst = torch.zeros(4, 2, dtype=src.dtype)
            return dst.scatter_add(0, idx, src)

    sc_path = _export_to_pt2(
        NonUniformScatter(),
        (torch.randn(3, 2), torch.tensor([[0, 1], [1, 2], [2, 3]])),
        tmp_path / "nonuniform_scatter.pt2",
    )
    with pytest.raises(NotImplementedError, match="scatter_add"):
        lower_pt2_to_tensor_ir(sc_path, [((3, 2), "float32"), ((3, 2), "int64")])

    # Integer bitwise_and must fail closed rather than silently casting to bool
    class IntBitwise(torch.nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a & b

    bw_path = _export_to_pt2(
        IntBitwise(),
        (torch.tensor([3, 5]), torch.tensor([1, 7])),
        tmp_path / "int_bitwise.pt2",
    )
    with pytest.raises(NotImplementedError, match="bitwise_and|__and__"):
        lower_pt2_to_tensor_ir(bw_path, [((2,), "int64"), ((2,), "int64")])

    # Synthetic archive with an unknown custom op triggers preflight detection
    bad_path = tmp_path / "bad_op.pt2"
    with zipfile.ZipFile(pt2_path, "r") as zin, zipfile.ZipFile(bad_path, "w") as zout:
        for name in zin.namelist():
            data = zin.read(name)
            if name.endswith("models/model.json"):
                doc = json.loads(data.decode("utf-8"))
                doc["graph_module"]["graph"]["nodes"][0]["target"] = (
                    "torch.ops.my_custom.fancy_kernel.default"
                )
                data = json.dumps(doc).encode("utf-8")
            zout.writestr(name, data)
    assert inspect_unsupported_ops(bad_path) == [
        "torch.ops.my_custom.fancy_kernel.default"
    ]
    assert (
        inspect_unsupported_ops(
            bad_path,
            custom_op_handlers={"my_custom.fancy_kernel": lambda *a: a[2][0]},
        )
        == []
    )


def test_trace_pt2_edge_mlip_true_dynamic_compiled_and_zero_torch_subprocess(
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)

    class EdgePairMLIP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(2, 4)
            # Static hidden dim = 7 intentionally matches default trace_n_atoms=7
            # to prove static-dim collisions never hijack dynamic SymDim 'N'!
            self.lin1 = torch.nn.Linear(5, 7)
            self.lin2 = torch.nn.Linear(7, 1)

        def forward(
            self,
            edge_vec: torch.Tensor,
            dst_idx: torch.Tensor,
            src_idx: torch.Tensor,
            dst_type: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            r2 = (edge_vec * edge_vec).sum(dim=-1, keepdim=True)
            r = torch.sqrt(r2 + 1e-6)
            rc = 5.0
            smooth = torch.clamp(1.0 - r / rc, min=0.0)
            env = smooth * smooth
            h_dst = self.emb(dst_type)[dst_idx]
            h_src = self.emb(dst_type)[src_idx]
            feat = torch.cat([r, h_dst + h_src], dim=-1)
            # Static zero buffer of size 7 must remain static, NOT bind to N!
            h = torch.tanh(self.lin1(feat) + torch.zeros((7,), dtype=edge_vec.dtype))
            # Dynamic variance over edges exercises non-static Bessel denom
            scale = 1.0 + 0.01 * h.var(dim=0, unbiased=True).mean()
            e_edge = self.lin2(h).squeeze(-1) * env.squeeze(-1) * scale
            n = dst_type.shape[0]
            # Uniformly broadcast 1D index scatter_add onto (N, 2)
            atom_acc = torch.zeros((n, 2), dtype=edge_vec.dtype, device=edge_vec.device)
            idx_2d = dst_idx.unsqueeze(-1).expand(-1, 2)
            src_2d = torch.stack([e_edge, 0.5 * e_edge], dim=-1)
            atom_acc = atom_acc.scatter_add(0, idx_2d, src_2d)
            atom_e = atom_acc[:, 0]
            return atom_e.sum(), atom_e

    model = EdgePairMLIP().eval()
    ev0 = torch.randn(9, 3, dtype=torch.float32)
    di0 = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 0], dtype=torch.long)
    si0 = torch.tensor([1, 2, 0, 3, 0, 3, 1, 2, 3], dtype=torch.long)
    dt0 = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    E_dim = torch.export.Dim("E", min=2)
    N_dim = torch.export.Dim("N", min=2)

    pt2_path = _export_to_pt2(
        model,
        (ev0, di0, si0, dt0),
        tmp_path / "edge_mlip.pt2",
        dynamic_shapes=({0: E_dim}, {0: E_dim}, {0: E_dim}, {0: N_dim}),
        extra_files={
            "metadata.json": json.dumps({"rcut": 5.0, "type_map": ["O", "H"]})
        },
    )

    # Auto-selected trace dimensions must avoid static hidden width 7!
    traced, spec = trace_pt2_edge_mlip(
        pt2_path,
        edge_dtype="float64",
    )
    assert spec.rcut == pytest.approx(5.0)
    assert spec.type_map == ("O", "H")
    assert isinstance(traced.weight_feeds, dict) and len(traced.weight_feeds) >= 3
    assert "N" in traced.symbol_order and "E" in traced.symbol_order

    # Compile truly dynamic native CPU codegen and evaluate at a DIFFERENT (N=13, E=29)!
    dyn_art = compile_dynamic_program(
        traced.program,
        backend="cpu",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
    )
    assert len(dyn_art.cpp_source) > 100

    # Verify numerical parity on the traced interpreter AND on compiled dynamic JIT at (N=13, E=29)!
    in_nodes = {
        nd.attrs["name"]: nd for nd in traced.program.live_nodes if nd.op == "input"
    }
    n_traced = int(in_nodes["dst_type"].spec.shape[0])
    e_traced = int(in_nodes["edge_vec"].spec.shape[0])
    assert n_traced != 7, "Auto-selected trace_n_atoms must avoid static hidden width 7"

    rng = np.random.default_rng(7)
    ev_np = rng.uniform(-1.5, 1.5, size=(e_traced, 3)).astype(np.float64)
    di_np = rng.integers(0, n_traced, size=(e_traced,), dtype=np.int64)
    si_np = rng.integers(0, n_traced, size=(e_traced,), dtype=np.int64)
    dt_np = rng.integers(0, 2, size=(n_traced,), dtype=np.int64)

    model_f64 = model.double()
    ev_t = torch.tensor(ev_np, dtype=torch.float64, requires_grad=True)
    e_ref, atom_e_ref = model_f64(
        ev_t, torch.tensor(di_np), torch.tensor(si_np), torch.tensor(dt_np)
    )
    e_ref.backward()
    assert ev_t.grad is not None
    edge_grad_ref = ev_t.grad.numpy()

    feeds = {
        **traced.weight_feeds,
        "edge_vec": ev_np,
        "dst_idx": di_np,
        "src_idx": si_np,
        "dst_type": dt_np,
        traced.seed_input_name: np.asarray(1.0, dtype=np.float64),
    }
    res = execute(traced.program, feeds).outputs
    np.testing.assert_allclose(res["energy"], e_ref.item(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        res["atom_energy"], atom_e_ref.detach().numpy(), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(res["edge_grad"], edge_grad_ref, rtol=1e-5, atol=1e-5)

    # Also compile & execute a genuinely DIFFERENT dynamic shape (N=13, E=29) via native CPU JIT!
    runner = compile_and_load(
        traced.program,
        backend="cpu",
        weight_feeds=dict(traced.weight_feeds),
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
    )
    ev2 = rng.uniform(-1.5, 1.5, size=(29, 3)).astype(np.float64)
    di2 = rng.integers(0, 13, size=(29,), dtype=np.int64)
    si2 = rng.integers(0, 13, size=(29,), dtype=np.int64)
    dt2 = rng.integers(0, 2, size=(13,), dtype=np.int64)

    ev2_t = torch.tensor(ev2, dtype=torch.float64, requires_grad=True)
    e2_ref, ae2_ref = model_f64(
        ev2_t, torch.tensor(di2), torch.tensor(si2), torch.tensor(dt2)
    )
    e2_ref.backward()
    assert ev2_t.grad is not None

    jit_out = runner.run(
        {
            "edge_vec": ev2,
            "dst_idx": di2,
            "src_idx": si2,
            "dst_type": dt2,
            traced.seed_input_name: np.asarray(1.0, dtype=np.float64),
        }
    )
    np.testing.assert_allclose(jit_out["energy"], e2_ref.item(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        jit_out["atom_energy"], ae2_ref.detach().numpy(), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        jit_out["edge_grad"], ev2_t.grad.numpy(), rtol=1e-5, atol=1e-5
    )

    # Subprocess proof: archive inspection helpers stay NumPy-free AND lowering needs zero torch!
    repo_py = str(Path(__file__).resolve().parents[2] / "python")
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from generative_compiler.pt2_export import (\n"
        "    find_entry_by_suffix,\n"
        "    inspect_pt2_archive,\n"
        "    validate_relative_zip_subpath,\n"
        ")\n"
        "assert 'numpy' not in sys.modules, 'archive helpers must stay NumPy-free'\n"
        "assert find_entry_by_suffix(['m/extra/metadata.json'], 'extra/metadata.json') == 'm/extra/metadata.json'\n"
        "assert validate_relative_zip_subpath('data/aoti/model.so') == 'data/aoti/model.so'\n"
        f"p = {str(pt2_path)!r}\n"
        "assert inspect_pt2_archive(p).kind == 'exported_program'\n"
        "from generative_compiler.pt2_export import load_pt2_archive, trace_pt2_edge_mlip\n"
        "arc = load_pt2_archive(p)\n"
        "traced, spec = trace_pt2_edge_mlip(arc, edge_dtype='float32')\n"
        "assert spec.rcut == 5.0 and spec.type_map == ('O', 'H')\n"
        "assert 'edge_grad' in traced.program.outputs\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{repo_py}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else repo_py
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"Zero-torch subprocess failed:\n{proc.stderr}"


def test_lower_pt2_to_tensor_ir_direct(tmp_path: Path) -> None:
    class AddScale(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([2.0, -1.0, 0.5]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x * self.w).sum()

    pt2_path = _export_to_pt2(AddScale(), (torch.randn(3),), tmp_path / "addscale.pt2")
    tr, outs = lower_pt2_to_tensor_ir(pt2_path, [((3,), "float32")])
    assert len(outs) == 1
    assert isinstance(load_pt2_archive(pt2_path), Pt2Archive)
    assert len(tr.weights) >= 1


def test_public_pt2_archive_path_helpers() -> None:
    names = ["model/extra/metadata.json", "model/data/weights/w0"]
    assert (
        find_entry_by_suffix(names, "extra/metadata.json")
        == "model/extra/metadata.json"
    )
    assert find_entry_by_suffix(names, "extra/missing.json") is None
    assert validate_relative_zip_subpath("data/weights/w0") == "data/weights/w0"
    for bad in ("../escape", "/abs/path", "win\\sep", "bad\x00name", ""):
        with pytest.raises(ValueError):
            validate_relative_zip_subpath(bad)
