"""Cross-architecture tile matrix-multiply-accumulate (MMA) primitives for ``low_ir``.

Defines portable hardware-neutral MMA tile specifications (:class:`MmaShape`
and :class:`TileMmaSpec`), canonical architecture presets for NVIDIA Ampere+,
AMD CDNA, and Apple Silicon simdgroup matrix units, and a universal pure-IR
fallback lowering (:func:`lower_tile_mma_to_fma_stmts`) into verified
:class:`~generative_compiler.low_ir.ir.ForLoop` +
:class:`~generative_compiler.low_ir.ir.FmaOp` statements.

This module is strictly stdlib-only (no NumPy, PyTorch, JAX, or GPU runtime).
"""

from __future__ import annotations

from dataclasses import dataclass

from .ir import (
    Assign,
    BinaryOp,
    BufferParam,
    CastOp,
    Comment,
    Const,
    DeclVar,
    Expr,
    FmaOp,
    ForLoop,
    KernelFunc,
    KernelParam,
    Let,
    Load,
    MathCall,
    MemSpace,
    ScalarParam,
    ScalarType,
    SelectOp,
    Stmt,
    Store,
    UnaryOp,
    Var,
    VectorLoad,
)
from .passes import optimize_kernel
from .verify import verify_kernel


@dataclass(frozen=True)
class MmaShape:
    """Hardware or tile-level matrix multiply shape ``(m, n, k)`` and operand dtypes.

    Represents the tile accumulation ``C[m, n] += A[m, k] @ B[k, n]`` where
    ``A`` has element type ``a_dtype``, ``B`` has element type ``b_dtype``,
    and ``C`` accumulates in ``acc_dtype``.
    """

    m: int
    n: int
    k: int
    a_dtype: ScalarType
    b_dtype: ScalarType
    acc_dtype: ScalarType

    def __post_init__(self) -> None:
        if self.m <= 0 or self.n <= 0 or self.k <= 0:
            raise ValueError(
                f"MmaShape dimensions must be positive, got ({self.m}, {self.n}, {self.k})"
            )


# ---------------------------------------------------------------------------
# Standard Hardware MMA Presets
# ---------------------------------------------------------------------------

# NVIDIA Ampere+ Tensor Core mma.sync.aligned.m16n8k16 (FP16 / BF16 -> FP32).
MMA_CUDA_SM80_F16 = MmaShape(
    m=16, n=8, k=16, a_dtype="f16", b_dtype="f16", acc_dtype="f32"
)
MMA_CUDA_SM80_BF16 = MmaShape(
    m=16, n=8, k=16, a_dtype="bf16", b_dtype="bf16", acc_dtype="f32"
)
# NVIDIA Ampere+ Tensor Core mma.sync.aligned.m16n8k8 (TF32 stored as f32 -> f32).
MMA_CUDA_SM80_TF32 = MmaShape(
    m=16, n=8, k=8, a_dtype="f32", b_dtype="f32", acc_dtype="f32"
)
# AMD CDNA Matrix Core MFMA v_mfma_f32_16x16x16f16 (FP16 -> FP32).
MMA_HIP_CDNA_F16 = MmaShape(
    m=16, n=16, k=16, a_dtype="f16", b_dtype="f16", acc_dtype="f32"
)
# Apple Silicon Metal simdgroup_matrix 8x8x8 (FP16 -> FP32 and FP32 -> FP32).
MMA_METAL_SIMDGROUP_F16 = MmaShape(
    m=8, n=8, k=8, a_dtype="f16", b_dtype="f16", acc_dtype="f32"
)
MMA_METAL_SIMDGROUP_F32 = MmaShape(
    m=8, n=8, k=8, a_dtype="f32", b_dtype="f32", acc_dtype="f32"
)


_ZERO_I64: Expr = Const(0, "i64")


@dataclass(frozen=True)
class TileMmaSpec:
    """Specification of a tile-level matrix multiply ``C_tile += A_tile @ B_tile``.

    Row-major indexing is used for all three operands:
    - ``A[(tile_m + mi) * lda + (tile_k + ki)]``
    - ``B[(tile_k + ki) * ldb + (tile_n + ni)]``
    - ``C[(tile_m + mi) * ldc + (tile_n + ni)]``

    When ``lda``, ``ldb``, or ``ldc`` are omitted, they default to tightly
    packed tile strides (``shape.k``, ``shape.n``, and ``shape.n`` respectively).
    """

    a_buf: str
    b_buf: str
    c_buf: str
    shape: MmaShape
    lda: Expr | None = None
    ldb: Expr | None = None
    ldc: Expr | None = None
    tile_m: Expr = _ZERO_I64
    tile_n: Expr = _ZERO_I64
    tile_k: Expr = _ZERO_I64
    a_memspace: MemSpace = "global"
    b_memspace: MemSpace = "global"
    c_memspace: MemSpace = "global"
    unroll_k: bool = True
    var_prefix: str = "_mma"

    def __post_init__(self) -> None:
        if not self.a_buf or not self.b_buf or not self.c_buf:
            raise ValueError("a_buf, b_buf, and c_buf must be non-empty buffer names")
        if not self.var_prefix:
            raise ValueError("var_prefix must be non-empty")


def _as_i64(expr: Expr) -> Expr:
    """Ensure an index expression has ``i64`` type for address arithmetic."""
    if expr.dtype == "i64":
        return expr
    return CastOp(expr, "i64")


def _collect_typed_vars(expr: Expr, out: dict[str, ScalarType]) -> None:
    """Collect free ``Var`` references with their dtypes in deterministic order."""
    if isinstance(expr, Var):
        if expr.name not in out:
            out[expr.name] = expr.dtype
        return
    if isinstance(expr, UnaryOp):
        _collect_typed_vars(expr.operand, out)
    elif isinstance(expr, CastOp):
        _collect_typed_vars(expr.value, out)
    elif isinstance(expr, BinaryOp):
        _collect_typed_vars(expr.lhs, out)
        _collect_typed_vars(expr.rhs, out)
    elif isinstance(expr, FmaOp):
        _collect_typed_vars(expr.a, out)
        _collect_typed_vars(expr.b, out)
        _collect_typed_vars(expr.c, out)
    elif isinstance(expr, SelectOp):
        _collect_typed_vars(expr.cond, out)
        _collect_typed_vars(expr.true_val, out)
        _collect_typed_vars(expr.false_val, out)
    elif isinstance(expr, MathCall):
        for arg in expr.args:
            _collect_typed_vars(arg, out)
    elif isinstance(expr, (Load, VectorLoad)):
        _collect_typed_vars(expr.index, out)


def lower_tile_mma_to_fma_stmts(spec: TileMmaSpec) -> tuple[Stmt, ...]:
    """Lower ``spec`` into universal scalar ``ForLoop`` + ``FmaOp`` statements.

    This fallback lowering relies solely on standard ``low_ir`` loops, loads,
    stores, casts, and :class:`FmaOp`, so the resulting statements execute
    identically on every backend (CUDA, HIP, Metal, WGSL, and CPU C++17).
    """
    shape = spec.shape
    pfx = spec.var_prefix
    lda = _as_i64(Const(shape.k, "i64") if spec.lda is None else spec.lda)
    ldb = _as_i64(Const(shape.n, "i64") if spec.ldb is None else spec.ldb)
    ldc = _as_i64(Const(shape.n, "i64") if spec.ldc is None else spec.ldc)
    tile_m = _as_i64(spec.tile_m)
    tile_n = _as_i64(spec.tile_n)
    tile_k = _as_i64(spec.tile_k)

    mi_name = f"{pfx}_m"
    ni_name = f"{pfx}_n"
    ki_name = f"{pfx}_k"
    row_name = f"{pfx}_row"
    col_name = f"{pfx}_col"
    a_row_base = f"{pfx}_a_row_base"
    c_row_base = f"{pfx}_c_row_base"
    c_idx_name = f"{pfx}_c_idx"
    acc_name = f"{pfx}_acc"
    a_val_name = f"{pfx}_a_val"
    b_val_name = f"{pfx}_b_val"

    k_coord = BinaryOp("+", tile_k, Var(ki_name, "i64"), "i64")
    a_idx = BinaryOp("+", Var(a_row_base, "i64"), k_coord, "i64")
    b_idx = BinaryOp(
        "+",
        BinaryOp("*", k_coord, ldb, "i64"),
        Var(col_name, "i64"),
        "i64",
    )

    a_load: Expr = Load(
        spec.a_buf,
        a_idx,
        shape.a_dtype,
        readonly_cache=(spec.a_memspace == "global"),
        memspace=spec.a_memspace,
    )
    if shape.a_dtype != shape.acc_dtype:
        a_load = CastOp(a_load, shape.acc_dtype)

    b_load: Expr = Load(
        spec.b_buf,
        b_idx,
        shape.b_dtype,
        readonly_cache=(spec.b_memspace == "global"),
        memspace=spec.b_memspace,
    )
    if shape.b_dtype != shape.acc_dtype:
        b_load = CastOp(b_load, shape.acc_dtype)

    k_loop = ForLoop(
        var=ki_name,
        start=Const(0, "i64"),
        stop=Const(shape.k, "i64"),
        step=Const(1, "i64"),
        var_dtype="i64",
        unroll=True if spec.unroll_k else None,
        body=(
            Let(a_val_name, shape.acc_dtype, a_load),
            Let(b_val_name, shape.acc_dtype, b_load),
            Assign(
                acc_name,
                FmaOp(
                    Var(a_val_name, shape.acc_dtype),
                    Var(b_val_name, shape.acc_dtype),
                    Var(acc_name, shape.acc_dtype),
                    shape.acc_dtype,
                ),
            ),
        ),
    )

    n_loop = ForLoop(
        var=ni_name,
        start=Const(0, "i64"),
        stop=Const(shape.n, "i64"),
        step=Const(1, "i64"),
        var_dtype="i64",
        body=(
            Let(col_name, "i64", BinaryOp("+", tile_n, Var(ni_name, "i64"), "i64")),
            Let(
                c_idx_name,
                "i64",
                BinaryOp("+", Var(c_row_base, "i64"), Var(col_name, "i64"), "i64"),
            ),
            DeclVar(
                acc_name,
                shape.acc_dtype,
                Load(
                    spec.c_buf,
                    Var(c_idx_name, "i64"),
                    shape.acc_dtype,
                    memspace=spec.c_memspace,
                ),
            ),
            k_loop,
            Store(
                spec.c_buf,
                Var(c_idx_name, "i64"),
                Var(acc_name, shape.acc_dtype),
                memspace=spec.c_memspace,
            ),
        ),
    )

    m_loop = ForLoop(
        var=mi_name,
        start=Const(0, "i64"),
        stop=Const(shape.m, "i64"),
        step=Const(1, "i64"),
        var_dtype="i64",
        body=(
            Let(row_name, "i64", BinaryOp("+", tile_m, Var(mi_name, "i64"), "i64")),
            Let(a_row_base, "i64", BinaryOp("*", Var(row_name, "i64"), lda, "i64")),
            Let(c_row_base, "i64", BinaryOp("*", Var(row_name, "i64"), ldc, "i64")),
            n_loop,
        ),
    )

    return (m_loop,)


def build_tile_mma_kernel(
    name: str,
    spec: TileMmaSpec,
    *,
    use_native_mma_hint: bool = False,
) -> KernelFunc:
    """Build a verified, optimized ``KernelFunc`` for a tile MMA operation.

    Global buffers ``a_buf``, ``b_buf``, and ``c_buf`` are exposed as kernel
    :class:`BufferParam`s (deduplicated if two operands alias the same buffer),
    followed by any free scalar variables referenced in ``lda``, ``ldb``,
    ``ldc``, ``tile_m``, ``tile_n``, or ``tile_k``.
    """
    if "shared" in (spec.a_memspace, spec.b_memspace, spec.c_memspace):
        raise ValueError(
            "build_tile_mma_kernel requires global operand buffers; use "
            "lower_tile_mma_to_fma_stmts directly inside a shared-memory kernel"
        )

    # Deduplicate buffer parameters while preserving deterministic operand order.
    buf_specs: dict[str, tuple[ScalarType, bool]] = {}
    operand_specs: tuple[tuple[str, ScalarType, bool], ...] = (
        (spec.a_buf, spec.shape.a_dtype, True),
        (spec.b_buf, spec.shape.b_dtype, True),
        (spec.c_buf, spec.shape.acc_dtype, False),
    )
    for bname, bdt, is_ro in operand_specs:
        prev = buf_specs.get(bname)
        if prev is None:
            buf_specs[bname] = (bdt, is_ro)
        else:
            if prev[0] != bdt:
                raise ValueError(
                    f"aliased buffer {bname!r} has conflicting dtypes {prev[0]!r} vs {bdt!r}"
                )
            buf_specs[bname] = (prev[0], prev[1] and is_ro)

    params: list[KernelParam] = [
        BufferParam(bname, bdt, readonly=is_ro, restrict=(len(buf_specs) == 3))
        for bname, (bdt, is_ro) in buf_specs.items()
    ]

    free_scalars: dict[str, ScalarType] = {}
    for maybe_expr in (
        spec.lda,
        spec.ldb,
        spec.ldc,
        spec.tile_m,
        spec.tile_n,
        spec.tile_k,
    ):
        if maybe_expr is not None:
            _collect_typed_vars(maybe_expr, free_scalars)

    for sname, sdt in free_scalars.items():
        if sname in buf_specs:
            raise ValueError(
                f"scalar coordinate variable {sname!r} collides with buffer parameter"
            )
        params.append(ScalarParam(sname, sdt))

    stmts = lower_tile_mma_to_fma_stmts(spec)
    if use_native_mma_hint:
        shape = spec.shape
        hint = Comment(
            f"mma_hint: tile={shape.m}x{shape.n}x{shape.k} "
            f"dtypes=({shape.a_dtype},{shape.b_dtype})->{shape.acc_dtype}"
        )
        stmts = (hint, *stmts)

    kernel = KernelFunc(
        name=name,
        params=tuple(params),
        body=stmts,
        workgroup_size=(1, 1, 1),
        doc=(
            f"Tile MMA {spec.shape.m}x{spec.shape.n}x{spec.shape.k} "
            f"({spec.shape.a_dtype}*{spec.shape.b_dtype}+{spec.shape.acc_dtype})"
        ),
    )
    verify_kernel(kernel)
    opt_kernel, _ = optimize_kernel(kernel)
    verify_kernel(opt_kernel)
    return opt_kernel
