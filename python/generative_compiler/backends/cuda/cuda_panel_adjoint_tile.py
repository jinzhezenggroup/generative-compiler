"""Target-parameterized shared-memory schedule for batched matrix-panel adjoint tiles.

Accelerates weighted 3-operand bilinear/adjoint contractions of the general form::

    out[row, col] = sum_k weight[row] * panel[row, k] * matrix[col, k]   (or matrix[k, col])

across batched right-hand-side lanes (``rights``), reusing bank-conflict-padded
shared-memory tiles for both the ``(col, col)`` square matrix and the
``(row, col)`` panel without rewriting summation order.

Works for any distinct ``(row_space, col_space)`` index-space pair (for example
``("batch", "feature")``, ``("sample", "basis")``, or quantum-chemistry
``("point", "ao")``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...tensor.affine_passes import AffineTargetConfig

if TYPE_CHECKING:
    from ...ir.ir import Node


_DEFAULT_TARGET = AffineTargetConfig()


def emit_panel_adjoint_tile_support(
    target: AffineTargetConfig = _DEFAULT_TARGET,
    *,
    row_extent_field: str = "points",
    col_extent_field: str = "nao",
) -> str:
    """Emit shared-memory batched matrix-panel adjoint tile helpers sized from ``target``."""
    return f"""
// One warp per (row block, lane), with one output column per lane.
inline constexpr unsigned panel_tile_rows = {target.panel_tile_rows}, panel_tile_inner = {target.panel_tile_inner};
inline constexpr unsigned panel_tile_points = {target.panel_tile_points}, panel_tile_lanes = {target.panel_tile_lanes};
inline constexpr unsigned panel_tile_threads = panel_tile_rows * panel_tile_points * panel_tile_lanes;
inline constexpr unsigned panel_tile_matrix = panel_tile_inner * (panel_tile_rows + 1);
inline constexpr unsigned panel_tile_panel = panel_tile_inner * panel_tile_points;

// Backward-compatible aliases retained for existing generated affine headers.
inline constexpr unsigned ao_tile_rows = panel_tile_rows, ao_tile_inner = panel_tile_inner;
inline constexpr unsigned ao_tile_points = panel_tile_points, ao_tile_rights = panel_tile_lanes;
inline constexpr unsigned ao_tile_threads = panel_tile_threads;
inline constexpr unsigned ao_tile_matrix = panel_tile_matrix;
inline constexpr unsigned ao_tile_panel = panel_tile_panel;

__host__ __device__ constexpr unsigned panel_tile_storage(unsigned matrices, unsigned panels) {{
  return matrices * panel_tile_matrix + panels * panel_tile_panel;
}}

__host__ __device__ constexpr unsigned ao_tile_storage(unsigned matrices, unsigned panels) {{
  return panel_tile_storage(matrices, panels);
}}

inline bool use_panel_adjoint_tiles(std::size_t col_extent) {{
  return col_extent >= panel_tile_rows && col_extent % panel_tile_rows == 0;
}}

inline bool use_ao_adjoint_tiles(Extents shape) {{
  return use_panel_adjoint_tiles(shape.{col_extent_field});
}}

template <unsigned Inputs> struct PanelTileTask {{
  const double* inputs[Inputs];
  LaneStrides<Inputs> strides;
  double* output;
  std::size_t output_stride;
}};

template <unsigned Inputs> using AoTileTask = PanelTileTask<Inputs>;

template <bool Varying, bool ContractColumn>
__device__ __forceinline__ void load_panel_tile_matrix(
    const double* input, std::size_t stride, std::size_t n_cols, std::size_t col_block,
    std::size_t begin, unsigned lane_base, unsigned lanes, double* tile) {{
  for (unsigned i = threadIdx.x; i < (Varying ? panel_tile_lanes : 1) *
                                           panel_tile_inner * panel_tile_rows; i += panel_tile_threads) {{
    const unsigned lane = i / (panel_tile_inner * panel_tile_rows);
    const unsigned k = ContractColumn ? i % panel_tile_inner : i / panel_tile_rows % panel_tile_inner;
    const unsigned j = ContractColumn ? i / panel_tile_inner % panel_tile_rows : i % panel_tile_rows;
    if ((!Varying || lane_base + lane < lanes) && begin + k < n_cols) {{
      const auto offset = ContractColumn ? (col_block + j) * n_cols + begin + k
                                         : (begin + k) * n_cols + col_block + j;
      tile[lane * panel_tile_matrix + k * (panel_tile_rows + 1) + j] =
          input[(Varying ? (lane_base + lane) * stride : 0) + offset];
    }}
  }}
}}

template <bool Varying, bool Weighted>
__device__ __forceinline__ void load_panel_tile_panel(
    Extents shape, const double* input, std::size_t stride,
    const double* weight, std::size_t weight_stride, double coefficient,
    std::size_t row_block, std::size_t begin, unsigned lane_base, unsigned lanes, double* tile) {{
  constexpr unsigned count = (Varying ? panel_tile_lanes : 1) * panel_tile_panel;
  if (threadIdx.x >= count) return;
  const unsigned lane = threadIdx.x / panel_tile_panel;
  const auto r = row_block + threadIdx.x / panel_tile_inner % panel_tile_points;
  const auto k = begin + threadIdx.x % panel_tile_inner;
  if ((Varying && lane_base + lane >= lanes) || r >= shape.{row_extent_field} || k >= shape.{col_extent_field}) return;
  const double panel_val = input[(lane_base + lane) * stride + r * shape.{col_extent_field} + k];
  if constexpr (Weighted)
    tile[threadIdx.x] = (coefficient * weight[(lane_base + lane) * weight_stride + r]) * panel_val;
  else
    tile[threadIdx.x] = panel_val;
}}
"""


TILE_SUPPORT = emit_panel_adjoint_tile_support()


class PanelAdjointTile:
    """Tile weighted matrix-panel adjoint contractions without rewriting summation order.

    Accepts any consistent pair of distinct index spaces ``(row_space, col_space)``
    where ``weight`` has shape ``(row_space,)``, ``panel`` has shape
    ``(row_space, col_space)``, and ``matrix`` has shape ``(col_space, col_space)``.
    """

    def __init__(
        self,
        name: str,
        operands: tuple[Node, ...],
        varying: frozenset[Node] | set[Node],
        *,
        target: AffineTargetConfig = _DEFAULT_TARGET,
        row_extent_field: str = "points",
        col_extent_field: str = "nao",
    ) -> None:
        self.name = name
        self.operands = operands
        self.varying = varying
        self.target = target
        self.row_extent_field = row_extent_field
        self.col_extent_field = col_extent_field
        self.row_space: str | None = None
        self.col_space: str | None = None
        self.panels: dict[tuple[Node, Node | None, str], str] = {}
        self.matrices: dict[tuple[Node, bool], str] = {}
        self.weights: dict[tuple[Node, str], str] = {}
        self.sums: list[tuple[str, str]] = []

    def add(self, node: Node, name: str, coefficient: str) -> None:
        """Admit a weighted contraction of one square matrix orientation with one panel."""
        if (
            node.op != "einsum"
            or len(node.inputs) != 3
            or node.attrs["output"] not in ((0, 1), (0, 2))
        ):
            raise ValueError(
                "Panel adjoint tile requires a weighted 3-operand matrix-panel contraction"
            )
        weight_indices, first_indices, second_indices = node.attrs["labels"]
        weight, first, second = node.inputs
        output_col = node.attrs["output"][1]
        contraction_col = 3 - output_col
        panel_first = first_indices == (0, contraction_col)
        panel, matrix = (first, second) if panel_first else (second, first)
        panel_indices, matrix_indices = (
            (first_indices, second_indices)
            if panel_first
            else (second_indices, first_indices)
        )
        weight_spaces = tuple(axis.space.name for axis in weight.spec.indices)
        panel_spaces = tuple(axis.space.name for axis in panel.spec.indices)
        matrix_spaces = tuple(axis.space.name for axis in matrix.spec.indices)
        if (
            weight_indices != (0,)
            or panel_indices != (0, contraction_col)
            or matrix_indices
            not in ((output_col, contraction_col), (contraction_col, output_col))
            or len(weight_spaces) != 1
            or len(panel_spaces) != 2
            or len(matrix_spaces) != 2
        ):
            raise ValueError("unsupported panel adjoint tile operand layout")
        row_space = weight_spaces[0]
        col_space = matrix_spaces[0]
        if (
            row_space == col_space
            or panel_spaces != (row_space, col_space)
            or matrix_spaces != (col_space, col_space)
        ):
            raise ValueError("unsupported panel adjoint tile operand layout")
        if self.row_space is None:
            self.row_space = row_space
            self.col_space = col_space
        elif (self.row_space, self.col_space) != (row_space, col_space):
            raise ValueError("inconsistent index spaces inside panel adjoint tile")

        column = matrix_indices[1] == contraction_col
        matrix_var = self.matrices.setdefault(
            (matrix, column), f"matrix_{len(self.matrices)}"
        )
        panel_key = (
            (panel, weight, coefficient) if panel_first else (panel, None, "1.0")
        )
        panel_var = self.panels.setdefault(panel_key, f"panel_{len(self.panels)}")
        panel_offset = (
            "lane_idx * panel_tile_panel + "
            if (panel in self.varying or (panel_first and weight in self.varying))
            else ""
        )
        matrix_offset = (
            "lane_idx * panel_tile_matrix + " if matrix in self.varying else ""
        )
        matrix_value = (
            f"{matrix_var}[{matrix_offset}k * (panel_tile_rows + 1) + output_lane]"
        )
        panel_value = f"{panel_var}[{panel_offset}row_lane * panel_tile_inner + k]"
        if panel_first:
            term = f"{panel_value} * {matrix_value}"
        else:
            scale = self.weights.setdefault(
                (weight, coefficient), f"weight_{len(self.weights)}"
            )
            term = f"{scale} * {matrix_value} * {panel_value}"
        self.sums.append((name, term))

    def emit(self, epilogue: list[str]) -> tuple[str, tuple[int, int]]:
        """Emit one device tile helper and return its (matrix_tiles, panel_tiles) counts."""

        def binding(node: Node) -> tuple[str, str]:
            index = self.operands.index(node)
            return f"task.inputs[{index}]", f"task.strides.offsets[{index}]"

        def varying(node: Node | None) -> str:
            return "true" if node in self.varying else "false"

        lanes_factor = self.target.panel_tile_lanes
        allocation, loads = [], []
        matrices = panels = 0
        for (matrix, column), name in self.matrices.items():
            input_, stride = binding(matrix)
            allocation.append(f"  auto* {name} = scratch;")
            count = lanes_factor if matrix in self.varying else 1
            matrices += count
            allocation.append(f"  scratch += {count} * panel_tile_matrix;")
            loads.append(
                f"    load_panel_tile_matrix<{varying(matrix)}, {'true' if column else 'false'}>"
                f"({input_}, {stride}, shape.{self.col_extent_field}, col_block, begin, lane_base, lanes, {name});"
            )
        for (panel, weight, scale), name in self.panels.items():
            input_, stride = binding(panel)
            weight_pointer, weight_stride = (
                binding(weight) if weight else ("nullptr", "0")
            )
            per_lane = panel in self.varying or weight in self.varying
            allocation.append(f"  auto* {name} = scratch;")
            count = lanes_factor if per_lane else 1
            panels += count
            allocation.append(f"  scratch += {count} * panel_tile_panel;")
            loads.append(
                f"    load_panel_tile_panel<{'true' if per_lane else 'false'}, {str(weight is not None).lower()}>"
                f"(shape, {input_}, {stride}, {weight_pointer}, {weight_stride}, {scale}, "
                f"row_block, begin, lane_base, lanes, {name});"
            )
        weights = []
        for (weight, scale), name in self.weights.items():
            input_, stride = binding(weight)
            weights.append(
                f"  const double {name} = active ? {scale} * "
                f"{input_}[(lane_base + lane_idx) * {stride} + p] : 0.0;"
            )
        # Keep local variable names `orbital`, `point`, `right`, `right_lane`,
        # `p`, `output_lane` aligned with epilogue expressions emitted by
        # `cuda_affine.py`.
        return "\n".join(
            [
                "template <unsigned Inputs>",
                f"__device__ __forceinline__ void {self.name}(Extents shape, unsigned lanes,",
                "    const PanelTileTask<Inputs>& task, double* scratch, int* status) {",
                f"  const auto col_tiles = shape.{self.col_extent_field} / panel_tile_rows;",
                "  const auto col_block = (blockIdx.x % col_tiles) * panel_tile_rows;",
                "  const auto row_block = (blockIdx.x / col_tiles) * panel_tile_points;",
                "  const unsigned lane_base = blockIdx.y * panel_tile_lanes;",
                "  const unsigned output_lane = threadIdx.x % panel_tile_rows;",
                "  const unsigned row_lane = threadIdx.x / panel_tile_rows % panel_tile_points;",
                "  const unsigned lane_idx = threadIdx.x / (panel_tile_rows * panel_tile_points);",
                "  const auto orbital = col_block;",
                "  const unsigned right = lane_base;",
                "  const unsigned right_lane = lane_idx;",
                "  const auto p = row_block + row_lane;",
                f"  const bool active = p < shape.{self.row_extent_field} && lane_base + lane_idx < lanes;",
                *allocation[:-1],
                *weights,
                *(f"  double {name} = 0.0;" for name, _ in self.sums),
                f"  for (std::size_t begin = 0; begin < shape.{self.col_extent_field}; begin += panel_tile_inner) {{",
                *loads,
                "    __syncthreads();",
                "    if (active) {",
                "      #pragma unroll 4",
                "      for (unsigned k = 0; k < panel_tile_inner; ++k) {",
                *(f"        {name} += {term};" for name, term in self.sums),
                "      }",
                "    }",
                "    __syncthreads();",
                "  }",
                "  if (!active) return;",
                *epilogue,
                "}",
            ]
        ), (matrices, panels)


__all__ = [
    "TILE_SUPPORT",
    "PanelAdjointTile",
    "emit_panel_adjoint_tile_support",
]
