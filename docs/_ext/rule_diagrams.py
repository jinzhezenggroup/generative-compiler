"""Pure-SVG visual diagram generators for auto-generated optimization rule docs.

Produces compact, theme-aware inline SVG schematics (light & dark mode via CSS
classes in ``docs/_static/custom.css``) with zero external JS/CDN dependencies:

- :func:`render_pipeline_overview_svg`: clickable end-to-end compiler pipeline
  flowchart displayed at the top of ``docs/rules/index.rst``.
- :func:`render_rule_diagram_svg`: intuitive **Before -> After** visual
  schematic (DAG rewrite, kernel fusion, memory arena packing, or multi-stream
  timeline) embedded on every individual rule reference page.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from generative_compiler.rules import OptimizationRule, RuleCategory


@dataclass(frozen=True)
class _Box:
    """One labeled node box inside a Before/After panel."""

    label: str
    sub: str = ""
    tone: str = "neutral"  # "neutral" | "warn" | "ok" | "accent" | "mem"


@dataclass(frozen=True)
class _BeforeAfterSpec:
    """Declarative Before -> After visual specification for one optimization rule."""

    kind: str  # "chain" | "fanin" | "fusion" | "memory" | "timeline" | "split"
    caption: str
    before_title: str
    after_title: str
    before_items: tuple[_Box, ...]
    after_items: tuple[_Box, ...]
    badge: str = ""


def _esc(text: str) -> str:
    return escape(text, quote=True)


def _arrow_right(x1: float, y: float, x2: float, css: str = "gc-svg-edge") -> str:
    """Horizontal right-pointing arrow using an inline polygon tip (no shared defs IDs)."""
    tip = 7.0
    lx2 = max(x1, x2 - tip)
    return (
        f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{lx2:.1f}" y2="{y:.1f}" class="{css}"/>'
        f'<polygon points="{x2:.1f},{y:.1f} {x2 - tip:.1f},{y - 4.2:.1f} '
        f'{x2 - tip:.1f},{y + 4.2:.1f}" class="{css}-tip"/>'
    )


def _arrow_down(x: float, y1: float, y2: float, css: str = "gc-svg-edge") -> str:
    """Vertical down-pointing arrow using an inline polygon tip."""
    tip = 6.5
    ly2 = max(y1, y2 - tip)
    return (
        f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{ly2:.1f}" class="{css}"/>'
        f'<polygon points="{x:.1f},{y2:.1f} {x - 4.0:.1f},{y2 - tip:.1f} '
        f'{x + 4.0:.1f},{y2 - tip:.1f}" class="{css}-tip"/>'
    )


def _render_box(
    x: float,
    y: float,
    w: float,
    h: float,
    box: _Box,
    *,
    rx: float = 8.0,
) -> str:
    tone_cls = f"gc-svg-node-{box.tone}"
    cx = x + w / 2.0
    if box.sub:
        lbl_y = y + h * 0.43
        sub_y = y + h * 0.76
        sub_el = (
            f'<text x="{cx:.1f}" y="{sub_y:.1f}" text-anchor="middle" '
            f'class="gc-svg-sub">{_esc(box.sub)}</text>'
        )
    else:
        lbl_y = y + h * 0.56
        sub_el = ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx:.1f}" class="gc-svg-node {tone_cls}"/>'
        f'<text x="{cx:.1f}" y="{lbl_y:.1f}" text-anchor="middle" '
        f'class="gc-svg-label">{_esc(box.label)}</text>'
        f"{sub_el}"
    )


def _render_panel_chain(
    px: float,
    py: float,
    pw: float,
    ph: float,
    items: Sequence[_Box],
    *,
    fusion_frame: bool = False,
) -> list[str]:
    """Stack items vertically with downward arrows inside a panel."""
    out: list[str] = []
    n = max(1, len(items))
    pad_x = 18.0
    top_y = py + 36.0
    avail_h = ph - 48.0
    gap = 14.0 if n <= 3 else 10.0
    box_h = min(40.0, max(24.0, (avail_h - gap * (n - 1)) / n))
    total_h = n * box_h + (n - 1) * gap
    start_y = top_y + max(0.0, (avail_h - total_h) / 2.0)
    box_w = pw - 2 * pad_x

    if fusion_frame:
        out.append(
            f'<rect x="{px + 10.0:.1f}" y="{start_y - 8.0:.1f}" '
            f'width="{pw - 20.0:.1f}" height="{total_h + 16.0:.1f}" '
            f'rx="11" class="gc-svg-kernel-frame"/>'
        )
        pad_x = 22.0
        box_w = pw - 2 * pad_x

    for idx, item in enumerate(items):
        by = start_y + idx * (box_h + gap)
        out.append(_render_box(px + pad_x, by, box_w, box_h, item, rx=7.0))
        if idx + 1 < n:
            out.append(_arrow_down(px + pw / 2.0, by + box_h, by + box_h + gap))
    return out


def _render_panel_fanin(
    px: float,
    py: float,
    pw: float,
    ph: float,
    items: Sequence[_Box],
) -> list[str]:
    """Two side-by-side upper boxes feeding one lower sink box (e.g. GVN / factoring)."""
    if len(items) != 3:
        return _render_panel_chain(px, py, pw, ph, items)
    out: list[str] = []
    pad_x = 14.0
    col_gap = 12.0
    top_y = py + 44.0
    top_w = (pw - 2 * pad_x - col_gap) / 2.0
    box_h = 44.0
    bot_y = py + ph - 58.0
    bot_w = pw - 2 * pad_x

    x_left = px + pad_x
    x_right = x_left + top_w + col_gap
    out.append(_render_box(x_left, top_y, top_w, box_h, items[0]))
    out.append(_render_box(x_right, top_y, top_w, box_h, items[1]))
    out.append(_render_box(px + pad_x, bot_y, bot_w, box_h, items[2]))

    cx_l = x_left + top_w / 2.0
    cx_r = x_right + top_w / 2.0
    cx_b = px + pw / 2.0
    mid_y = (top_y + box_h + bot_y) / 2.0
    out.append(
        f'<path d="M {cx_l:.1f} {top_y + box_h:.1f} L {cx_l:.1f} {mid_y:.1f} '
        f'L {cx_b:.1f} {mid_y:.1f}" class="gc-svg-edge" fill="none"/>'
    )
    out.append(
        f'<path d="M {cx_r:.1f} {top_y + box_h:.1f} L {cx_r:.1f} {mid_y:.1f} '
        f'L {cx_b:.1f} {mid_y:.1f}" class="gc-svg-edge" fill="none"/>'
    )
    out.append(_arrow_down(cx_b, mid_y, bot_y))
    return out


def _render_memory_panel(
    px: float,
    py: float,
    pw: float,
    ph: float,
    items: Sequence[_Box],
    *,
    reused: bool,
) -> list[str]:
    """Render arena slot bars over time phases (X = time, Y = memory offset)."""
    out: list[str] = []
    ax_x = px + 20.0
    ax_y_top = py + 42.0
    ax_y_bot = py + ph - 26.0
    ax_w = pw - 36.0
    ax_h = ax_y_bot - ax_y_top

    # Axes
    out.append(
        f'<line x1="{ax_x:.1f}" y1="{ax_y_top:.1f}" x2="{ax_x:.1f}" y2="{ax_y_bot:.1f}" '
        'class="gc-svg-axis"/>'
    )
    out.append(
        f'<line x1="{ax_x:.1f}" y1="{ax_y_bot:.1f}" x2="{ax_x + ax_w:.1f}" y2="{ax_y_bot:.1f}" '
        'class="gc-svg-axis"/>'
    )
    out.append(
        f'<text x="{ax_x + ax_w - 2.0:.1f}" y="{ax_y_bot + 14.0:.1f}" '
        'text-anchor="end" class="gc-svg-sub">Execution phase -&gt;</text>'
    )

    n = max(1, len(items))
    if not reused:
        # Stacked vertically on distinct offsets (high peak memory)
        bar_h = min(30.0, (ax_h - 8.0 * n) / n)
        seg_w = ax_w * 0.46
        step_x = (ax_w - seg_w - 8.0) / max(1, n - 1) if n > 1 else 0.0
        for idx, box in enumerate(items):
            bx = ax_x + 6.0 + idx * step_x
            by = ax_y_bot - (idx + 1) * (bar_h + 6.0)
            out.append(_render_box(bx, by, seg_w, bar_h, box, rx=5.0))
    else:
        # Packed into fewer horizontal lanes (low peak memory)
        lanes = min(2, n)
        bar_h = min(34.0, (ax_h - 14.0) / max(1, lanes) - 6.0)
        slot_w = (ax_w - 16.0) / max(1, (n + 1) // 2) - 6.0
        for idx, box in enumerate(items):
            lane = 0 if idx % 2 == 0 else (1 if lanes > 1 else 0)
            col = idx // lanes if lanes > 1 else idx
            bx = ax_x + 6.0 + col * (slot_w + 6.0)
            by = ax_y_bot - (lane + 1) * (bar_h + 8.0)
            bw = min(slot_w, ax_x + ax_w - bx - 4.0)
            out.append(_render_box(bx, by, max(64.0, bw), bar_h, box, rx=5.0))
    return out


def _render_timeline_panel(
    px: float,
    py: float,
    pw: float,
    ph: float,
    items: Sequence[_Box],
    *,
    parallel: bool,
) -> list[str]:
    """Render serial 1-stream vs parallel multi-stream CUDA execution lanes."""
    out: list[str] = []
    ax_x = px + 56.0
    ax_w = pw - 70.0
    top_y = py + 44.0
    if not parallel:
        out.append(
            f'<text x="{px + 12.0:.1f}" y="{top_y + 26.0:.1f}" class="gc-svg-sub">Stream 0</text>'
        )
        n = max(1, len(items))
        gap = 6.0
        bw = (ax_w - gap * (n - 1)) / n
        for idx, box in enumerate(items):
            out.append(
                _render_box(ax_x + idx * (bw + gap), top_y + 6.0, bw, 34.0, box, rx=5.0)
            )
        out.append(
            f'<text x="{px + pw / 2.0:.1f}" y="{py + ph - 18.0:.1f}" text-anchor="middle" '
            'class="gc-svg-sub">All ops serialized sequentially</text>'
        )
    else:
        lanes = min(3, max(1, len(items)))
        row_h = 30.0
        gap_y = 10.0
        for idx, box in enumerate(items[:lanes]):
            ry = top_y + idx * (row_h + gap_y)
            out.append(
                f'<text x="{px + 12.0:.1f}" y="{ry + 20.0:.1f}" class="gc-svg-sub">'
                f"Stream {idx}</text>"
            )
            bx = ax_x + (14.0 if idx > 0 else 0.0)
            bw = ax_w * 0.62
            out.append(_render_box(bx, ry, bw, row_h, box, rx=5.0))
        if len(items) > lanes:
            ry = top_y + 20.0
            out.append(
                _render_box(
                    ax_x + ax_w * 0.72,
                    ry,
                    ax_w * 0.28,
                    36.0,
                    items[lanes],
                    rx=5.0,
                )
            )
    return out


def _render_before_after_svg(rule_code: str, spec: _BeforeAfterSpec) -> str:
    """Assemble a complete Before -> After inline SVG figure."""
    width = 760.0
    height = 228.0
    panel_y = 14.0
    panel_h = 178.0
    panel_w = 326.0
    left_x = 14.0
    right_x = width - 14.0 - panel_w
    mid_x1 = left_x + panel_w + 10.0
    mid_x2 = right_x - 10.0
    mid_y = panel_y + panel_h / 2.0

    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
            f'role="img" aria-label="{_esc(rule_code)}: {_esc(spec.caption)}" '
            'class="gc-diagram">'
        ),
        # Left (Before) panel
        (
            f'<rect x="{left_x:.1f}" y="{panel_y:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" '
            'rx="12" class="gc-svg-panel gc-svg-panel-before"/>'
        ),
        (
            f'<text x="{left_x + 14.0:.1f}" y="{panel_y + 23.0:.1f}" class="gc-svg-panel-title gc-svg-title-before">'
            f"{_esc(spec.before_title)}</text>"
        ),
        # Right (After) panel
        (
            f'<rect x="{right_x:.1f}" y="{panel_y:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" '
            'rx="12" class="gc-svg-panel gc-svg-panel-after"/>'
        ),
        (
            f'<text x="{right_x + 14.0:.1f}" y="{panel_y + 23.0:.1f}" class="gc-svg-panel-title gc-svg-title-after">'
            f"{_esc(spec.after_title)}</text>"
        ),
        # Center transform arrow
        _arrow_right(mid_x1, mid_y, mid_x2, css="gc-svg-transform"),
    ]
    if spec.badge:
        parts.append(
            f'<text x="{(mid_x1 + mid_x2) / 2.0:.1f}" y="{mid_y - 12.0:.1f}" '
            f'text-anchor="middle" class="gc-svg-badge-txt">{_esc(spec.badge)}</text>'
        )

    if spec.kind == "fanin":
        parts.extend(
            _render_panel_fanin(left_x, panel_y, panel_w, panel_h, spec.before_items)
        )
        parts.extend(
            _render_panel_chain(right_x, panel_y, panel_w, panel_h, spec.after_items)
        )
    elif spec.kind == "fusion":
        parts.extend(
            _render_panel_chain(left_x, panel_y, panel_w, panel_h, spec.before_items)
        )
        parts.extend(
            _render_panel_chain(
                right_x,
                panel_y,
                panel_w,
                panel_h,
                spec.after_items,
                fusion_frame=True,
            )
        )
    elif spec.kind == "memory":
        parts.extend(
            _render_memory_panel(
                left_x, panel_y, panel_w, panel_h, spec.before_items, reused=False
            )
        )
        parts.extend(
            _render_memory_panel(
                right_x, panel_y, panel_w, panel_h, spec.after_items, reused=True
            )
        )
    elif spec.kind == "timeline":
        parts.extend(
            _render_timeline_panel(
                left_x, panel_y, panel_w, panel_h, spec.before_items, parallel=False
            )
        )
        parts.extend(
            _render_timeline_panel(
                right_x, panel_y, panel_w, panel_h, spec.after_items, parallel=True
            )
        )
    else:
        parts.extend(
            _render_panel_chain(left_x, panel_y, panel_w, panel_h, spec.before_items)
        )
        parts.extend(
            _render_panel_chain(right_x, panel_y, panel_w, panel_h, spec.after_items)
        )

    # Bottom caption
    parts.append(
        f'<text x="{width / 2.0:.1f}" y="{height - 10.0:.1f}" text-anchor="middle" '
        f'class="gc-svg-caption">{_esc(spec.caption)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


# Tailored visual schematics for every active optimization rule.
_RULE_DIAGRAMS: dict[str, _BeforeAfterSpec] = {
    # --- OPT ---
    "OPT001": _BeforeAfterSpec(
        kind="fanin",
        caption="Dead branches unreachable from requested outputs are pruned before planning.",
        before_title="Before: Unreachable Dead Branch",
        after_title="After: Live Subgraph Only",
        before_items=(
            _Box("live_branch(x)", "reaches output", "ok"),
            _Box("dead_branch(x)", "unused intermediate", "warn"),
            _Box("Program(y=live)", "dead branch kept", "neutral"),
        ),
        after_items=(
            _Box("live_branch(x)", "only live SSA nodes", "ok"),
            _Box("Program(y=live)", "zero dead compute", "ok"),
        ),
        badge="DCE",
    ),
    "OPT003": _BeforeAfterSpec(
        kind="chain",
        caption="Identity transposes, double inversions, and no-op casts collapse to the source tensor.",
        before_title="Before: Redundant View Chain",
        after_title="After: Direct Zero-Copy Reference",
        before_items=(
            _Box("transpose(x, (0, 1))", "identity / double transpose", "warn"),
            _Box("reshape / cast (same dtype)", "no-op view wrapper", "warn"),
            _Box("consumer(y)", "blocked GEMM / copy", "neutral"),
        ),
        after_items=(
            _Box("x (original tensor)", "zero-copy alias", "ok"),
            _Box("consumer(x)", "clean direct input", "ok"),
        ),
        badge="View",
    ),
    "OPT004": _BeforeAfterSpec(
        kind="chain",
        caption="Bit-exact unit identities disappear and division by +/- 2^k becomes a fast multiply.",
        before_title="Before: Unit Ops & Pow2 Division",
        after_title="After: Bit-Exact Multiply",
        before_items=(
            _Box("multiply(x, 1.0) / 1.0", "redundant unit ops", "warn"),
            _Box("divide(x, 4.0)", "slow hardware fp div", "warn"),
        ),
        after_items=(
            _Box("x", "unit identities removed", "ok"),
            _Box("multiply(x, 0.25)", "1-cycle exact exponent shift", "ok"),
        ),
        badge="Exact",
    ),
    "OPT006": _BeforeAfterSpec(
        kind="fanin",
        caption="Equivalent contractions modulo transposes or binary swap map to one canonical GEMM.",
        before_title="Before: Duplicate Swapped Contractions",
        after_title="After: Single Shared Contraction",
        before_items=(
            _Box("einsum('ij,jk->ik', A, B)", "canonical form", "neutral"),
            _Box("einsum('jk,ij->ik', B, A)", "swapped / transposed", "warn"),
            _Box("2 separate GEMMs", "2x FLOPs", "warn"),
        ),
        after_items=(
            _Box("c = einsum('ij,jk->ik', A, B)", "GEMM-packable canonical", "ok"),
            _Box("Reused by both consumers", "exact CSE deduplication", "ok"),
        ),
        badge="Canon",
    ),
    "OPT007": _BeforeAfterSpec(
        kind="fanin",
        caption="Structurally identical pure SSA expressions are computed once and shared via GVN.",
        before_title="Before: Duplicate Subexpressions",
        after_title="After: Value-Numbered Reuse",
        before_items=(
            _Box("u = multiply(a, b)", "computed 1st time", "neutral"),
            _Box("v = multiply(a, b)", "duplicate work", "warn"),
            _Box("out = add(u, v)", "2x memory & FLOPs", "neutral"),
        ),
        after_items=(
            _Box("u = multiply(a, b)", "computed once (GVN)", "ok"),
            _Box("out = add(u, u)", "shared SSA value", "ok"),
        ),
        badge="GVN",
    ),
    "OPT008": _BeforeAfterSpec(
        kind="chain",
        caption="Constant arithmetic is folded only when exact rational evaluation matches IEEE-754 bits.",
        before_title="Before: Runtime Constant Arithmetic",
        after_title="After: Bitwise-Verified Constant",
        before_items=(
            _Box("const(1/2) * const(1/4)", "evaluated every run", "warn"),
            _Box("IEEE-754 bit check", "exact Fraction == float bits", "accent"),
        ),
        after_items=(_Box("const(1/8)", "folded at compile time", "ok"),),
        badge="Fold",
    ),
    "OPT009": _BeforeAfterSpec(
        kind="fanin",
        caption="Equivalent proven-PURE ProgramIR provider calls are deduplicated across workflow stages.",
        before_title="Before: Repeated Pure Provider Calls",
        after_title="After: Deduplicated Call Graph",
        before_items=(
            _Box("call_1: pure_k(x) -> t1", "EffectKind.PURE", "neutral"),
            _Box("call_2: pure_k(x) -> t2", "duplicate call + buffer", "warn"),
            _Box("call_3: next(t1, t2)", "reads both slots", "neutral"),
        ),
        after_items=(
            _Box("call_1: pure_k(x) -> t1", "invoked once", "ok"),
            _Box("call_3: next(t1, t1)", "t2 buffer eliminated", "ok"),
        ),
        badge="P-GVN",
    ),
    "OPT010": _BeforeAfterSpec(
        kind="fanin",
        caption="Dead proven-PURE ProgramIR calls never reaching exported outputs or opaque barriers are dropped.",
        before_title="Before: Unreferenced Pure Call",
        after_title="After: Live Export & Barrier Path",
        before_items=(
            _Box("call_1: pure(x) -> out", "exported output", "ok"),
            _Box("call_2: pure(x) -> tmp", "unused buffer", "warn"),
            _Box("ProgramIR(outputs=(out,))", "extra call & workspace", "neutral"),
        ),
        after_items=(
            _Box("call_1: pure(x) -> out", "OPAQUE barriers preserved", "ok"),
        ),
        badge="P-DCE",
    ),
    # --- ALG ---
    "ALG001": _BeforeAfterSpec(
        kind="chain",
        caption="Declared TensorSpec.symmetries prove transpose(S, (1, 0)) == +S or -S with zero copies.",
        before_title="Before: Redundant Symmetric Transpose",
        after_title="After: Direct / Signed Reuse",
        before_items=(
            _Box("S (declared symmetric)", "S[i,j] == +/- S[j,i]", "accent"),
            _Box("transpose(S, (1, 0))", "unnecessary HBM transpose", "warn"),
        ),
        after_items=(_Box("S (or -1 * S)", "zero-copy symmetry rewrite", "ok"),),
        badge="Sym",
    ),
    "ALG002": _BeforeAfterSpec(
        kind="fanin",
        caption="Rational einsum scales lift into consuming add coefficients so contractions merge.",
        before_title="Before: Differently Scaled Contractions",
        after_title="After: One Unit Contraction + Add Scale",
        before_items=(
            _Box("2 * einsum(A, B)", "scale = 2", "warn"),
            _Box("-3 * einsum(A, B)", "scale = -3", "warn"),
            _Box("add(t1, t2)", "2 separate contractions", "neutral"),
        ),
        after_items=(
            _Box("t = 1 * einsum(A, B)", "computed once", "ok"),
            _Box("add(2*t, -3*t) -> -t", "scales merged in add", "ok"),
        ),
        badge="Scale",
    ),
    "ALG003": _BeforeAfterSpec(
        kind="chain",
        caption="Nested single-use add trees flatten and duplicate SSA terms combine their exact coefficients.",
        before_title="Before: Deep Nested Add Tree",
        after_title="After: Combined Flat Sum",
        before_items=(
            _Box("add(add(a, b), add(a, c))", "nested add nodes", "warn"),
            _Box("duplicate term 'a'", "extra reads & adds", "warn"),
        ),
        after_items=(_Box("add(2*a, b, c)", "single normalized sum", "ok"),),
        badge="Norm",
    ),
    "ALG004": _BeforeAfterSpec(
        kind="fanin",
        caption="A common operand is factored out of sums of contractions to cut GEMMs in half.",
        before_title="Before: Two Contractions Sharing B",
        after_title="After: Sum First, One Contraction",
        before_items=(
            _Box("einsum('ij,jk->ik', A, B)", "1st O(N^3) GEMM", "warn"),
            _Box("einsum('ij,jk->ik', C, B)", "2nd O(N^3) GEMM", "warn"),
            _Box("add(A@B, C@B)", "2x GEMM cost", "neutral"),
        ),
        after_items=(
            _Box("S = add(A, C)", "cheap O(N^2) add", "ok"),
            _Box("einsum('ij,jk->ik', S, B)", "single O(N^3) GEMM", "ok"),
        ),
        badge="Factor",
    ),
    "ALG005": _BeforeAfterSpec(
        kind="chain",
        caption="Wide flattened adds are re-chained into bounded live-window chunks to cap peak scratch RAM.",
        before_title="Before: Wide N-Way Add",
        after_title="After: Bounded-Window Add Chain",
        before_items=(
            _Box("add(t0, t1, ..., t15)", "all 16 buffers live at once", "warn"),
            _Box("Peak arena = 16x tensor", "high VRAM pressure", "warn"),
        ),
        after_items=(
            _Box("acc1 = add(t0..t3)", "window <= K buffers live", "ok"),
            _Box(
                "acc2 = add(acc1, t4..t7) ...", "early buffers freed immediately", "ok"
            ),
        ),
        badge="Window",
    ),
    "ALG006": _BeforeAfterSpec(
        kind="chain",
        caption="Multi-operand einsum chooses the optimal binary contraction tree to lower asymptotic degree.",
        before_title="Before: Naive Left-to-Right Tree",
        after_title="After: Optimal Binary Contraction Tree",
        before_items=(
            _Box("einsum('ij,jk,kl->il', A, B, v)", "forms huge (i,k) matrix", "warn"),
            _Box("High symbolic degree", "O(N^3) work & O(N^2) RAM", "warn"),
        ),
        after_items=(
            _Box("tmp = einsum('jk,kl->jl', B, v)", "compact vector O(N^2)", "ok"),
            _Box(
                "out = einsum('ij,jl->il', A, tmp)", "strictly lower complexity", "ok"
            ),
        ),
        badge="Tree",
    ),
    "ALG007": _BeforeAfterSpec(
        kind="chain",
        caption="Single-consumer high-rank contraction intermediates are substituted and re-planned across boundaries.",
        before_title="Before: Huge Materialized 4-Index Tensor",
        after_title="After: Substituted Factorized Tree",
        before_items=(
            _Box("T = einsum('Pab,Pcd->abcd', L1, L2)", "O(N^4) intermediate", "warn"),
            _Box("y = einsum('abcd,cd->ab', T, X)", "memory bottleneck", "warn"),
        ),
        after_items=(
            _Box("s = einsum('Pcd,cd->P', L2, X)", "O(A N^2) vector", "ok"),
            _Box("y = einsum('Pab,P->ab', L1, s)", "O(N^4) buffer eliminated", "ok"),
        ),
        badge="Inline",
    ),
    "ALG008": _BeforeAfterSpec(
        kind="chain",
        caption="Distributes a consumer contraction across an add intermediate to avoid materializing the sum.",
        before_title="Before: Materialize Large Sum S",
        after_title="After: Distribute & Re-Plan Branches",
        before_items=(
            _Box("S = add(A@B, C@D)", "oversized 4-index sum", "warn"),
            _Box("y = einsum(S, X)", "exceeds storage budget", "warn"),
        ),
        after_items=(
            _Box("y1 = einsum(A, B, X) (reassoc)", "fits storage bound", "ok"),
            _Box("y = add(y1, einsum(C, D, X))", "no large intermediate S", "ok"),
        ),
        badge="Distrib",
    ),
    "ALG009": _BeforeAfterSpec(
        kind="fanin",
        caption="Zero branches created by AD _zero_like propagate through linear/contraction ops and vanish.",
        before_title="Before: Dead AD Zero Branch",
        after_title="After: Clean Nonzero Gradient",
        before_items=(
            _Box("real_grad", "live derivative path", "ok"),
            _Box("einsum(_zero_like, W)", "exact (0,1) zero branch", "warn"),
            _Box("add(real_grad, dead_mm)", "wasted GEMM & scatter", "neutral"),
        ),
        after_items=(_Box("real_grad", "zero branch pruned cleanly", "ok"),),
        badge="Zero",
    ),
    "ALG010": _BeforeAfterSpec(
        kind="chain",
        caption="Pure static-weight subgraphs are precomputed once at compile time and stored in weights.bin.",
        before_title="Before: Recomputed Every Inference Step",
        after_title="After: Precomputed Static Weight",
        before_items=(
            _Box("W_eff = mlp(W_raw, W_proj)", "static weights only", "warn"),
            _Box("y = einsum(x_dyn, W_eff)", "extra runtime compute", "neutral"),
        ),
        after_items=(
            _Box("w_folded_0 (in weights.bin)", "folded once at export", "ok"),
            _Box("y = einsum(x_dyn, w_folded_0)", "direct single GEMM", "ok"),
        ),
        badge="AOT",
    ),
    # --- AFF ---
    "AFF002": _BeforeAfterSpec(
        kind="chain",
        caption="Validates affine primitive contracts and orders priority roots first so scratch frees earlier.",
        before_title="Before: Unordered Affine DAG",
        after_title="After: Priority-Root Ordered Schedule",
        before_items=(
            _Box("Unchecked ops & default order", "roots overlap live ranges", "warn"),
        ),
        after_items=(
            _Box("Validated FP64 affine ops", "fail-closed admission", "ok"),
            _Box("first_outputs scheduled first", "earlier memory release", "ok"),
        ),
        badge="Order",
    ),
    "AFF003": _BeforeAfterSpec(
        kind="fanin",
        caption="Separates lane-invariant shared subgraphs from RHS-varying work across multi-RHS batches.",
        before_title="Before: Recomputed per RHS Lane",
        after_title="After: Shared Once + Per-Lane Varying",
        before_items=(
            _Box("Shared intermediates", "recomputed R times", "warn"),
            _Box("RHS lane r = 0..R-1", "mixed in one arena", "neutral"),
            _Box("R x full evaluation", "redundant shared work", "warn"),
        ),
        after_items=(
            _Box("Shared invariant pass (1x)", "disjoint shared arena", "ok"),
            _Box("Lane-varying pass (r=0..R-1)", "only varying ops repeated", "ok"),
        ),
        badge="Hoist",
    ),
    "AFF004": _BeforeAfterSpec(
        kind="fusion",
        caption="Lowers 2D affine contractions into bank-conflict-padded (T, T+1) SMEM tiles & block reductions.",
        before_title="Before: Uncached Global-Memory Loops",
        after_title="After: Padded SMEM Tiles + Block Reduce",
        before_items=(
            _Box(
                "Global memory reads A[i,k], B[k,j]", "low arithmetic intensity", "warn"
            ),
            _Box("Serial scalar reduction tail", "single-thread bottleneck", "warn"),
        ),
        after_items=(
            _Box("(T, T+1) SMEM bank-free tiles", "high reuse inside SM", "ok"),
            _Box("Warp/block cooperative reduce", "parallel reduction", "ok"),
        ),
        badge="Tile",
    ),
    "AFF005": _BeforeAfterSpec(
        kind="fusion",
        caption="Absorbs elementwise producers, contraction epilogues, and I/O views into owning kernels.",
        before_title="Before: Separate Affine Kernels",
        after_title="After: Fused Affine Epilogue Kernel",
        before_items=(
            _Box("Contraction kernel -> HBM", "extra memory write", "warn"),
            _Box("Elementwise / epilogue -> HBM", "extra launch + read/write", "warn"),
        ),
        after_items=(
            _Box("Contraction + Epilogue + I/O", "register-resident fusion", "ok"),
        ),
        badge="Fuse",
    ),
    "AFF006": _BeforeAfterSpec(
        kind="chain",
        caption="Splits oversized multi-accumulator loops into register-safe groups to prevent local-memory spill.",
        before_title="Before: 20 Live FP64 Accumulators",
        after_title="After: Register-Bounded Tile Groups",
        before_items=(
            _Box("1 huge fused loop (>64 regs/thr)", "severe local-mem spills", "warn"),
        ),
        after_items=(
            _Box("Group 1 (<=8 accumulators)", "high SM occupancy", "ok"),
            _Box("Group 2 & Group 3 (<=8 each)", "zero register spilling", "ok"),
        ),
        badge="Split",
    ),
    "AFF007": _BeforeAfterSpec(
        kind="memory",
        caption="Recycles expired affine slots, coalesces cross-size arenas, and donates last-use add buffers.",
        before_title="Before: 1 Unique Slot per Node",
        after_title="After: Liveness-Reused & Donated Arena",
        before_items=(
            _Box("buf_0 (phase 0..1)", "", "warn"),
            _Box("buf_1 (phase 1..2)", "", "warn"),
            _Box("buf_2 (phase 2..3)", "", "warn"),
        ),
        after_items=(
            _Box("slot 0: buf_0 -> buf_2", "reused / donated", "ok"),
            _Box("slot 1: buf_1", "peak cut ~2-3x", "ok"),
        ),
        badge="Reuse",
    ),
    # --- FUS ---
    "FUS001": _BeforeAfterSpec(
        kind="fusion",
        caption="Fuses single-consumer elementwise DAG chains into one register-resident loop/kernel.",
        before_title="Before: 3 Kernels + 2 HBM Buffers",
        after_title="After: 1 Register-Resident Fused Kernel",
        before_items=(
            _Box("t1 = mul(x, x) -> HBM", "write + read traffic", "warn"),
            _Box("t2 = exp(t1) -> HBM", "write + read traffic", "warn"),
            _Box("y = add(t2, c) -> HBM", "3 kernel launches", "neutral"),
        ),
        after_items=(_Box("y = exp(x * x) + c", "1 launch, 0 temp HBM", "ok"),),
        badge="DAG",
    ),
    "FUS002": _BeforeAfterSpec(
        kind="fusion",
        caption="Marks view ops and single-use expressions virtual inside plan_cuda to eliminate HBM buffers.",
        before_title="Before: Materialized Views & Temps",
        after_title="After: Virtual Inlined Indexing",
        before_items=(
            _Box("v = slice/transpose(x) -> HBM", "copied buffer", "warn"),
            _Box("t = scale(v) -> HBM", "temp allocation", "warn"),
            _Box("out = reduce(t)", "3 memory passes", "neutral"),
        ),
        after_items=(
            _Box("out = reduce(scale(x[idx]))", "views & exprs virtual", "ok"),
        ),
        badge="Virt",
    ),
    "FUS003": _BeforeAfterSpec(
        kind="fusion",
        caption="Streams high-rank contraction/elementwise producers on demand inside reduction loops (opt-in).",
        before_title="Before: Full High-Rank Intermediate",
        after_title="After: Streamed Reduction Frontier",
        before_items=(
            _Box("T[B, M, N, K] -> HBM", "huge O(N^4) VRAM", "warn"),
            _Box("out[B, M] = sum_NK(T)", "OOM on large grids", "warn"),
        ),
        after_items=(
            _Box("Stream slices of T on demand", "tiny frontier buffer", "ok"),
            _Box("Accumulate directly into out", "dramatic VRAM savings", "ok"),
        ),
        badge="Stream",
    ),
    "FUS004": _BeforeAfterSpec(
        kind="fusion",
        caption="Fuses per-row dynamic CUDA subgraphs into float4 register or warp-cooperative SMEM kernels.",
        before_title="Before: Per-Op Dynamic Launches",
        after_title="After: NodeLocal float4 / Warp-SMEM",
        before_items=(
            _Box("Op 1 (row_sym, C) -> HBM", "DRAM round-trip", "warn"),
            _Box("Op 2 + LayerNorm -> HBM", "DRAM round-trip", "warn"),
            _Box("Op 3 + Activation -> HBM", "launch overhead", "warn"),
        ),
        after_items=(
            _Box("1 Warp-per-Row Kernel", "float4 + SMEM cache", "ok"),
            _Box("Zero intermediate HBM", "any dynamic row symbol", "ok"),
        ),
        badge="Local",
    ),
    "FUS005": _BeforeAfterSpec(
        kind="fusion",
        caption="Fuses CSR edge-scatter forward/backward subgraphs (factorized, BSS, inline-edge, demat).",
        before_title="Before: Materialized [E, M, C] Edge HBM",
        after_title="After: Zero/Low-HBM CSR Edge Kernels",
        before_items=(
            _Box("spline + basis [E, M, C] -> HBM", "multi-GB edge buffers", "warn"),
            _Box("scatter_add(E -> N) atomics", "high contention", "warn"),
            _Box("backward [E, M, C] -> HBM", "2x edge memory", "warn"),
        ),
        after_items=(
            _Box("Fused CSR Fwd + Bwd Kernels", "register-resident edge loop", "ok"),
            _Box("Zero edge HBM + cutoff skip", "any (edge_sym -> row_sym)", "ok"),
        ),
        badge="CSR",
    ),
    "FUS008": _BeforeAfterSpec(
        kind="fusion",
        caption="Fuses multi-layer MLPs (forward-only d_out>=1 or fwd+bwd) into 1 SMEM or fused-epilogue TC kernel.",
        before_title="Before: Separate MLP Layer Kernels",
        after_title="After: Fused Multi-Layer MLP Kernel",
        before_items=(
            _Box("L x (GEMM + bias + act + res)", "2L HBM round-trips", "warn"),
            _Box("Optional head (d_out>=1) / Bwd AD", "extra launches + HBM", "warn"),
        ),
        after_items=(
            _Box("Forward-only: 1 Ping-Pong SMEM", "any d_out>=1, 0 HBM hops", "ok"),
            _Box("Fwd+Bwd: SMEM / Fused TC MMA", "FP32 / FP16 / BF16 / FP8", "ok"),
        ),
        badge="MLP",
    ),
    "FUS009": _BeforeAfterSpec(
        kind="fusion",
        caption="Composes multi-stage per-element scalar pipelines + PRNG + reductions into 1 CPU/CUDA loop.",
        before_title="Before: Multi-Stage Elementwise + Reduce",
        after_title="After: 1 Register-Forwarded Loop Kernel",
        before_items=(
            _Box("Stage 0 -> HBM -> Stage 1", "global memory round-trips", "warn"),
            _Box("Separate PRNG + Reduction", "extra kernel launches", "warn"),
        ),
        after_items=(
            _Box("Cross-Stage IR Substitution", "register forwarding + FMA", "ok"),
            _Box("Single CUDA / OpenMP Kernel", "fused PRNG + warp reduce", "ok"),
        ),
        badge="Loop",
    ),
    # --- MEM ---
    "MEM001": _BeforeAfterSpec(
        kind="memory",
        caption="Offline 2D strip packing reuses dead arena byte ranges to minimize peak static VRAM/RAM.",
        before_title="Before: Sequential Bump Allocation",
        after_title="After: 2D Strip-Packed Arena",
        before_items=(
            _Box("T0 [0..1]", "", "warn"),
            _Box("T1 [1..2]", "", "warn"),
            _Box("T2 [2..3]", "", "warn"),
        ),
        after_items=(
            _Box("T0 [0..1] | T2 [2..3]", "reuses offset 0", "ok"),
            _Box("T1 [1..2]", "minimal peak bytes", "ok"),
        ),
        badge="Pack",
    ),
    "MEM002": _BeforeAfterSpec(
        kind="memory",
        caption="Assigns liveness-colored symbolic arena slots with overflow-checked runtime byte formulas.",
        before_title="Before: Dynamic Malloc per Tensor",
        after_title="After: Symbolic Liveness-Colored Arena",
        before_items=(
            _Box("A(N) slot 0", "", "warn"),
            _Box("B(N) slot 1", "", "warn"),
            _Box("C(N) slot 2", "", "warn"),
        ),
        after_items=(
            _Box("Slot 0: A(N) -> C(N)", "reused across phases", "ok"),
            _Box("Slot 1: B(N)", "1 arena alloc, checked cap", "ok"),
        ),
        badge="Color",
    ),
    "MEM003": _BeforeAfterSpec(
        kind="chain",
        caption="Elides back-to-back unit-copy round-trips that return unchanged to the producer's arena slot.",
        before_title="Before: Redundant Copy Round-Trip",
        after_title="After: Direct Producer Slot Reuse",
        before_items=(
            _Box("copy(slot A -> slot B)", "unnecessary memcpy", "warn"),
            _Box("copy(slot B -> slot A)", "round-trip back to A", "warn"),
        ),
        after_items=(_Box("Keep value in slot A", "0 copy traffic", "ok"),),
        badge="Elide",
    ),
    "MEM004": _BeforeAfterSpec(
        kind="memory",
        caption="Elementwise steps reuse a last-use donor buffer's arena offset in place (halving peak RAM).",
        before_title="Before: Input & Output Simultaneously Live",
        after_title="After: In-Place Buffer Donation",
        before_items=(
            _Box("x (dead after y)", "", "warn"),
            _Box("y = ew(x) (new buf)", "", "warn"),
        ),
        after_items=(_Box("x -> y (same offset!)", "50% peak memory", "ok"),),
        badge="Donate",
    ),
    "MEM005": _BeforeAfterSpec(
        kind="fanin",
        caption="Recomputes shared intermediates across distinct output roots to fit tight VRAM budgets.",
        before_title="Before: Hold Shared T Across All Roots",
        after_title="After: Recompute Per Root Under Budget",
        before_items=(
            _Box("Root A (needs T)", "T kept live", "neutral"),
            _Box("Root B (needs T)", "high peak VRAM", "warn"),
            _Box("Peak = T + RootA + RootB", "may exceed max_bytes", "warn"),
        ),
        after_items=(
            _Box("Compute T -> Root A -> free T", "fits max_bytes", "ok"),
            _Box("Recompute T -> Root B", "lower peak VRAM", "ok"),
        ),
        badge="Remat",
    ),
    "MEM006": _BeforeAfterSpec(
        kind="chain",
        caption="Jointly picks internal DenseLayout orders (FP32/FP64) so GEMMs run direct without panel copies.",
        before_title="Before: Mismatched Layout -> Packed Copy",
        after_title="After: Aligned Layout -> Direct GEMM",
        before_items=(
            _Box("Producer writes C-order (i, a, b)", "mismatches consumer", "warn"),
            _Box("Packed GEMM panel copy", "extra pack/scatter traffic", "warn"),
        ),
        after_items=(
            _Box("Producer writes (i, b, a) directly", "internal DenseLayout", "ok"),
            _Box("Direct cuBLAS GEMM (0 copy)", "coexists with MEM004", "ok"),
        ),
        badge="Layout",
    ),
    "MEM007": _BeforeAfterSpec(
        kind="fanin",
        caption="Hoists immutable preparation-epoch subgraphs out of iterative loops, persisting only the frontier.",
        before_title="Before: Re-Evaluate Every Iteration",
        after_title="After: Hoisted Epoch + Minimal Frontier",
        before_items=(
            _Box("Invariant prep(S, H_core)", "repeated every iter", "warn"),
            _Box("Dynamic step(P_k)", "changes per iter", "neutral"),
            _Box("Full graph per iteration", "wasted prep work", "warn"),
        ),
        after_items=(
            _Box("Prep once -> persist frontier", "minimal liveness cut", "ok"),
            _Box("Loop runs dynamic ops only", "fast SCF / opt steps", "ok"),
        ),
        badge="Hoist",
    ),
    # --- LOW ---
    "LOW001": _BeforeAfterSpec(
        kind="chain",
        caption="Recognizes GEMM-shaped binary contractions and dispatches straight to cuBLAS / BLAS / tiled GEMM.",
        before_title="Before: Generic Contraction Loop",
        after_title="After: Direct BLAS / cuBLAS GEMM",
        before_items=(
            _Box("einsum('bik,bjk->bij', A, B)", "generic scalar loop", "warn"),
            _Box("Explicit transpose copy", "extra memory pass", "warn"),
        ),
        after_items=(
            _Box("cublasGemmEx(N, T) / BLIS", "zero-copy Tensor Core / SIMD", "ok"),
        ),
        badge="GEMM",
    ),
    "LOW002": _BeforeAfterSpec(
        kind="chain",
        caption="Replaces slow transcendental pow(x, p/q) with fast sqrt/rsqrt/cbrt + multiply chains.",
        before_title="Before: Transcendental pow()",
        after_title="After: Hardware Root + Multiply Chain",
        before_items=(
            _Box("pow(rho, 4.0 / 3.0)", "~40-100 cycles", "warn"),
            _Box("pow(r, -6.0)", "slow libm / CUDA pow()", "warn"),
        ),
        after_items=(
            _Box("rho * cbrt(rho)", "exact 1 + 1/3 chain", "ok"),
            _Box("t = 1/(r*r); t*t*t", "fast multiplies across C++/CUDA/WGSL", "ok"),
        ),
        badge="Pow",
    ),
    "LOW003": _BeforeAfterSpec(
        kind="timeline",
        caption="Schedules independent CUDA ops across parallel streams with transitive-reduced events.",
        before_title="Before: Single Serial Stream",
        after_title="After: Multi-Stream CUDA Graph",
        before_items=(
            _Box("Op A", "", "neutral"),
            _Box("Op B", "", "warn"),
            _Box("Op C", "", "warn"),
            _Box("Join", "", "neutral"),
        ),
        after_items=(
            _Box("Op A (parallel)", "", "ok"),
            _Box("Op B (parallel)", "", "ok"),
            _Box("Op C (parallel)", "", "ok"),
            _Box("Join", "events", "accent"),
        ),
        badge="DAG",
    ),
    "LOW004": _BeforeAfterSpec(
        kind="chain",
        caption="Specializes one scalar FP32/FP64 output and embeds it directly into a caller CUDA expression.",
        before_title="Before: Separate Kernel Launch",
        after_title="After: Inlined Scalar Expression",
        before_items=(
            _Box("Full multi-output Program", "unneeded branches + launch", "warn"),
        ),
        after_items=(
            _Box("Demand-pruned scalar DAG", "dead branches dropped", "ok"),
            _Box("((2.0f * (rx)) + (1.0f/2.0f))", "zero launch overhead", "ok"),
        ),
        badge="Inline",
    ),
    "LOW005": _BeforeAfterSpec(
        kind="chain",
        caption="Splits complex64/complex128 TensorIR into real graphs to reuse 100% of real backends.",
        before_title="Before: Complex TensorIR Graph",
        after_title="After: Real-Split (Re, Im) TensorIR",
        before_items=(
            _Box(
                "z = einsum(A_complex, B_complex)", "complex128 / complex64", "accent"
            ),
        ),
        after_items=(
            _Box("z__re = A_re@B_re - A_im@B_im", "reuses CPU/CUDA/WebGPU", "ok"),
            _Box("z__im = A_re@B_im + A_im@B_re", "Hermitian sym preserved", "ok"),
        ),
        badge="Split",
    ),
    "LOW006": _BeforeAfterSpec(
        kind="chain",
        caption="Inserts explicit cast boundaries and auditable PrecisionSchedule mixed-precision contracts.",
        before_title="Before: Uniform FP64 Everywhere",
        after_title="After: Auditable Mixed Precision",
        before_items=(_Box("All ops in FP64", "higher bandwidth cost", "neutral"),),
        after_items=(
            _Box("Explicit cast -> FP32 compute", "FP64 accumulation kept", "ok"),
            _Box("PrecisionSchedule provenance", "fail-closed audit trail", "accent"),
        ),
        badge="Prec",
    ),
    "LOW007": _BeforeAfterSpec(
        kind="chain",
        caption="Maps float64 tensors on WebGPU 1.0 to Dekker Double-Single vec2<f32> (~48-bit precision).",
        before_title="Before: WebGPU 1.0 (No Native f64)",
        after_title="After: Dekker Double-Single vec2<f32>",
        before_items=(
            _Box("Naive f32 sum(-20000 eV)", "catastrophic cancellation", "warn"),
        ),
        after_items=(
            _Box(
                "vec2<f32>(hi, lo) two_sum/two_prod", "~48-bit accuracy, zero ext", "ok"
            ),
        ),
        badge="DS64",
    ),
    # --- SAD ---
    "SAD001": _BeforeAfterSpec(
        kind="chain",
        caption="Replaces unstable naive chain-rule graphs on 8 smooth composite families with closed-form AD.",
        before_title="Before: Naive Chain-Rule AD",
        after_title="After: Overflow-Free Primal-Reusing AD",
        before_items=(
            _Box(
                "d/dx log(sum(exp(x))) = exp(x)/sum", "inf/inf = NaN overflow", "warn"
            ),
            _Box("d/dx (p/sum(p)) divides by S^2", "S^2 overflow/underflow", "warn"),
        ),
        after_items=(
            _Box("exp(x - lse), 1-exp(-y), y*(1-y)", "branchless, 0 overflow", "ok"),
            _Box("(bar - sum(w*bar)) / S, 2c*A@x", "infinite-order smooth", "ok"),
        ),
        badge="AD",
    ),
    "SAD005": _BeforeAfterSpec(
        kind="chain",
        caption="Guards removable singularities (norm, sinc, expm1/x) against 0/0 NaN with safe branches.",
        before_title="Before: Singular 0 / 0 at x = 0",
        after_title="After: Zero-Safe Guarded Derivative",
        before_items=(
            _Box("d/dx sqrt(sum(x^2)) = x / 0", "NaN at x = 0", "warn"),
            _Box("d/dx (sin(x)/x) -> 0 / 0", "ZeroDivisionError / NaN", "warn"),
        ),
        after_items=(
            _Box("where(r > 0, x / safe_r, 0)", "finite 0 at x = 0", "ok"),
            _Box("Taylor near 0, exact elsewhere", "accurate 1st & 2nd derivs", "ok"),
        ),
        badge="Guard",
    ),
    "SAD011": _BeforeAfterSpec(
        kind="chain",
        caption="Tracks exact polynomial degree to short-circuit zero higher-order derivatives immediately.",
        before_title="Before: Full 2nd-Order AD on Affine Graph",
        after_title="After: Degree-0 Immediate Zero",
        before_items=(
            _Box("y = A @ x + b (degree 1)", "1st deriv has degree 0", "neutral"),
            _Box(
                "Naive 2nd deriv traverses whole DAG", "builds dead zero graph", "warn"
            ),
        ),
        after_items=(
            _Box("degree(d_y) == 0 -> exact 0", "instant short-circuit", "ok"),
        ),
        badge="Deg",
    ),
    "SAD012": _BeforeAfterSpec(
        kind="chain",
        caption="Exploits variational stationarity (dE/dc == 0) to skip implicit response solves for forces.",
        before_title="Before: Full Implicit Response AD",
        after_title="After: Hellmann-Feynman Direct Partial",
        before_items=(
            _Box(
                "Solve (dR/dc) dc*/dtheta = -dR/dtheta",
                "expensive linear solve",
                "warn",
            ),
            _Box("dE/dtheta = partial + (dE/dc)*dc*", "dE/dc is already 0!", "warn"),
        ),
        after_items=(
            _Box(
                "Verify |dE/dc| <= atol, freeze c*",
                "fail-closed stationarity",
                "accent",
            ),
            _Box("dE/dtheta = partial E / partial theta", "zero response solve", "ok"),
        ),
        badge="HF",
    ),
}


def render_rule_diagram_svg(rule: OptimizationRule) -> str:
    """Return a clean, self-contained inline SVG schematic for ``rule``."""
    spec = _RULE_DIAGRAMS.get(rule.code)
    if spec is None:
        spec = _BeforeAfterSpec(
            kind="chain",
            caption=rule.summary,
            before_title="Before",
            after_title="After",
            before_items=(_Box(rule.pass_name, "unoptimized IR", "warn"),),
            after_items=(
                _Box(rule.name, f"{rule.semantics} ({rule.default_policy})", "ok"),
            ),
            badge=rule.category,
        )
    return _render_before_after_svg(rule.code, spec)


def render_pipeline_overview_svg(
    categories: Sequence[RuleCategory],
    counts_by_prefix: Mapping[str, int],
) -> str:
    """Render a clickable end-to-end compiler pipeline overview SVG for rules/index.rst."""
    slug_by_prefix = {cat.prefix: cat.slug for cat in categories}
    width = 760.0
    height = 252.0

    def _stage_link(
        prefix: str,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str,
        tone: str,
    ) -> str:
        slug = slug_by_prefix.get(prefix, prefix.lower())
        cnt = counts_by_prefix.get(prefix, 0)
        cx = x + w / 2.0
        return (
            f'<a href="#rules-category-{_esc(slug)}" class="gc-svg-link">'
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="10" class="gc-svg-node gc-svg-node-{tone}"/>'
            f'<text x="{cx:.1f}" y="{y + 20.0:.1f}" text-anchor="middle" '
            f'class="gc-svg-label">{_esc(prefix)}: {_esc(title)}</text>'
            f'<text x="{cx:.1f}" y="{y + 37.0:.1f}" text-anchor="middle" '
            f'class="gc-svg-sub">{_esc(subtitle)} ({cnt} rules)</text>'
            "</a>"
        )

    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
            'role="img" aria-label="Generative Compiler optimization pipeline overview" '
            'class="gc-diagram gc-diagram-pipeline">'
        ),
        # Row 0: Frontends banner
        '<rect x="14" y="10" width="732" height="36" rx="9" class="gc-svg-node gc-svg-node-neutral"/>',
        (
            '<text x="380" y="33" text-anchor="middle" class="gc-svg-label">'
            "Frontends: Array API 2025.12  |  PyTorch FX (torch.compile)  |  JAX Jaxpr  |  Direct TensorIR"
            "</text>"
        ),
        _arrow_down(128, 46, 66),
        # Row 1: IR Rewrites & AD (OPT -> ALG -> SAD)
        _stage_link("OPT", 14, 66, 228, 50, "Exact IR", "bit-exact cleanup", "ok"),
        _arrow_right(242, 91, 266),
        _stage_link(
            "ALG", 266, 66, 228, 50, "Algebraic", "contractions & folding", "accent"
        ),
        _arrow_right(494, 91, 518),
        _stage_link(
            "SAD", 518, 66, 228, 50, "Special AD", "stable derivatives", "accent"
        ),
        # Connect Row 1 -> Row 2
        _arrow_down(128, 116, 138),
        _arrow_down(380, 116, 138),
        _arrow_down(632, 116, 138),
        # Row 2: Fusion, Affine, Memory, Lowering
        _stage_link("FUS", 14, 138, 172, 50, "Fusion", "kernels & CSR/MLP", "neutral"),
        _arrow_right(186, 163, 202),
        _stage_link(
            "AFF", 202, 138, 172, 50, "Affine", "FP64 tiles & batch", "neutral"
        ),
        _arrow_right(374, 163, 390),
        _stage_link("MEM", 390, 138, 172, 50, "Memory", "arena, donate, layout", "ok"),
        _arrow_right(562, 163, 578),
        _stage_link(
            "LOW", 578, 138, 168, 50, "Lowering", "GEMM, streams, prec", "accent"
        ),
        # Connect Row 2 -> Targets
        _arrow_down(662, 188, 206),
        # Row 3: Targets banner
        '<rect x="14" y="206" width="732" height="36" rx="9" class="gc-svg-node gc-svg-node-ok"/>',
        (
            '<text x="380" y="229" text-anchor="middle" class="gc-svg-label">'
            "Targets: Native CPU (OpenMP/BLIS)  |  WASM SIMD128  |  CUDA Graphs (FP32/FP16/BF16/FP8/FP64)  |  WebGPU WGSL"
            "</text>"
        ),
        "</svg>",
    ]
    return "\n".join(parts)
