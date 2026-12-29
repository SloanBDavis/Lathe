"""Pure-Python SVG technical drawing writer, ASCII DXF writer, and DXF-to-Sketch reader."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

from cad.kernel.protocol import (
    Arc2D,
    Circle2D,
    Curve2D,
    HlrEdge2D,
    HlrLayer,
    HlrProjection,
    Line2D,
    Plane,
    Vec3,
)

if TYPE_CHECKING:
    from .sketch import Sketch

VIEW_DIRECTIONS: dict[str, Vec3] = {
    "front": (0.0, -1.0, 0.0),
    "back": (0.0, 1.0, 0.0),
    "top": (0.0, 0.0, 1.0),
    "bottom": (0.0, 0.0, -1.0),
    "left": (-1.0, 0.0, 0.0),
    "right": (1.0, 0.0, 0.0),
    "iso": (1.0, -1.0, 1.0),
    "iso_back": (-1.0, 1.0, 1.0),
}

THREE_VIEW_ORDER: tuple[str, ...] = ("top", "iso", "front", "right")

_DXF_LAYER_MAP: dict[HlrLayer, str] = {
    "visible": "VISIBLE",
    "hidden": "HIDDEN",
    "outline_visible": "OUTLINE",
    "outline_hidden": "HIDDEN",
    "smooth": "SMOOTH",
    "section": "SECTION",
}

_SVG_LAYER_ORDER: tuple[HlrLayer, ...] = (
    "hidden",
    "outline_hidden",
    "smooth",
    "visible",
    "outline_visible",
    "section",
)


def resolve_view_dir(view: str | Vec3) -> Vec3:
    """Resolve a preset name or explicit 3-tuple into a view direction vector."""
    if isinstance(view, str):
        key = view.strip().lower()
        if key not in VIEW_DIRECTIONS:
            valid = ", ".join(sorted(VIEW_DIRECTIONS))
            raise ValueError(f"Unknown view preset {view!r}; expected one of: {valid}")
        return VIEW_DIRECTIONS[key]
    if len(view) != 3:
        raise ValueError(f"Expected 3D view direction, got {view!r}")
    return (float(view[0]), float(view[1]), float(view[2]))


def _fmt(value: float) -> str:
    if abs(value) < 1e-12:
        value = 0.0
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _view_span(proj: HlrProjection) -> tuple[float, float]:
    w = max(proj.bbox_max[0] - proj.bbox_min[0], 0.0)
    h = max(proj.bbox_max[1] - proj.bbox_min[1], 0.0)
    return w, h


def _svg_edge_element(
    edge: HlrEdge2D,
    ox: float,
    oy: float,
    bx0: float,
    by1: float,
) -> str | None:
    def tx(x: float) -> float:
        return ox + (x - bx0)

    def ty(y: float) -> float:
        return oy + (by1 - y)

    if edge.kind == "line" and len(edge.points) >= 2:
        (x0, y0), (x1, y1) = edge.points[0], edge.points[1]
        return (
            f'<line x1="{_fmt(tx(x0))}" y1="{_fmt(ty(y0))}" '
            f'x2="{_fmt(tx(x1))}" y2="{_fmt(ty(y1))}" />'
        )
    if edge.kind == "circle" and edge.center is not None and edge.radius is not None:
        cx, cy = edge.center
        return (
            f'<circle cx="{_fmt(tx(cx))}" cy="{_fmt(ty(cy))}" '
            f'r="{_fmt(edge.radius)}" />'
        )
    if (
        edge.kind == "arc"
        and edge.center is not None
        and edge.radius is not None
        and edge.start_rad is not None
        and edge.end_rad is not None
        and len(edge.points) >= 2
    ):
        (sx, sy), (ex, ey) = edge.points[0], edge.points[1]
        span = edge.end_rad - edge.start_rad
        large_arc = 1 if span > math.pi else 0
        # Y-axis flip turns CCW (Y-up) into SVG sweep-flag=0 (CCW in Y-down).
        sweep = 0
        r = _fmt(edge.radius)
        return (
            f'<path d="M {_fmt(tx(sx))} {_fmt(ty(sy))} '
            f'A {r} {r} 0 {large_arc} {sweep} {_fmt(tx(ex))} {_fmt(ty(ey))}" />'
        )
    if edge.kind == "polyline" and len(edge.points) >= 2:
        cmds = [f"M {_fmt(tx(edge.points[0][0]))} {_fmt(ty(edge.points[0][1]))}"]
        for px, py in edge.points[1:]:
            cmds.append(f"L {_fmt(tx(px))} {_fmt(ty(py))}")
        return f'<path d="{" ".join(cmds)}" />'
    return None


def _svg_dim_elements(
    ox: float, oy: float, w: float, h: float, font_size: float
) -> list[str]:
    elems: list[str] = []
    offset = max(font_size * 1.4, 3.0)
    ext_over = max(font_size * 0.4, 1.0)
    tick = max(font_size * 0.3, 0.8)

    if w > 1e-6:
        y_base = oy + h
        y_dim = y_base + offset
        elems.append(
            f'<line x1="{_fmt(ox)}" y1="{_fmt(y_base + 0.5)}" '
            f'x2="{_fmt(ox)}" y2="{_fmt(y_dim + ext_over)}" />'
        )
        elems.append(
            f'<line x1="{_fmt(ox + w)}" y1="{_fmt(y_base + 0.5)}" '
            f'x2="{_fmt(ox + w)}" y2="{_fmt(y_dim + ext_over)}" />'
        )
        elems.append(
            f'<line x1="{_fmt(ox)}" y1="{_fmt(y_dim)}" '
            f'x2="{_fmt(ox + w)}" y2="{_fmt(y_dim)}" />'
        )
        elems.append(
            f'<line x1="{_fmt(ox - tick)}" y1="{_fmt(y_dim + tick)}" '
            f'x2="{_fmt(ox + tick)}" y2="{_fmt(y_dim - tick)}" />'
        )
        elems.append(
            f'<line x1="{_fmt(ox + w - tick)}" y1="{_fmt(y_dim + tick)}" '
            f'x2="{_fmt(ox + w + tick)}" y2="{_fmt(y_dim - tick)}" />'
        )
        elems.append(
            f'<text x="{_fmt(ox + w / 2.0)}" y="{_fmt(y_dim + font_size * 1.1)}" '
            f'text-anchor="middle" stroke="none">{w:.2f} mm</text>'
        )

    if h > 1e-6:
        x_base = ox + w
        x_dim = x_base + offset
        elems.append(
            f'<line x1="{_fmt(x_base + 0.5)}" y1="{_fmt(oy)}" '
            f'x2="{_fmt(x_dim + ext_over)}" y2="{_fmt(oy)}" />'
        )
        elems.append(
            f'<line x1="{_fmt(x_base + 0.5)}" y1="{_fmt(oy + h)}" '
            f'x2="{_fmt(x_dim + ext_over)}" y2="{_fmt(oy + h)}" />'
        )
        elems.append(
            f'<line x1="{_fmt(x_dim)}" y1="{_fmt(oy)}" '
            f'x2="{_fmt(x_dim)}" y2="{_fmt(oy + h)}" />'
        )
        elems.append(
            f'<line x1="{_fmt(x_dim - tick)}" y1="{_fmt(oy + tick)}" '
            f'x2="{_fmt(x_dim + tick)}" y2="{_fmt(oy - tick)}" />'
        )
        elems.append(
            f'<line x1="{_fmt(x_dim - tick)}" y1="{_fmt(oy + h + tick)}" '
            f'x2="{_fmt(x_dim + tick)}" y2="{_fmt(oy + h - tick)}" />'
        )
        tx = x_dim + font_size * 1.1
        ty = oy + h / 2.0
        elems.append(
            f'<text x="{_fmt(tx)}" y="{_fmt(ty)}" '
            f'text-anchor="middle" stroke="none" '
            f'transform="rotate(-90 {_fmt(tx)} {_fmt(ty)})">{h:.2f} mm</text>'
        )

    return elems


def write_svg(
    projection_or_views: HlrProjection | Mapping[str, HlrProjection],
    output_path: str | Path,
    *,
    margin_mm: float = 10.0,
    show_hidden: bool = True,
    show_dims: bool = True,
    title: str = "",
) -> Path:
    """Write a 1:1 millimeter technical drawing SVG (single view or multi-view sheet)."""
    if isinstance(projection_or_views, HlrProjection):
        views: dict[str, HlrProjection] = {"": projection_or_views}
        multi_view = False
    else:
        views = dict(projection_or_views)
        if not views:
            raise ValueError("At least one projection view is required")
        multi_view = len(views) > 1

    # Compute adaptive typography/stroke scale relative to part dimensions.
    spans = [_view_span(p) for p in views.values()]
    ref_size = max((max(w, h) for w, h in spans), default=20.0)
    ref_size = max(ref_size, 10.0)
    font_size = max(min(ref_size * 0.045, 5.0), 1.8)
    stroke_vis = max(min(ref_size * 0.004, 0.5), 0.15)
    stroke_hid = stroke_vis * 0.65
    stroke_sec = stroke_vis * 1.65
    dim_pad = max(font_size * 3.2, 7.0) if show_dims else 0.0
    label_h = (font_size * 1.8) if multi_view else 0.0
    title_h = (font_size * 2.4) if title else 0.0
    gap = max(margin_mm * 1.2, 10.0) + dim_pad

    # Place views: third-angle 2x2 layout if standard 3-view keys, else 2-col grid.
    placements: list[tuple[str, HlrProjection, float, float, float, float]] = []
    norm_keys = {k.lower(): k for k in views}
    is_third_angle = multi_view and set(norm_keys).issubset(set(THREE_VIEW_ORDER))

    if not multi_view:
        ((label, proj),) = views.items()
        w, h = _view_span(proj)
        ox = margin_mm
        oy = margin_mm + title_h
        placements.append((label, proj, ox, oy, w, h))
        total_w = 2.0 * margin_mm + max(w, 1.0) + dim_pad
        total_h = 2.0 * margin_mm + title_h + max(h, 1.0) + dim_pad
    elif is_third_angle:
        grid_names = [
            [norm_keys.get("top"), norm_keys.get("iso")],
            [norm_keys.get("front"), norm_keys.get("right")],
        ]
        col_widths = [0.0, 0.0]
        row_heights = [0.0, 0.0]
        for r in range(2):
            for c in range(2):
                k = grid_names[r][c]
                if k is not None:
                    w, h = _view_span(views[k])
                    col_widths[c] = max(col_widths[c], w)
                    row_heights[r] = max(row_heights[r], h)
        col_x = [margin_mm, margin_mm + col_widths[0] + gap]
        row_y = [
            margin_mm + title_h + label_h,
            margin_mm + title_h + label_h + row_heights[0] + gap + label_h,
        ]
        for r in range(2):
            for c in range(2):
                k = grid_names[r][c]
                if k is None:
                    continue
                proj = views[k]
                w, h = _view_span(proj)
                ox = col_x[c] + 0.5 * (col_widths[c] - w)
                oy = row_y[r] + 0.5 * (row_heights[r] - h)
                placements.append((k, proj, ox, oy, w, h))
        total_w = 2.0 * margin_mm + col_widths[0] + gap + col_widths[1] + dim_pad
        total_h = (
            2.0 * margin_mm
            + title_h
            + 2.0 * label_h
            + row_heights[0]
            + gap
            + row_heights[1]
            + dim_pad
        )
    else:
        keys = list(views.keys())
        ncols = 2 if len(keys) > 1 else 1
        nrows = math.ceil(len(keys) / ncols)
        col_widths = [0.0] * ncols
        row_heights = [0.0] * nrows
        for idx, k in enumerate(keys):
            r, c = divmod(idx, ncols)
            w, h = _view_span(views[k])
            col_widths[c] = max(col_widths[c], w)
            row_heights[r] = max(row_heights[r], h)
        col_x = [margin_mm]
        for c in range(1, ncols):
            col_x.append(col_x[-1] + col_widths[c - 1] + gap)
        row_y = [margin_mm + title_h + label_h]
        for r in range(1, nrows):
            row_y.append(row_y[-1] + row_heights[r - 1] + gap + label_h)
        for idx, k in enumerate(keys):
            r, c = divmod(idx, ncols)
            proj = views[k]
            w, h = _view_span(proj)
            ox = col_x[c] + 0.5 * (col_widths[c] - w)
            oy = row_y[r] + 0.5 * (row_heights[r] - h)
            placements.append((k, proj, ox, oy, w, h))
        total_w = (
            2.0 * margin_mm
            + sum(col_widths)
            + gap * max(ncols - 1, 0)
            + dim_pad
        )
        total_h = (
            2.0 * margin_mm
            + title_h
            + nrows * label_h
            + sum(row_heights)
            + gap * max(nrows - 1, 0)
            + dim_pad
        )

    dash_len = _fmt(max(stroke_vis * 7.0, 2.5))
    gap_len = _fmt(max(stroke_vis * 4.2, 1.5))
    dash_attr = f"{dash_len},{gap_len}"

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{_fmt(total_w)}mm" height="{_fmt(total_h)}mm" '
            f'viewBox="0 0 {_fmt(total_w)} {_fmt(total_h)}">'
        ),
        "  <style>",
        f"    .visible, .outline_visible {{ stroke: #111827; stroke-width: {_fmt(stroke_vis)}; fill: none; stroke-linecap: round; stroke-linejoin: round; }}",
        f"    .hidden, .outline_hidden {{ stroke: #6b7280; stroke-width: {_fmt(stroke_hid)}; stroke-dasharray: {dash_attr}; fill: none; stroke-linecap: round; }}",
        f"    .smooth {{ stroke: #9ca3af; stroke-width: {_fmt(stroke_hid * 0.9)}; fill: none; }}",
        f"    .section {{ stroke: #b91c1c; stroke-width: {_fmt(stroke_sec)}; fill: none; stroke-linecap: round; stroke-linejoin: round; }}",
        f"    .dims {{ stroke: #2563eb; stroke-width: {_fmt(stroke_hid * 0.85)}; fill: #2563eb; font-family: sans-serif; font-size: {_fmt(font_size)}px; }}",
        f"    .view-label {{ fill: #1f2937; font-family: sans-serif; font-size: {_fmt(font_size * 1.1)}px; font-weight: bold; }}",
        f"    .drawing-title {{ fill: #111827; font-family: sans-serif; font-size: {_fmt(font_size * 1.4)}px; font-weight: bold; }}",
        "  </style>",
        f'  <rect x="0" y="0" width="{_fmt(total_w)}" height="{_fmt(total_h)}" fill="#ffffff" />',
    ]

    if title:
        lines.append(
            f'  <text class="drawing-title" x="{_fmt(margin_mm)}" '
            f'y="{_fmt(margin_mm + font_size * 1.3)}">{escape(title)}</text>'
        )

    for label, proj, ox, oy, w, h in placements:
        bx0 = proj.bbox_min[0]
        by1 = proj.bbox_max[1]
        view_id = escape(label.lower() if label else "view")
        lines.append(f'  <g id="view-{view_id}">')
        if label:
            lines.append(
                f'    <text class="view-label" x="{_fmt(ox)}" '
                f'y="{_fmt(oy - font_size * 0.5)}">{escape(label.upper())}</text>'
            )

        by_layer: dict[HlrLayer, list[str]] = {layer: [] for layer in _SVG_LAYER_ORDER}
        for edge in proj.edges:
            if not show_hidden and edge.layer in ("hidden", "outline_hidden"):
                continue
            elem = _svg_edge_element(edge, ox, oy, bx0, by1)
            if elem is not None:
                by_layer[edge.layer].append(elem)

        for layer in _SVG_LAYER_ORDER:
            elems = by_layer[layer]
            if not elems:
                continue
            extra = (
                f' stroke-dasharray="{dash_attr}"'
                if layer in ("hidden", "outline_hidden")
                else ""
            )
            lines.append(f'    <g class="{layer}"{extra}>')
            for elem in elems:
                lines.append(f"      {elem}")
            lines.append("    </g>")

        if show_dims and (w > 1e-6 or h > 1e-6):
            lines.append('    <g class="dims">')
            for elem in _svg_dim_elements(ox, oy, w, h, font_size):
                lines.append(f"      {elem}")
            lines.append("    </g>")

        lines.append("  </g>")

    lines.append("</svg>")
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def _dxf_pair(code: int, value: object) -> list[str]:
    if isinstance(value, float):
        if abs(value) < 1e-12:
            value = 0.0
        text = f"{value:.6f}"
    else:
        text = str(value)
    return [str(code), text]


def write_dxf(
    projection: HlrProjection,
    output_path: str | Path,
    *,
    include_hidden: bool = True,
) -> Path:
    """Write a standards-compliant AC1015 (AutoCAD 2000) millimeter ASCII DXF file."""
    out: list[str] = []

    def emit(code: int, value: object) -> None:
        out.extend(_dxf_pair(code, value))

    handle_seq = 10

    def next_handle() -> str:
        nonlocal handle_seq
        handle_seq += 1
        return f"{handle_seq:X}"

    # HEADER section
    emit(0, "SECTION")
    emit(2, "HEADER")
    emit(9, "$ACADVER")
    emit(1, "AC1015")
    emit(9, "$INSUNITS")
    emit(70, 4)  # 4 = Millimeters
    emit(9, "$MEASUREMENT")
    emit(70, 1)  # 1 = Metric
    emit(9, "$EXTMIN")
    emit(10, projection.bbox_min[0])
    emit(20, projection.bbox_min[1])
    emit(30, 0.0)
    emit(9, "$EXTMAX")
    emit(10, projection.bbox_max[0])
    emit(20, projection.bbox_max[1])
    emit(30, 0.0)
    emit(0, "ENDSEC")

    # TABLES section (LTYPE + LAYER)
    emit(0, "SECTION")
    emit(2, "TABLES")

    emit(0, "TABLE")
    emit(2, "LTYPE")
    emit(5, next_handle())
    emit(100, "AcDbSymbolTable")
    emit(70, 2)

    emit(0, "LTYPE")
    emit(5, next_handle())
    emit(100, "AcDbSymbolTableRecord")
    emit(100, "AcDbLinetypeTableRecord")
    emit(2, "CONTINUOUS")
    emit(70, 0)
    emit(3, "Solid line")
    emit(72, 65)
    emit(73, 0)
    emit(40, 0.0)

    emit(0, "LTYPE")
    emit(5, next_handle())
    emit(100, "AcDbSymbolTableRecord")
    emit(100, "AcDbLinetypeTableRecord")
    emit(2, "DASHED")
    emit(70, 0)
    emit(3, "Dashed __ __ __")
    emit(72, 65)
    emit(73, 2)
    emit(40, 4.0)
    emit(49, 2.5)
    emit(74, 0)
    emit(49, -1.5)
    emit(74, 0)

    emit(0, "ENDTAB")

    layers = (
        ("0", 7, "CONTINUOUS"),
        ("VISIBLE", 7, "CONTINUOUS"),
        ("HIDDEN", 8, "DASHED"),
        ("OUTLINE", 7, "CONTINUOUS"),
        ("SECTION", 1, "CONTINUOUS"),
        ("SMOOTH", 9, "CONTINUOUS"),
    )
    emit(0, "TABLE")
    emit(2, "LAYER")
    emit(5, next_handle())
    emit(100, "AcDbSymbolTable")
    emit(70, len(layers))
    for name, color, ltype in layers:
        emit(0, "LAYER")
        emit(5, next_handle())
        emit(100, "AcDbSymbolTableRecord")
        emit(100, "AcDbLayerTableRecord")
        emit(2, name)
        emit(70, 0)
        emit(62, color)
        emit(6, ltype)
    emit(0, "ENDTAB")
    emit(0, "ENDSEC")

    # ENTITIES section
    emit(0, "SECTION")
    emit(2, "ENTITIES")
    for edge in projection.edges:
        if not include_hidden and edge.layer in ("hidden", "outline_hidden"):
            continue
        dxf_layer = _DXF_LAYER_MAP.get(edge.layer, "VISIBLE")
        if edge.kind == "line" and len(edge.points) >= 2:
            (x0, y0), (x1, y1) = edge.points[0], edge.points[1]
            emit(0, "LINE")
            emit(5, next_handle())
            emit(100, "AcDbEntity")
            emit(8, dxf_layer)
            emit(100, "AcDbLine")
            emit(10, x0)
            emit(20, y0)
            emit(30, 0.0)
            emit(11, x1)
            emit(21, y1)
            emit(31, 0.0)
        elif (
            edge.kind == "circle"
            and edge.center is not None
            and edge.radius is not None
        ):
            cx, cy = edge.center
            emit(0, "CIRCLE")
            emit(5, next_handle())
            emit(100, "AcDbEntity")
            emit(8, dxf_layer)
            emit(100, "AcDbCircle")
            emit(10, cx)
            emit(20, cy)
            emit(30, 0.0)
            emit(40, edge.radius)
        elif (
            edge.kind == "arc"
            and edge.center is not None
            and edge.radius is not None
            and edge.start_rad is not None
            and edge.end_rad is not None
        ):
            cx, cy = edge.center
            start_deg = math.degrees(edge.start_rad) % 360.0
            end_deg = math.degrees(edge.end_rad) % 360.0
            emit(0, "ARC")
            emit(5, next_handle())
            emit(100, "AcDbEntity")
            emit(8, dxf_layer)
            emit(100, "AcDbCircle")
            emit(10, cx)
            emit(20, cy)
            emit(30, 0.0)
            emit(40, edge.radius)
            emit(100, "AcDbArc")
            emit(50, start_deg)
            emit(51, end_deg)
        elif edge.kind == "polyline" and len(edge.points) >= 2:
            pts = list(edge.points)
            closed = len(pts) >= 3 and math.hypot(
                pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]
            ) < 1e-6
            if closed:
                pts = pts[:-1]
            emit(0, "LWPOLYLINE")
            emit(5, next_handle())
            emit(100, "AcDbEntity")
            emit(8, dxf_layer)
            emit(100, "AcDbPolyline")
            emit(90, len(pts))
            emit(70, 1 if closed else 0)
            for px, py in pts:
                emit(10, px)
                emit(20, py)

    emit(0, "ENDSEC")
    emit(0, "EOF")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dest


# --- Pure-Python ASCII DXF reader -> Sketch ---


def _read_dxf_pairs(path: Path) -> list[tuple[int, str]]:
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    pairs: list[tuple[int, str]] = []
    i = 0
    n = len(raw_lines)
    while i + 1 < n:
        code_str = raw_lines[i].strip()
        val_str = raw_lines[i + 1].strip()
        i += 2
        if not code_str:
            continue
        try:
            code = int(code_str)
        except ValueError:
            continue
        pairs.append((code, val_str))
    return pairs


_DXF_INSUNITS_TO_MM: dict[int, float] = {
    0: 1.0,  # Unitless (assume millimeters)
    1: 25.4,  # Inches
    2: 304.8,  # Feet
    4: 1.0,  # Millimeters
    5: 10.0,  # Centimeters
    6: 1000.0,  # Meters
    8: 25.4e-6,  # Microinches
    9: 0.0254,  # Mils
    10: 914.4,  # Yards
    13: 1e-3,  # Microns
    14: 100.0,  # Decimeters
}


def _extract_header_unit_scale(pairs: Sequence[tuple[int, str]]) -> float:
    """Read DXF HEADER $INSUNITS and return scale factor to millimeters."""
    in_header = False
    curr_var: str | None = None
    i = 0
    n = len(pairs)
    while i < n:
        code, val = pairs[i]
        if not in_header:
            if (
                code == 0
                and val.upper() == "SECTION"
                and i + 1 < n
                and pairs[i + 1][0] == 2
                and pairs[i + 1][1].upper() == "HEADER"
            ):
                in_header = True
                i += 2
                continue
            i += 1
            continue

        if code == 0 and val.upper() in ("ENDSEC", "EOF"):
            break
        if code == 9:
            curr_var = val.upper()
        elif curr_var == "$INSUNITS" and code == 70:
            try:
                unit_code = int(val)
            except ValueError as exc:
                raise ValueError(f"Invalid DXF $INSUNITS value: {val!r}") from exc
            if unit_code not in _DXF_INSUNITS_TO_MM:
                raise ValueError(f"Unsupported DXF $INSUNITS code: {unit_code}")
            return _DXF_INSUNITS_TO_MM[unit_code]
        i += 1
    return 1.0


def _ocs_xy_transform(
    fields: Sequence[tuple[int, str]], etype: str
) -> tuple[float, float]:
    """Validate OCS extrusion vector (210/220/230) is parallel to +-Z and return (x_sign, z_sign)."""
    nx, ny, nz = 0.0, 0.0, 1.0
    has_ext = False
    for code, val in fields:
        if code == 210:
            nx = float(val)
            has_ext = True
        elif code == 220:
            ny = float(val)
            has_ext = True
        elif code == 230:
            nz = float(val)
            has_ext = True
    if not has_ext:
        return 1.0, 1.0
    norm = math.hypot(nx, ny, nz)
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"Degenerate DXF extrusion direction on {etype}")
    nx, ny, nz = nx / norm, ny / norm, nz / norm
    if abs(nx) > 1e-6 or abs(ny) > 1e-6 or abs(abs(nz) - 1.0) > 1e-6:
        raise ValueError(
            f"Unsupported nonplanar DXF {etype} with extrusion direction ({nx:.6g}, {ny:.6g}, {nz:.6g})"
        )
    # By the DXF Arbitrary Axis Algorithm:
    # N = (0, 0, +1) -> Ax = (+1, 0, 0), Ay = (0, +1, 0)
    # N = (0, 0, -1) -> Ax = (-1, 0, 0), Ay = (0, +1, 0)
    return (1.0, 1.0) if nz > 0.0 else (-1.0, -1.0)


def _mirror_curve_x(curve: Line2D | Arc2D, x_sign: float) -> Line2D | Arc2D:
    if x_sign >= 0.0:
        return curve
    if isinstance(curve, Line2D):
        return Line2D((-curve.start[0], curve.start[1]), (-curve.end[0], curve.end[1]))
    return Arc2D(
        (-curve.start[0], curve.start[1]),
        (-curve.mid[0], curve.mid[1]),
        (-curve.end[0], curve.end[1]),
    )


def _extract_entities_section(
    pairs: Sequence[tuple[int, str]],
) -> list[tuple[str, list[tuple[int, str]]]]:
    in_entities = False
    entities: list[tuple[str, list[tuple[int, str]]]] = []
    curr_type: str | None = None
    curr_pairs: list[tuple[int, str]] = []

    i = 0
    n = len(pairs)
    while i < n:
        code, val = pairs[i]
        if not in_entities:
            if (
                code == 0
                and val.upper() == "SECTION"
                and i + 1 < n
                and pairs[i + 1][0] == 2
                and pairs[i + 1][1].upper() == "ENTITIES"
            ):
                in_entities = True
                i += 2
                continue
            i += 1
            continue

        if code == 0:
            if curr_type is not None:
                entities.append((curr_type, curr_pairs))
                curr_type = None
                curr_pairs = []
            upper = val.upper()
            if upper in ("ENDSEC", "EOF"):
                break
            curr_type = upper
        elif curr_type is not None:
            curr_pairs.append((code, val))
        i += 1

    if curr_type is not None:
        entities.append((curr_type, curr_pairs))
    return entities


def _bulge_to_curve(
    p0: tuple[float, float], p1: tuple[float, float], bulge: float
) -> Curve2D | None:
    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-7:
        return None
    if abs(bulge) < 1e-9:
        return Line2D(p0, p1)
    mx = 0.5 * (p0[0] + p1[0])
    my = 0.5 * (p0[1] + p1[1])
    hx = 0.5 * (p1[0] - p0[0])
    hy = 0.5 * (p1[1] - p0[1])
    mid = (mx + bulge * hy, my - bulge * hx)
    return Arc2D(p0, mid, p1)


def _curve_endpoints(curve: Line2D | Arc2D) -> tuple[tuple[float, float], tuple[float, float]]:
    return curve.start, curve.end


def _reverse_curve(curve: Line2D | Arc2D) -> Line2D | Arc2D:
    if isinstance(curve, Line2D):
        return Line2D(curve.end, curve.start)
    return Arc2D(curve.end, curve.mid, curve.start)


def _snap_curve(
    curve: Line2D | Arc2D,
    new_start: tuple[float, float] | None = None,
    new_end: tuple[float, float] | None = None,
) -> Line2D | Arc2D:
    s = curve.start if new_start is None else new_start
    e = curve.end if new_end is None else new_end
    if isinstance(curve, Line2D):
        return Line2D(s, e)
    return Arc2D(s, curve.mid, e)


def _dedup_key(curve: Curve2D, ndigits: int = 4) -> tuple:
    def q(p: tuple[float, float]) -> tuple[float, float]:
        return (round(p[0], ndigits) + 0.0, round(p[1], ndigits) + 0.0)

    if isinstance(curve, Circle2D):
        return ("C", q(curve.center), round(curve.radius, ndigits) + 0.0)
    if isinstance(curve, Line2D):
        a, b = q(curve.start), q(curve.end)
        return ("L", (a, b) if a <= b else (b, a))
    if isinstance(curve, Arc2D):
        a, m, b = q(curve.start), q(curve.mid), q(curve.end)
        return ("A", (a, m, b) if a <= b else (b, m, a))
    return ("O", repr(curve))


def _chain_open_curves(
    segments: list[Line2D | Arc2D], tol: float = 1e-4
) -> tuple[list[list[Curve2D]], list[list[Curve2D]]]:
    """Chain unordered open segments into closed loops and remaining open chains."""
    used = [False] * len(segments)
    closed_loops: list[list[Curve2D]] = []
    open_chains: list[list[Curve2D]] = []

    def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    for i in range(len(segments)):
        if used[i]:
            continue
        used[i] = True
        chain: list[Line2D | Arc2D] = [segments[i]]

        # Extend forward from chain[-1].end
        while True:
            tip = chain[-1].end
            if len(chain) >= 1 and dist(tip, chain[0].start) <= tol and len(chain) >= 2:
                break
            best_j = -1
            best_d = tol
            best_rev = False
            for j, seg in enumerate(segments):
                if used[j]:
                    continue
                d_s = dist(tip, seg.start)
                if d_s <= best_d:
                    best_d = d_s
                    best_j = j
                    best_rev = False
                d_e = dist(tip, seg.end)
                if d_e <= best_d:
                    best_d = d_e
                    best_j = j
                    best_rev = True
            if best_j < 0:
                break
            used[best_j] = True
            nxt = _reverse_curve(segments[best_j]) if best_rev else segments[best_j]
            nxt = _snap_curve(nxt, new_start=tip)
            chain.append(nxt)

        # Extend backward from chain[0].start if not yet closed
        while dist(chain[-1].end, chain[0].start) > tol:
            head = chain[0].start
            best_j = -1
            best_d = tol
            best_rev = False
            for j, seg in enumerate(segments):
                if used[j]:
                    continue
                d_e = dist(head, seg.end)
                if d_e <= best_d:
                    best_d = d_e
                    best_j = j
                    best_rev = False
                d_s = dist(head, seg.start)
                if d_s <= best_d:
                    best_d = d_s
                    best_j = j
                    best_rev = True
            if best_j < 0:
                break
            used[best_j] = True
            prv = _reverse_curve(segments[best_j]) if best_rev else segments[best_j]
            prv = _snap_curve(prv, new_end=head)
            chain.insert(0, prv)

        if dist(chain[-1].end, chain[0].start) <= tol:
            chain[-1] = _snap_curve(chain[-1], new_end=chain[0].start)
            closed_loops.append(list(chain))
        else:
            open_chains.append(list(chain))

    return closed_loops, open_chains


def _arc_circle_params(
    arc: Arc2D,
) -> tuple[float, float, float, float, float] | None:
    """Return (cx, cy, r, start_angle, signed_span) for an Arc2D, or None if collinear."""
    ax, ay = arc.start
    bx, by = arc.mid
    cx, cy = arc.end
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return None
    ux = (
        (ax * ax + ay * ay) * (by - cy)
        + (bx * bx + by * by) * (cy - ay)
        + (cx * cx + cy * cy) * (ay - by)
    ) / d
    uy = (
        (ax * ax + ay * ay) * (cx - bx)
        + (bx * bx + by * by) * (ax - cx)
        + (cx * cx + cy * cy) * (bx - ax)
    ) / d
    r = math.hypot(ax - ux, ay - uy)
    a0 = math.atan2(ay - uy, ax - ux)
    am = math.atan2(by - uy, bx - ux)
    a1 = math.atan2(cy - uy, cx - ux)
    span = (a1 - a0) % math.tau
    if (am - a0) % math.tau > span:
        span -= math.tau
    return ux, uy, r, a0, span


def _loop_area(loop: Sequence[Curve2D]) -> float:
    """Compute exact area enclosed by a closed 2D loop of lines, arcs, or a circle."""
    if len(loop) == 1 and isinstance(loop[0], Circle2D):
        r = loop[0].radius
        return math.pi * r * r
    signed = 0.0
    for curve in loop:
        if isinstance(curve, (Line2D, Arc2D)):
            x0, y0 = curve.start
            x1, y1 = curve.end
            signed += 0.5 * (x0 * y1 - x1 * y0)
            if isinstance(curve, Arc2D):
                params = _arc_circle_params(curve)
                if params is not None:
                    _, _, r, _, span = params
                    signed += 0.5 * r * r * (span - math.sin(span))
    return abs(signed)


def _point_in_polygon(
    pt: tuple[float, float], poly: Sequence[tuple[float, float]]
) -> bool:
    px, py = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i - 1]
        x1, y1 = poly[i]
        if (y0 > py) != (y1 > py):
            x_int = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
            if px < x_int:
                inside = not inside
    return inside


def _point_in_loop(
    pt: tuple[float, float], loop: Sequence[Curve2D], tol: float = 1e-6
) -> bool:
    """Analytically test whether pt lies inside a closed loop of lines, arcs, or a circle."""
    px, py = pt
    if len(loop) == 1 and isinstance(loop[0], Circle2D):
        cx, cy = loop[0].center
        return math.hypot(px - cx, py - cy) < loop[0].radius - tol

    chord_poly = [c.start for c in loop if isinstance(c, (Line2D, Arc2D))]
    inside = _point_in_polygon(pt, chord_poly) if len(chord_poly) >= 3 else False

    # Each circular arc adds or subtracts (mod 2) the exact circular segment bounded by
    # the arc and its chord (start -> end).
    for curve in loop:
        if not isinstance(curve, Arc2D):
            continue
        params = _arc_circle_params(curve)
        if params is None:
            continue
        ux, uy, r, _, _ = params
        if math.hypot(px - ux, py - uy) < r - tol:
            ax, ay = curve.start
            bx, by = curve.end
            mx, my = curve.mid
            dx, dy = bx - ax, by - ay
            c_mid = dx * (my - ay) - dy * (mx - ax)
            c_pt = dx * (py - ay) - dy * (px - ax)
            if c_mid * c_pt > 0.0:
                inside = not inside
    return inside


def _point_near_loop_chord(pt: tuple[float, float], loop: Sequence[Curve2D]) -> bool:
    """Return True if pt lies numerically on any chord or edge line of loop."""
    px, py = pt
    for curve in loop:
        if isinstance(curve, (Line2D, Arc2D)):
            ax, ay = curve.start
            bx, by = curve.end
            length = math.hypot(bx - ax, by - ay)
            if length > 1e-12:
                dist_line = abs((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / length
                if dist_line < 1e-7:
                    return True
    return False


def _loop_probe_points(loop: Sequence[Curve2D]) -> list[tuple[float, float]]:
    """Return representative boundary points on loop for containment classification."""
    pts: list[tuple[float, float]] = []
    for curve in loop:
        if isinstance(curve, Circle2D):
            cx, cy = curve.center
            r = curve.radius
            for k in range(8):
                ang = math.tau * k / 8.0 + 0.13
                pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        elif isinstance(curve, Line2D):
            ax, ay = curve.start
            bx, by = curve.end
            pts.append((0.5 * (ax + bx), 0.5 * (ay + by)))
            pts.append((0.25 * ax + 0.75 * bx, 0.25 * ay + 0.75 * by))
        elif isinstance(curve, Arc2D):
            pts.append(curve.mid)
            params = _arc_circle_params(curve)
            if params is not None:
                ux, uy, r, a0, span = params
                a_q = a0 + 0.25 * span
                pts.append((ux + r * math.cos(a_q), uy + r * math.sin(a_q)))
    return pts


def _loop_inside_loop(
    inner: Sequence[Curve2D], outer: Sequence[Curve2D], tol: float = 1e-5
) -> bool:
    """Return True if closed loop `inner` lies strictly inside closed loop `outer`."""
    if (
        len(inner) == 1
        and isinstance(inner[0], Circle2D)
        and len(outer) == 1
        and isinstance(outer[0], Circle2D)
    ):
        c_in, c_out = inner[0], outer[0]
        dist_centers = math.hypot(
            c_in.center[0] - c_out.center[0], c_in.center[1] - c_out.center[1]
        )
        return (
            c_in.radius < c_out.radius - tol
            and dist_centers + c_in.radius <= c_out.radius + tol
        )

    probes = _loop_probe_points(inner)
    if not probes:
        return False

    if len(outer) == 1 and isinstance(outer[0], Circle2D):
        cx, cy = outer[0].center
        r = outer[0].radius
        dists = [math.hypot(px - cx, py - cy) for px, py in probes]
        return max(dists) <= r + tol and min(dists) < r - tol

    non_chord = [pt for pt in probes if not _point_near_loop_chord(pt, outer)]
    candidates = non_chord if non_chord else probes
    return all(_point_in_loop(pt, outer, tol=0.0) for pt in candidates)


def read_dxf_to_sketch(
    path: str | Path,
    *,
    layer: str | None = None,
    plane: Plane | None = None,
) -> Sketch:
    """Parse a 2D ASCII DXF file (LINE, ARC, CIRCLE, LWPOLYLINE) into a Sketch."""
    from .sketch import Sketch

    dxf_path = Path(path)
    if not dxf_path.is_file():
        raise FileNotFoundError(f"DXF file not found: {dxf_path}")

    pairs = _read_dxf_pairs(dxf_path)
    unit_scale = _extract_header_unit_scale(pairs)
    raw_entities = _extract_entities_section(pairs)

    def entity_layer(fields: Sequence[tuple[int, str]]) -> str:
        for code, val in fields:
            if code == 8:
                return val
        return "0"

    if layer is not None:
        target_upper = layer.upper()
        filtered = [
            (etype, fields)
            for etype, fields in raw_entities
            if entity_layer(fields).upper() == target_upper
        ]
    else:
        non_hidden = [
            (etype, fields)
            for etype, fields in raw_entities
            if entity_layer(fields).upper() != "HIDDEN"
        ]
        filtered = non_hidden if non_hidden else raw_entities

    closed_loops: list[list[Curve2D]] = []
    open_segments: list[Line2D | Arc2D] = []
    seen_keys: set[tuple] = set()
    ref_z: float | None = None

    def check_plane_z(z_val: float, etype: str) -> None:
        nonlocal ref_z
        if ref_z is None:
            ref_z = z_val
        elif abs(z_val - ref_z) > 1e-4:
            raise ValueError(
                f"Unsupported nonplanar DXF {etype} at z={z_val:.6g} (expected z={ref_z:.6g})"
            )

    def add_circle(c: Circle2D) -> None:
        key = _dedup_key(c)
        if key not in seen_keys:
            seen_keys.add(key)
            closed_loops.append([c])

    def add_segment(seg: Line2D | Arc2D) -> None:
        key = _dedup_key(seg)
        if key not in seen_keys:
            seen_keys.add(key)
            open_segments.append(seg)

    for etype, fields in filtered:
        if etype == "LINE":
            vals = {code: val for code, val in fields}
            try:
                x0 = float(vals[10]) * unit_scale
                y0 = float(vals[20]) * unit_scale
                z0 = float(vals.get(30, "0.0")) * unit_scale
                x1 = float(vals[11]) * unit_scale
                y1 = float(vals[21]) * unit_scale
                z1 = float(vals.get(31, "0.0")) * unit_scale
            except (KeyError, ValueError):
                continue
            if abs(z1 - z0) > 1e-4:
                raise ValueError(
                    f"Unsupported nonplanar 3D DXF LINE spanning z={z0:.6g} to z={z1:.6g}"
                )
            check_plane_z(z0, etype)
            if math.hypot(x1 - x0, y1 - y0) > 1e-7:
                add_segment(Line2D((x0, y0), (x1, y1)))

        elif etype == "CIRCLE":
            x_sign, z_sign = _ocs_xy_transform(fields, etype)
            vals = {code: val for code, val in fields}
            try:
                cx = float(vals[10]) * unit_scale
                cy = float(vals[20]) * unit_scale
                cz = float(vals.get(30, "0.0")) * unit_scale
                r = float(vals[40]) * unit_scale
            except (KeyError, ValueError):
                continue
            check_plane_z(z_sign * cz, etype)
            if r > 1e-7:
                add_circle(Circle2D((x_sign * cx, cy), r))

        elif etype == "ARC":
            x_sign, z_sign = _ocs_xy_transform(fields, etype)
            vals = {code: val for code, val in fields}
            try:
                cx = float(vals[10]) * unit_scale
                cy = float(vals[20]) * unit_scale
                cz = float(vals.get(30, "0.0")) * unit_scale
                r = float(vals[40]) * unit_scale
                start_deg = float(vals[50])
                end_deg = float(vals[51])
            except (KeyError, ValueError):
                continue
            check_plane_z(z_sign * cz, etype)
            if r <= 1e-7:
                continue
            s_rad = math.radians(start_deg)
            e_rad = math.radians(end_deg)
            span = (e_rad - s_rad) % math.tau
            if span < 1e-7 or abs(span - math.tau) < 1e-7:
                add_circle(Circle2D((x_sign * cx, cy), r))
            else:
                m_rad = s_rad + 0.5 * span
                p_start = (
                    x_sign * (cx + r * math.cos(s_rad)),
                    cy + r * math.sin(s_rad),
                )
                p_mid = (
                    x_sign * (cx + r * math.cos(m_rad)),
                    cy + r * math.sin(m_rad),
                )
                p_end = (
                    x_sign * (cx + r * math.cos(e_rad)),
                    cy + r * math.sin(e_rad),
                )
                add_segment(Arc2D(p_start, p_mid, p_end))

        elif etype == "LWPOLYLINE":
            x_sign, z_sign = _ocs_xy_transform(fields, etype)
            flags = 0
            elev = 0.0
            verts: list[list[float]] = []
            for code, val in fields:
                if code == 70:
                    try:
                        flags = int(val)
                    except ValueError:
                        flags = 0
                elif code == 38:
                    try:
                        elev = float(val) * unit_scale
                    except ValueError:
                        elev = 0.0
                elif code == 10:
                    try:
                        verts.append([float(val) * unit_scale, 0.0, 0.0])
                    except ValueError:
                        continue
                elif code == 20 and verts:
                    try:
                        verts[-1][1] = float(val) * unit_scale
                    except ValueError:
                        continue
                elif code == 42 and verts:
                    try:
                        verts[-1][2] = float(val)
                    except ValueError:
                        continue
            if len(verts) < 2:
                continue
            check_plane_z(z_sign * elev, etype)
            is_closed = bool(flags & 1)
            poly_segs: list[Line2D | Arc2D] = []
            count = len(verts) if is_closed else len(verts) - 1
            for idx in range(count):
                v0 = verts[idx]
                v1 = verts[(idx + 1) % len(verts)]
                curve = _bulge_to_curve((v0[0], v0[1]), (v1[0], v1[1]), v0[2])
                if curve is not None:
                    poly_segs.append(_mirror_curve_x(curve, x_sign))
            if not poly_segs:
                continue
            if is_closed and math.hypot(
                poly_segs[-1].end[0] - poly_segs[0].start[0],
                poly_segs[-1].end[1] - poly_segs[0].start[1],
            ) < 1e-4:
                poly_segs[-1] = _snap_curve(poly_segs[-1], new_end=poly_segs[0].start)
                closed_loops.append(list(poly_segs))
            else:
                for seg in poly_segs:
                    add_segment(seg)

    chained_closed, open_chains = _chain_open_curves(open_segments)
    closed_loops.extend(chained_closed)

    sketch = Sketch(plane or Plane.xy())
    if closed_loops:
        if open_chains:
            raise ValueError(
                f"DXF contains {len(open_chains)} unconsumed open curve chain(s) alongside closed profiles"
            )
        scored = [(_loop_area(loop), loop) for loop in closed_loops]
        scored.sort(key=lambda item: item[0], reverse=True)

        _, outer_loop = scored[0]
        sketch._curves = list(outer_loop)
        first_curve = outer_loop[0]
        if isinstance(first_curve, (Line2D, Arc2D)):
            sketch._start = first_curve.start
            sketch._cursor = first_curve.start

        inner_loops = [loop for _, loop in scored[1:]]
        for inner_loop in inner_loops:
            if not _loop_inside_loop(inner_loop, outer_loop):
                raise ValueError(
                    "DXF contains multiple disconnected outer profiles; "
                    "Sketch supports a single outer loop (filter by layer or split profiles)"
                )

        # Reject nested islands inside holes (nesting depth >= 2).
        for i, hole_a in enumerate(inner_loops):
            for hole_b in inner_loops[i + 1 :]:
                if _loop_inside_loop(hole_b, hole_a):
                    raise ValueError(
                        "DXF contains a nested island profile inside a hole; "
                        "Sketch supports a single outer loop with holes"
                    )

        for inner_loop in inner_loops:
            sketch._holes.append(tuple(inner_loop))
        return sketch

    if open_chains:
        if len(open_chains) > 1:
            raise ValueError(
                f"DXF contains {len(open_chains)} disconnected open chains; "
                "Sketch supports a single open chain"
            )
        chain = open_chains[0]
        sketch._curves = list(chain)
        if isinstance(chain[0], (Line2D, Arc2D)):
            sketch._start = chain[0].start
        if isinstance(chain[-1], (Line2D, Arc2D)):
            sketch._cursor = chain[-1].end
        return sketch

    raise ValueError(f"No supported 2D DXF entities found in {dxf_path}")
