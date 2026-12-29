"""Orthographic CAD views with shared projection and clipping for both backends."""

import logging
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cad.kernel.protocol import Tessellation, Vec3

from .artifacts import PALETTE
from .models import CameraSpec, SectionPlaneSpec

Bodies = Sequence[tuple[str, Tessellation, Vec3 | None]]
_BACKGROUND = (246, 249, 252)
_INK = (28, 45, 62)
_ACCENT = (255, 106, 22)
_DIRECTIONS = {
    "iso": (1, -1, 1),
    "iso_back": (-1, 1, 1),
    "front": (0, -1, 0),
    "back": (0, 1, 0),
    "top": (0, 0, 1),
    "bottom": (0, 0, -1),
    "left": (-1, 0, 0),
    "right": (1, 0, 0),
}


def _unit(vector):
    length = np.linalg.norm(vector)
    if not length:
        raise ValueError("Expected a nonzero direction")
    return vector / length


def _basis(camera, target):
    eye = (
        np.array(camera.position) - target
        if camera.position is not None
        else np.array(_DIRECTIONS[camera.preset or "iso"])
    )
    forward = _unit(eye)  # positive depth points toward the eye
    right = np.cross(camera.up, forward)
    if np.linalg.norm(right) < 1e-9:
        right = np.cross((0, 1, 0) if abs(forward[1]) < 0.99 else (1, 0, 0), forward)
    right = _unit(right)
    return np.column_stack((right, np.cross(right, forward), forward))


def _clip(cells, colors, plane):
    """Keep the positive half-space. Split cut quads into two triangles."""
    if plane is None:
        return cells, colors
    distance = (cells - plane.origin) @ _unit(np.array(plane.normal))
    inside = distance >= 0
    keep = inside.all(axis=1)
    pieces, shades = [], []
    for i in np.flatnonzero(inside.any(axis=1) & ~keep):
        points = []
        for j, point in enumerate(cells[i]):
            if inside[i, j]:
                points.append(point)
            k = (j + 1) % len(cells[i])
            if inside[i, j] != inside[i, k]:
                t = distance[i, j] / (distance[i, j] - distance[i, k])
                points.append(point + t * (cells[i, k] - point))
        pieces.append(points[: len(cells[i])])
        shades.append(colors[i])
        if len(points) == 4:
            pieces.append([points[0], points[2], points[3]])
            shades.append(colors[i])
    if not pieces:
        return cells[keep], colors[keep]
    return np.concatenate((cells[keep], pieces)), np.concatenate((colors[keep], shades))


def _geometry(
    bodies,
    basis,
    target,
    center,
    plane,
    explode,
    highlights,
    width,
    height,
    zoom,
    body_groups: Mapping[str, str] | None = None,
):
    triangles, segments, face_colors, edge_colors = [], [], [], []
    offsets = {}
    if explode and body_groups is not None:
        groups = {}
        for name, mesh, _ in bodies:
            groups.setdefault(body_groups.get(name, name), []).append(mesh.positions)
        for group, positions in groups.items():
            offsets[group] = (np.concatenate(positions).mean(axis=0) - center) * 0.35
    span = np.zeros(2)
    for i, (name, mesh, color) in enumerate(bodies):
        offset = np.zeros(3)
        if explode:
            if body_groups is None:
                offset = (mesh.positions.mean(axis=0) - center) * 0.35
            else:
                offset = offsets[body_groups.get(name, name)]
        vertices = mesh.positions + offset
        span = np.maximum(span, np.abs((vertices - center) @ basis[:, :2]).max(axis=0))
        faces = vertices[mesh.indices]
        edges = mesh.edge_positions.reshape(-1, 2, 3) + offset
        rgb = np.array(
            color if color is not None else PALETTE[i % len(PALETTE)], dtype=float
        )[:3]
        fill = np.tile(rgb * 255, (len(faces), 1))
        stroke = np.tile(_INK, (len(edges), 1))
        for entities, ranges, colors in (
            (mesh.faces, mesh.face_tri_ranges, fill),
            (mesh.edges, mesh.edge_seg_ranges, stroke),
        ):
            for entity, (start, count) in zip(entities, ranges):
                if (name, entity.id) in highlights:
                    colors[start : start + count] = _ACCENT

        normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]) @ basis
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
        light = normals @ _unit(np.array([-0.35, -0.65, 1]))
        fill *= (0.57 + 0.49 * np.maximum(0, light))[:, None]
        for cells, colors, points_out, colors_out in (
            (faces, fill, triangles, face_colors),
            (edges, stroke, segments, edge_colors),
        ):
            cells, colors = _clip(cells, colors, plane)
            points_out.append((cells - target) @ basis)
            colors_out.append(colors.clip(0, 255).astype(np.uint8))

    scale = zoom * min(np.array([width * 0.43, height * 0.36]) / np.maximum(span, 1e-9))

    def project(cells):
        return np.concatenate(cells) * scale + (width / 2, height / 2, 0)

    return (
        project(triangles),
        np.concatenate(face_colors),
        project(segments),
        np.concatenate(edge_colors),
    )


def _rasterize(width, height, triangles, fills, segments, strokes):
    """Sample barycentric depths at pixel centers, then depth-test antialiased lines."""
    pixels = np.full((height, width, 3), _BACKGROUND, dtype=np.uint8)
    depth = np.full((height, width), -np.inf)
    for triangle, color in zip(triangles, fills):
        x0, y0 = np.maximum(0, np.floor(triangle[:, :2].min(axis=0)).astype(int))
        x1, y1 = np.minimum(
            (width, height), np.ceil(triangle[:, :2].max(axis=0)).astype(int)
        )
        if x1 <= x0 or y1 <= y0:
            continue
        a, b, c = triangle
        u, v = b - a, c - a
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 1e-10:
            continue
        y, x = np.ogrid[y0:y1, x0:x1]
        x, y = x + 0.5 - a[0], y + 0.5 - a[1]
        s = (x * v[1] - y * v[0]) / det
        t = (y * u[0] - x * u[1]) / det
        z = a[2] + s * u[2] + t * v[2]
        tile = depth[y0:y1, x0:x1]
        visible = (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9) & (z > tile)
        tile[visible] = z[visible]
        pixels[y0:y1, x0:x1][visible] = color

    for (a, b), color in zip(segments, strokes):
        delta = b - a
        major = int(abs(delta[1]) > abs(delta[0]))
        if abs(delta[major]) < 1e-9:
            continue
        limit = height if major else width
        lo, hi = sorted((a[major], b[major]))
        samples = np.arange(max(0, np.floor(lo)), min(limit, np.ceil(hi))) + 0.5
        t = ((samples - a[major]) / delta[major]).clip(0, 1)
        line = a + t[:, None] * delta
        radius = 1.8 if tuple(color) == _ACCENT else 0.85
        for shift in range(-2, 3):
            coords = np.floor(line[:, :2]).astype(int)
            coords[:, 1 - major] += shift
            x, y = coords.T
            alpha = (
                radius + 0.5 - np.abs(coords[:, 1 - major] + 0.5 - line[:, 1 - major])
            ).clip(0, 1)
            valid = np.flatnonzero(
                (x >= 0) & (x < width) & (y >= 0) & (y < height) & (alpha > 0)
            )
            visible = valid[line[valid, 2] + 1.5 >= depth[y[valid], x[valid]]]
            xx, yy = x[visible], y[visible]
            weight = alpha[visible, None]
            pixels[yy, xx] = weight * color + (1 - weight) * pixels[yy, xx]
    return Image.fromarray(pixels)


@cache
def _vtk_available():
    # Some VTK builds abort the process on context creation without an X server.
    probe = """
import vtkmodules.vtkRenderingOpenGL2
from vtkmodules.vtkRenderingCore import vtkRenderWindow, vtkRenderer
window = vtkRenderWindow()
window.SetOffScreenRendering(True)
window.SetSize(16,16)
window.AddRenderer(vtkRenderer())
window.Render()
raise SystemExit(0 if window.SupportsOpenGL() else 1)
"""
    try:
        return (
            subprocess.run(
                [sys.executable, "-c", probe],
                check=False,
                capture_output=True,
                timeout=10,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


@contextmanager
def _backend(width, height):
    plotter = None
    if _vtk_available():
        try:
            import pyvista as pv

            plotter = pv.Plotter(off_screen=True, window_size=(width, height))
        except (ImportError, OSError, RuntimeError, ValueError):
            logging.getLogger(__name__).debug("PyVista unavailable", exc_info=True)
    try:
        yield plotter
    finally:
        if plotter is not None:
            plotter.close()


def _offscreen(plotter, width, height, triangles, fills, segments, strokes):
    import pyvista as pv

    plotter.clear()
    plotter.set_background(_BACKGROUND)
    extent = max(width, height)
    for cells, colors in ((triangles, fills), (segments, strokes)):
        if not len(cells):
            continue
        points = cells.reshape(-1, 3).copy()
        points[:, 1] = height - points[:, 1]
        extent = max(extent, np.abs(points[:, 2]).max())
        n = cells.shape[1]
        indices = np.arange(len(points)).reshape(-1, n)
        if n == 3:
            data = pv.PolyData.from_regular_faces(points, indices)
        else:
            points[:, 2] += 1
            data = pv.PolyData(
                points, lines=np.column_stack((np.full(len(cells), 2), indices)).ravel()
            )
        plotter.add_mesh(
            data,
            scalars=colors,
            preference="cell",
            rgb=True,
            lighting=False,
            line_width=2,
            reset_camera=False,
        )
    plotter.camera_position = [
        (width / 2, height / 2, extent * 2),
        (width / 2, height / 2, 0),
        (0, 1, 0),
    ]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = height / 2
    plotter.camera.clipping_range = (0.01, extent * 4)
    plotter.render()
    frame = plotter.screenshot(return_img=True)
    if np.all(frame == frame[0, 0]):
        raise RuntimeError("Empty offscreen framebuffer")
    return Image.fromarray(frame[:, :, :3])


@cache
def _font(size):
    # Pillow's default font lacks the multiplication sign in dimension labels.
    from matplotlib import get_data_path

    return ImageFont.truetype(
        Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf", max(1, round(size))
    )


def _view(
    plotter,
    bodies,
    width,
    height,
    camera,
    label,
    plane=None,
    highlights=(),
    explode=False,
    body_groups: Mapping[str, str] | None = None,
):
    positions = np.concatenate([mesh.positions for _, mesh, _ in bodies])
    low, high = positions.min(axis=0), positions.max(axis=0)
    center = (low + high) / 2
    target = center if camera.target is None else np.array(camera.target)
    basis = _basis(camera, target)
    geometry = _geometry(
        bodies,
        basis,
        target,
        center,
        plane,
        explode,
        set(highlights),
        width,
        height,
        camera.zoom,
        body_groups,
    )
    frame = None
    if plotter is not None:
        try:
            frame = _offscreen(plotter, width, height, *geometry)
        except (OSError, RuntimeError, ValueError, AttributeError):
            logging.getLogger(__name__).debug(
                "Offscreen rendering failed", exc_info=True
            )
    if frame is None:
        frame = _rasterize(width, height, *geometry)

    draw = ImageDraw.Draw(frame)
    size = max(9, round(min(width, height) * 0.035))
    font = _font(size)
    draw.text((size, size * 0.65), label, fill=_INK, font=_font(size * 1.2))
    dims = " × ".join(f"{d:.5g}" for d in high - low) + " mm"
    draw.text(
        (width - size, height - size * 0.8), dims, anchor="rd", fill=_INK, font=font
    )
    origin = np.array([size * 2.6, height - size * 2.6])
    for axis, direction, color in zip("XYZ", basis, ("#c2453d", "#188157", "#266fc4")):
        delta = direction[:2] * size
        draw.line(
            [tuple(origin), tuple(origin + delta * 1.35)],
            fill=color,
            width=max(1, size // 7),
        )
        draw.text(
            tuple(origin + delta * 1.95), axis, fill=color, font=font, anchor="mm"
        )
    return frame


def _save(image, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG")
    return output_path


def render_contact_sheet(
    bodies: Bodies,
    output_path: Path,
    title: str = "",
    width: int = 1800,
    height: int = 1200,
    body_groups: Mapping[str, str] | None = None,
) -> Path:
    sheet = Image.new("RGB", (width, height), _BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    header = height // 16 if title else 0
    if title:
        draw.text(
            (width // 60, header // 2),
            title,
            font=_font(header * 0.5),
            anchor="lm",
            fill=_INK,
        )
    w, h = width // 3, (height - header) // 2
    assembly = len(bodies) > 1
    views = [
        ("iso", "Isometric · Front right"),
        ("iso_back", "Isometric · Back left"),
        ("front", "Front"),
        ("top", "Top"),
        ("right", "Right"),
        ("iso", "Exploded" if assembly else "Section"),
    ]
    with _backend(w, h) as plotter:
        for i, (preset, label) in enumerate(views):
            plane = None
            if i == 5 and not assembly:
                points = bodies[0][1].positions
                plane = SectionPlaneSpec(
                    origin=(points.min(axis=0) + points.max(axis=0)) / 2,
                    normal=(0, 1, 0),
                )
            frame = _view(
                plotter,
                bodies,
                w,
                h,
                CameraSpec(preset=preset),
                label,
                plane,
                explode=i == 5 and assembly,
                body_groups=body_groups,
            )
            sheet.paste(frame, (i % 3 * w, header + i // 3 * h))
    for x in (w, 2 * w):
        draw.line((x, header, x, height), fill="#ced8e2")
    draw.line((0, header + h, width, header + h), fill="#ced8e2")
    return _save(sheet, output_path)


def render_custom_view(
    bodies: Bodies,
    output_path: Path,
    camera: CameraSpec,
    section_plane: SectionPlaneSpec | None = None,
    highlight_entities: Sequence[tuple[str, int]] | None = None,
    width: int = 960,
    height: int = 720,
) -> Path:
    label = (
        "Custom"
        if camera.position
        else (camera.preset or "iso").replace("_", " ").title()
    )
    with _backend(width, height) as plotter:
        frame = _view(
            plotter,
            bodies,
            width,
            height,
            camera,
            label,
            section_plane,
            highlight_entities or (),
        )
    return _save(frame, output_path)
