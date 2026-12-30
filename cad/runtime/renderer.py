"""Orthographic CAD views with shared projection and clipping for both backends."""

import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cad.kernel.protocol import Tessellation, Vec3

from .artifacts import PALETTE
from .models import CameraSpec, SectionPlaneSpec

Bodies = Sequence[tuple[str, Tessellation, Vec3 | None]]
_BACKGROUND = (246, 249, 252)
_BACKGROUND_NORM = tuple(c / 255.0 for c in _BACKGROUND)
_INK = (28, 45, 62)
_ACCENT = (255, 106, 22)
_LIGHT_DIR = np.array([-0.35, -0.65, 1.0], dtype=np.float64)
_LIGHT_DIR /= np.linalg.norm(_LIGHT_DIR)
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
_VTK_PROBE_CACHE: dict[tuple[str, ...], tuple[bool, float]] = {}
_VTK_PROBE_POS_TTL_S = 86400.0
_VTK_PROBE_NEG_TTL_S = 60.0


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


def _prepare_scene(bodies: Bodies, *, compute_normals: bool = False):
    """Precompute shared indexed triangle/edge buffers once across non-exploded views."""
    pos_list = []
    idx_list = []
    fill_list = []
    edge_list = []
    stroke_list = []
    vert_offset = 0
    for i, (_name, mesh, color) in enumerate(bodies):
        verts = mesh.positions
        pos_list.append(verts)
        idx_list.append(mesh.indices.astype(np.int64) + vert_offset)
        vert_offset += len(verts)
        edges = mesh.edge_positions.reshape(-1, 2, 3)
        rgb = np.array(
            color if color is not None else PALETTE[i % len(PALETTE)], dtype=np.float64
        )[:3]
        fill_u8 = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        fill_list.append(np.broadcast_to(fill_u8, (len(mesh.indices), 3)).copy())
        edge_list.append(edges)
        stroke_list.append(
            np.broadcast_to(np.array(_INK, dtype=np.uint8), (len(edges), 3)).copy()
        )
    all_positions = np.ascontiguousarray(np.concatenate(pos_list, axis=0), dtype=np.float32)
    all_indices = np.ascontiguousarray(np.concatenate(idx_list, axis=0), dtype=np.int64)
    low = all_positions.min(axis=0).astype(np.float64)
    high = all_positions.max(axis=0).astype(np.float64)
    center = (low + high) / 2.0
    all_edges = np.ascontiguousarray(np.concatenate(edge_list, axis=0), dtype=np.float32)
    all_fills = np.ascontiguousarray(np.concatenate(fill_list, axis=0), dtype=np.uint8)
    all_strokes = np.ascontiguousarray(np.concatenate(stroke_list, axis=0), dtype=np.uint8)
    normals = None
    if compute_normals:
        v0 = all_positions[all_indices[:, 0]]
        v1 = all_positions[all_indices[:, 1]]
        v2 = all_positions[all_indices[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0).astype(np.float64)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    return (
        all_positions,
        all_indices,
        low,
        high,
        center,
        normals,
        all_fills,
        all_edges,
        all_strokes,
    )


def _project_prepared(scene, basis, target, width, height, zoom):
    (
        all_positions,
        all_indices,
        _low,
        _high,
        center,
        normals,
        all_fills,
        all_edges,
        all_strokes,
    ) = scene
    if normals is None:
        v0 = all_positions[all_indices[:, 0]]
        v1 = all_positions[all_indices[:, 1]]
        v2 = all_positions[all_indices[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0).astype(np.float64)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    span = np.abs((all_positions - center) @ basis[:, :2]).max(axis=0)
    light = (normals @ basis) @ _LIGHT_DIR
    fills = (
        (all_fills * (0.57 + 0.49 * np.maximum(0.0, light))[:, None])
        .clip(0, 255)
        .astype(np.uint8)
    )
    scale = zoom * min(np.array([width * 0.43, height * 0.36]) / np.maximum(span, 1e-9))
    offset = np.array([width / 2.0, height / 2.0, 0.0], dtype=np.float64)
    proj_verts = ((all_positions - target) @ basis) * scale + offset
    tris = proj_verts[all_indices]
    segs = ((all_edges - target) @ basis) * scale + offset
    return tris, fills, segs, all_strokes


def _rasterize(width, height, triangles, fills, segments, strokes):
    """Sample barycentric depths at pixel centers, then depth-test antialiased lines."""
    pixels = np.full((height, width, 3), _BACKGROUND, dtype=np.uint8)
    depth = np.full((height, width), -np.inf)
    if len(triangles):
        xy = triangles[:, :, :2]
        mins = np.maximum(0, np.floor(xy.min(axis=1)).astype(np.intp))
        maxs = np.minimum((width, height), np.ceil(xy.max(axis=1)).astype(np.intp))
        a_all = triangles[:, 0, :]
        u_all = triangles[:, 1, :] - a_all
        v_all = triangles[:, 2, :] - a_all
        dets = u_all[:, 0] * v_all[:, 1] - u_all[:, 1] * v_all[:, 0]
        active = np.flatnonzero(
            (maxs[:, 0] > mins[:, 0])
            & (maxs[:, 1] > mins[:, 1])
            & (np.abs(dets) >= 1e-10)
        )
        for idx in active.tolist():
            x0, y0 = mins[idx]
            x1, y1 = maxs[idx]
            a = a_all[idx]
            u = u_all[idx]
            v = v_all[idx]
            det = dets[idx]
            y, x = np.ogrid[y0:y1, x0:x1]
            x = x + 0.5 - a[0]
            y = y + 0.5 - a[1]
            s = (x * v[1] - y * v[0]) / det
            t = (y * u[0] - x * u[1]) / det
            z = a[2] + s * u[2] + t * v[2]
            tile = depth[y0:y1, x0:x1]
            visible = (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9) & (z > tile)
            tile[visible] = z[visible]
            pixels[y0:y1, x0:x1][visible] = fills[idx]

    for (a, b), color in zip(segments, strokes):
        delta = b - a
        major = int(abs(delta[1]) > abs(delta[0]))
        if abs(delta[major]) < 1e-9:
            continue
        limit = height if major else width
        lo, hi = (a[major], b[major]) if a[major] <= b[major] else (b[major], a[major])
        samples = np.arange(max(0, np.floor(lo)), min(limit, np.ceil(hi))) + 0.5
        if not len(samples):
            continue
        t = ((samples - a[major]) / delta[major]).clip(0, 1)
        line = a + t[:, None] * delta
        radius = 1.8 if tuple(color) == _ACCENT else 0.85
        base_coords = np.floor(line[:, :2]).astype(np.intp)
        minor = 1 - major
        for shift in range(-2, 3):
            coords = base_coords.copy()
            coords[:, minor] += shift
            x, y = coords.T
            alpha = (
                radius + 0.5 - np.abs(coords[:, minor] + 0.5 - line[:, minor])
            ).clip(0, 1)
            valid = np.flatnonzero(
                (x >= 0) & (x < width) & (y >= 0) & (y < height) & (alpha > 0)
            )
            if not len(valid):
                continue
            visible = valid[line[valid, 2] + 1.5 >= depth[y[valid], x[valid]]]
            if not len(visible):
                continue
            xx, yy = x[visible], y[visible]
            weight = alpha[visible, None]
            pixels[yy, xx] = weight * color + (1 - weight) * pixels[yy, xx]
    return Image.fromarray(pixels)


def _vtk_probe_key() -> tuple[str, ...]:
    try:
        vtk_version = importlib.metadata.version("vtk")
    except importlib.metadata.PackageNotFoundError:
        vtk_version = ""
    return (
        sys.executable,
        vtk_version,
        os.environ.get("DISPLAY", ""),
        os.environ.get("WAYLAND_DISPLAY", ""),
        os.environ.get("VTK_DEFAULT_OPENGL_WINDOW", ""),
        os.environ.get("LIBGL_ALWAYS_SOFTWARE", ""),
        os.environ.get("MESA_GL_VERSION_OVERRIDE", ""),
        os.environ.get("GALLIUM_DRIVER", ""),
    )


def _vtk_probe_cache_dir() -> Path | None:
    """Persist only under a user-owned private directory in a trusted tree."""
    if os.name != "posix":
        return None
    try:
        base = os.environ.get("XDG_CACHE_HOME")
        root = Path(base) if base else Path.home() / ".cache"
        if not root.is_absolute() or ".." in root.parts:
            return None
        candidate = root / "lathe"
        uid = os.getuid()
        for directory in (*reversed(candidate.parents), candidate):
            try:
                info = directory.lstat()
            except FileNotFoundError:
                directory.mkdir(mode=0o700, exist_ok=True)
                info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid not in (0, uid):
                return None
            if info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX:
                return None
        if info.st_uid == uid and not info.st_mode & 0o077:
            return candidate
    except (OSError, RuntimeError):
        pass
    return None


def _vtk_probe_cache_path(key: tuple[str, ...]) -> Path | None:
    root = _vtk_probe_cache_dir()
    if root is None:
        return None
    digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
    return root / f"vtk_probe_{digest}.json"


def _invalidate_vtk_probe_cache() -> None:
    key = _vtk_probe_key()
    _VTK_PROBE_CACHE.pop(key, None)
    try:
        path = _vtk_probe_cache_path(key)
        if path is not None:
            path.unlink(missing_ok=True)
    except OSError:
        pass


def _vtk_available() -> bool:
    if os.environ.get("CAD_FORCE_SOFTWARE_RENDER") == "1":
        return False
    key = _vtk_probe_key()
    now = time.time()
    cached = _VTK_PROBE_CACHE.get(key)
    if cached is not None:
        avail, expires_at = cached
        if now < expires_at:
            return avail
        _VTK_PROBE_CACHE.pop(key, None)

    cache_path = _vtk_probe_cache_path(key)
    try:
        if cache_path is not None and stat.S_ISREG(cache_path.lstat().st_mode):
            fd = os.open(cache_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if (
                isinstance(data, dict)
                and data.get("key") == list(key)
                and isinstance(data.get("available"), bool)
                and isinstance(data.get("expires_at"), (int, float))
                and now < float(data["expires_at"])
            ):
                available = data["available"]
                _VTK_PROBE_CACHE[key] = (available, float(data["expires_at"]))
                return available
    except (OSError, ValueError, KeyError, TypeError):
        pass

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
    transient = False
    try:
        available = (
            subprocess.run(
                [sys.executable, "-c", probe],
                check=False,
                capture_output=True,
                timeout=10,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        available = False
        transient = True

    if transient:
        # Never persist transient timeouts or spawn errors as permanent unavailability.
        return False

    ttl = _VTK_PROBE_POS_TTL_S if available else _VTK_PROBE_NEG_TTL_S
    expires_at = time.time() + ttl
    _VTK_PROBE_CACHE[key] = (available, expires_at)
    if cache_path is None:
        return available
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=cache_path.parent,
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            delete=False,
            encoding="utf-8",
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(
                {
                    "key": list(key),
                    "available": available,
                    "expires_at": expires_at,
                },
                handle,
            )
            handle.flush()
        os.replace(tmp_path, cache_path)
        tmp_path = None
    except OSError:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)
    return available


class _VtkOffscreen:
    """Lightweight direct VTK offscreen renderer avoiding pyvista/matplotlib import overhead."""

    def __init__(self, width: int, height: int):
        import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
        from vtkmodules.vtkRenderingCore import (
            vtkLight,
            vtkRenderer,
            vtkRenderWindow,
            vtkWindowToImageFilter,
        )

        self.window = None
        self.window = vtkRenderWindow()
        try:
            self.window.SetOffScreenRendering(True)
            self.window.SetMultiSamples(0)
            self.window.SetSize(width, height)
            self.renderer = vtkRenderer()
            self.renderer.SetBackground(*_BACKGROUND_NORM)
            self.renderer.AutomaticLightCreationOff()
            light = vtkLight()
            light.SetLightTypeToCameraLight()
            light.SetPosition(
                float(_LIGHT_DIR[0]), float(-_LIGHT_DIR[1]), float(_LIGHT_DIR[2])
            )
            light.SetFocalPoint(0.0, 0.0, 0.0)
            light.SetColor(1.0, 1.0, 1.0)
            self.renderer.AddLight(light)
            self.window.AddRenderer(self.renderer)
            self.w2i = vtkWindowToImageFilter()
            self.w2i.SetInput(self.window)
            self.w2i.SetInputBufferTypeToRGB()
            self.w2i.ReadFrontBufferOff()
            self.w2i.ShouldRerenderOff()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        win = self.window
        self.window = None
        if win is not None:
            win.Finalize()

    def build_static_actors(self, scene):
        """Upload indexed 3D triangles and edges once for reuse across camera views."""
        from vtkmodules.util.numpy_support import (
            numpy_to_vtk,
            numpy_to_vtkIdTypeArray,
        )
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        (
            all_positions,
            all_indices,
            _low,
            _high,
            _center,
            _normals,
            all_fills,
            all_edges,
            all_strokes,
        ) = scene
        ren = self.renderer
        ren.RemoveAllViewProps()
        ren.SetBackground(*_BACKGROUND_NORM)

        pos_arr = np.ascontiguousarray(all_positions, dtype=np.float32)
        idx_arr = np.ascontiguousarray(all_indices.ravel(), dtype=np.int64)
        fill_u8 = np.ascontiguousarray(all_fills, dtype=np.uint8)
        keepalive = [pos_arr, idx_arr, fill_u8]

        tri_poly = vtkPolyData()
        vpts = vtkPoints()
        vpts.SetData(numpy_to_vtk(pos_arr, deep=False))
        tri_poly.SetPoints(vpts)
        tri_cells = vtkCellArray()
        tri_cells.SetData(3, numpy_to_vtkIdTypeArray(idx_arr, deep=False))
        tri_poly.SetPolys(tri_cells)
        tri_vcolors = numpy_to_vtk(fill_u8, deep=False)
        tri_vcolors.SetName("colors")
        tri_poly.GetCellData().SetScalars(tri_vcolors)
        tri_mapper = vtkPolyDataMapper()
        tri_mapper.SetInputData(tri_poly)
        tri_mapper.SetColorModeToDirectScalars()
        tri_mapper.ScalarVisibilityOn()
        tri_mapper.StaticOn()
        tri_actor = vtkActor()
        tri_actor.SetMapper(tri_mapper)
        tri_prop = tri_actor.GetProperty()
        tri_prop.LightingOn()
        tri_prop.SetInterpolationToFlat()
        tri_prop.SetAmbient(0.57)
        tri_prop.SetDiffuse(0.49)
        tri_prop.SetSpecular(0.0)
        ren.AddActor(tri_actor)

        edge_actor = None
        e_vpts = None
        edge_poly = None
        e_mapper = None
        if len(all_edges):
            edge_pts = np.ascontiguousarray(
                all_edges.reshape(-1, 3), dtype=np.float32
            )
            edge_ids = np.arange(len(edge_pts), dtype=np.int64)
            stroke_u8 = np.ascontiguousarray(all_strokes, dtype=np.uint8)
            keepalive.extend((edge_pts, edge_ids, stroke_u8))
            edge_poly = vtkPolyData()
            e_vpts = vtkPoints()
            e_vpts.SetData(numpy_to_vtk(edge_pts, deep=False))
            edge_poly.SetPoints(e_vpts)
            e_cells = vtkCellArray()
            e_cells.SetData(2, numpy_to_vtkIdTypeArray(edge_ids, deep=False))
            edge_poly.SetLines(e_cells)
            e_vcolors = numpy_to_vtk(stroke_u8, deep=False)
            e_vcolors.SetName("colors")
            edge_poly.GetCellData().SetScalars(e_vcolors)
            e_mapper = vtkPolyDataMapper()
            e_mapper.SetInputData(edge_poly)
            e_mapper.SetColorModeToDirectScalars()
            e_mapper.ScalarVisibilityOn()
            e_mapper.StaticOn()
            edge_actor = vtkActor()
            edge_actor.SetMapper(e_mapper)
            e_prop = edge_actor.GetProperty()
            e_prop.LightingOff()
            e_prop.SetLineWidth(2.0)
            ren.AddActor(edge_actor)

        return (
            edge_actor,
            keepalive,
            vpts,
            tri_poly,
            tri_mapper,
            e_vpts,
            edge_poly,
            e_mapper,
        )

    def update_static_positions(self, static_handles, scene) -> None:
        """Update vertex & edge positions in-place for exploded view without rebuilding actors."""
        from vtkmodules.util.numpy_support import numpy_to_vtk

        (
            _edge_actor,
            keepalive,
            vpts,
            tri_poly,
            tri_mapper,
            e_vpts,
            edge_poly,
            e_mapper,
        ) = static_handles
        all_positions = np.ascontiguousarray(scene[0], dtype=np.float32)
        keepalive[0] = all_positions
        vpts.SetData(numpy_to_vtk(all_positions, deep=False))
        vpts.Modified()
        tri_poly.Modified()
        tri_mapper.StaticOff()
        tri_mapper.Update()
        tri_mapper.StaticOn()
        if e_vpts is not None and edge_poly is not None and e_mapper is not None:
            edge_pts = np.ascontiguousarray(scene[7].reshape(-1, 3), dtype=np.float32)
            keepalive[3] = edge_pts
            e_vpts.SetData(numpy_to_vtk(edge_pts, deep=False))
            e_vpts.Modified()
            edge_poly.Modified()
            e_mapper.StaticOff()
            e_mapper.Update()
            e_mapper.StaticOn()

    def render_static_view(self, static_handles, scene, basis, target, width, height, zoom):
        from vtkmodules.util.numpy_support import vtk_to_numpy

        edge_actor = static_handles[0]
        (
            all_positions,
            _all_indices,
            low,
            high,
            center,
            _normals,
            _all_fills,
            _all_edges,
            _all_strokes,
        ) = scene
        span = np.abs((all_positions - center) @ basis[:, :2]).max(axis=0)
        scale = zoom * min(
            np.array([width * 0.43, height * 0.36]) / np.maximum(span, 1e-9)
        )

        forward = basis[:, 2]
        view_up = -basis[:, 1]
        diag = float(np.linalg.norm(high - low))
        extent = max(diag, float(max(width, height)) / max(scale, 1e-9))
        if edge_actor is not None:
            shift = forward * (1.0 / max(scale, 1e-9))
            edge_actor.SetPosition(float(shift[0]), float(shift[1]), float(shift[2]))

        cam = self.renderer.GetActiveCamera()
        cam.ParallelProjectionOn()
        pos = target + forward * (extent * 2.0)
        cam.SetPosition(float(pos[0]), float(pos[1]), float(pos[2]))
        cam.SetFocalPoint(float(target[0]), float(target[1]), float(target[2]))
        cam.SetViewUp(float(view_up[0]), float(view_up[1]), float(view_up[2]))
        cam.SetParallelScale(float(height / (2.0 * scale)))
        cam.SetClippingRange(0.01, extent * 4.0)

        self.window.Render()
        self.w2i.Modified()
        self.w2i.Update()
        img = self.w2i.GetOutput()
        dims = img.GetDimensions()
        frame = vtk_to_numpy(img.GetPointData().GetScalars()).reshape(
            dims[1], dims[0], 3
        )[::-1]
        if (
            frame[:, :, 0].min() == frame[:, :, 0].max()
            and frame[:, :, 1].min() == frame[:, :, 1].max()
            and frame[:, :, 2].min() == frame[:, :, 2].max()
        ):
            raise RuntimeError("Empty offscreen framebuffer")
        return Image.fromarray(frame)


@contextmanager
def _backend(width, height):
    plotter = None
    if _vtk_available():
        try:
            plotter = _VtkOffscreen(width, height)
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError):
            _invalidate_vtk_probe_cache()
            logging.getLogger(__name__).debug("VTK offscreen unavailable", exc_info=True)
    try:
        yield plotter
    finally:
        if plotter is not None:
            try:
                plotter.close()
            except (OSError, RuntimeError, ValueError, AttributeError):
                _invalidate_vtk_probe_cache()
                logging.getLogger(__name__).debug(
                    "VTK offscreen teardown failed", exc_info=True
                )


def _offscreen(plotter, width, height, triangles, fills, segments, strokes):
    from vtkmodules.util.numpy_support import (
        numpy_to_vtk,
        numpy_to_vtkIdTypeArray,
        vtk_to_numpy,
    )
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

    ren = plotter.renderer
    ren.RemoveAllViewProps()
    ren.SetBackground(*_BACKGROUND_NORM)
    extent = float(max(width, height))
    for cells, colors in ((triangles, fills), (segments, strokes)):
        ncells = len(cells)
        if not ncells:
            continue
        points = np.ascontiguousarray(cells.reshape(-1, 3), dtype=np.float32).copy()
        points[:, 1] = height - points[:, 1]
        extent = max(extent, float(np.abs(points[:, 2]).max()))
        n = cells.shape[1]
        if n == 2:
            points[:, 2] += 1.0
        poly = vtkPolyData()
        vpts = vtkPoints()
        vpts.SetData(numpy_to_vtk(points, deep=True))
        poly.SetPoints(vpts)
        cell_array = vtkCellArray()
        cell_array.SetData(
            n,
            numpy_to_vtkIdTypeArray(
                np.arange(ncells * n, dtype=np.int64), deep=True
            ),
        )
        if n == 3:
            poly.SetPolys(cell_array)
        else:
            poly.SetLines(cell_array)
        vcolors = numpy_to_vtk(
            np.ascontiguousarray(colors, dtype=np.uint8), deep=True
        )
        vcolors.SetName("colors")
        poly.GetCellData().SetScalars(vcolors)
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        actor = vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.LightingOff()
        prop.SetLineWidth(2.0)
        ren.AddActor(actor)

    cam = ren.GetActiveCamera()
    cam.ParallelProjectionOn()
    cam.SetPosition(width / 2.0, height / 2.0, extent * 2.0)
    cam.SetFocalPoint(width / 2.0, height / 2.0, 0.0)
    cam.SetViewUp(0.0, 1.0, 0.0)
    cam.SetParallelScale(height / 2.0)
    cam.SetClippingRange(0.01, extent * 4.0)

    plotter.window.Render()
    plotter.w2i.Modified()
    plotter.w2i.Update()
    img = plotter.w2i.GetOutput()
    dims = img.GetDimensions()
    frame = vtk_to_numpy(img.GetPointData().GetScalars()).reshape(
        dims[1], dims[0], 3
    )[::-1]
    if (
        frame[:, :, 0].min() == frame[:, :, 0].max()
        and frame[:, :, 1].min() == frame[:, :, 1].max()
        and frame[:, :, 2].min() == frame[:, :, 2].max()
    ):
        raise RuntimeError("Empty offscreen framebuffer")
    return Image.fromarray(frame)


@cache
def _font_path() -> Path:
    for candidate in (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
    ):
        if candidate.is_file():
            return candidate
    spec = importlib.util.find_spec("matplotlib")
    if spec is not None and spec.origin:
        mpl_font = Path(spec.origin).parent / "mpl-data/fonts/ttf/DejaVuSans.ttf"
        if mpl_font.is_file():
            return mpl_font
    from matplotlib import get_data_path

    return Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"


@cache
def _font(size):
    # Pillow's default font lacks the multiplication sign in dimension labels.
    return ImageFont.truetype(_font_path(), max(1, round(size)))


def _annotate_frame(frame, width, height, label, basis, low, high):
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
    *,
    prepared_scene=None,
    static_handles=None,
):
    if prepared_scene is not None:
        _all_pos, _all_idx, low, high, center, *_ = prepared_scene
    else:
        positions = np.concatenate([mesh.positions for _, mesh, _ in bodies])
        low, high = positions.min(axis=0), positions.max(axis=0)
        center = (low + high) / 2
    target = center if camera.target is None else np.array(camera.target)
    basis = _basis(camera, target)

    frame = None
    if (
        plotter is not None
        and static_handles is not None
        and prepared_scene is not None
        and plane is None
        and not highlights
        and not explode
    ):
        try:
            frame = plotter.render_static_view(
                static_handles, prepared_scene, basis, target, width, height, camera.zoom
            )
        except (OSError, RuntimeError, ValueError, AttributeError):
            _invalidate_vtk_probe_cache()
            logging.getLogger(__name__).debug(
                "Static offscreen rendering failed", exc_info=True
            )
            # Do not fall through to dynamic _offscreen with the same plotter when
            # static handles are active, because _offscreen clears all view props.
            plotter = None

    if frame is None:
        if (
            prepared_scene is not None
            and plane is None
            and not highlights
            and not explode
        ):
            geometry = _project_prepared(
                prepared_scene, basis, target, width, height, camera.zoom
            )
        else:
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
        if plotter is not None:
            try:
                frame = _offscreen(plotter, width, height, *geometry)
            except (OSError, RuntimeError, ValueError, AttributeError):
                _invalidate_vtk_probe_cache()
                logging.getLogger(__name__).debug(
                    "Offscreen rendering failed", exc_info=True
                )
        if frame is None:
            frame = _rasterize(width, height, *geometry)

    return _annotate_frame(frame, width, height, label, basis, low, high)


def _save(image, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG", compress_level=1)
    return output_path


def _prepare_exploded_scene(
    bodies: Bodies,
    prepared,
    body_groups: Mapping[str, str] | None = None,
):
    """Build an exploded scene reusing indices, normals, fills, and strokes from prepared."""
    (
        _all_positions,
        all_indices,
        _low,
        _high,
        center,
        normals,
        all_fills,
        _all_edges,
        all_strokes,
    ) = prepared
    offsets = {}
    if body_groups is not None:
        groups: dict[str, list[np.ndarray]] = {}
        for name, mesh, _ in bodies:
            groups.setdefault(body_groups.get(name, name), []).append(mesh.positions)
        for group, positions in groups.items():
            offsets[group] = (np.concatenate(positions).mean(axis=0) - center) * 0.35

    pos_list = []
    edge_list = []
    for name, mesh, _color in bodies:
        if body_groups is None:
            offset = (mesh.positions.mean(axis=0) - center) * 0.35
        else:
            offset = offsets[body_groups.get(name, name)]
        off32 = np.asarray(offset, dtype=np.float32)
        pos_list.append(mesh.positions + off32)
        edge_list.append(mesh.edge_positions.reshape(-1, 2, 3) + off32)
    all_positions = np.concatenate(pos_list, axis=0)
    low, high = all_positions.min(axis=0), all_positions.max(axis=0)
    all_edges = np.concatenate(edge_list, axis=0)
    return (
        all_positions,
        all_indices,
        low,
        high,
        center,
        normals,
        all_fills,
        all_edges,
        all_strokes,
    )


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
    prepared = _prepare_scene(bodies)
    _all_pos, _all_idx, orig_low, orig_high, orig_center, *_ = prepared
    with _backend(w, h) as plotter:
        static_handles = None
        vtk_active = plotter is not None
        if vtk_active:
            try:
                static_handles = plotter.build_static_actors(prepared)
            except (OSError, RuntimeError, ValueError, AttributeError):
                _invalidate_vtk_probe_cache()
                logging.getLogger(__name__).debug(
                    "VTK static actor setup failed", exc_info=True
                )
                vtk_active = False
                static_handles = None

        if vtk_active:
            for i, (preset, label) in enumerate(views):
                frame = None
                if i == 5 and assembly:
                    if vtk_active and static_handles is not None:
                        exploded = _prepare_exploded_scene(bodies, prepared, body_groups)
                        basis = _basis(CameraSpec(preset=preset), orig_center)
                        try:
                            plotter.update_static_positions(static_handles, exploded)
                            frame = _annotate_frame(
                                plotter.render_static_view(
                                    static_handles, exploded, basis, orig_center, w, h, 1.0
                                ),
                                w,
                                h,
                                label,
                                basis,
                                orig_low,
                                orig_high,
                            )
                        except (OSError, RuntimeError, ValueError, AttributeError):
                            _invalidate_vtk_probe_cache()
                            logging.getLogger(__name__).debug(
                                "VTK exploded render failed", exc_info=True
                            )
                            vtk_active = False
                            static_handles = None
                    if frame is None:
                        frame = _view(
                            None,
                            bodies,
                            w,
                            h,
                            CameraSpec(preset=preset),
                            label,
                            None,
                            explode=True,
                            body_groups=body_groups,
                            prepared_scene=prepared,
                        )
                else:
                    plane = None
                    if i == 5 and not assembly:
                        points = bodies[0][1].positions
                        plane = SectionPlaneSpec(
                            origin=(points.min(axis=0) + points.max(axis=0)) / 2,
                            normal=(0, 1, 0),
                        )
                    if vtk_active and i < 5 and static_handles is not None:
                        basis = _basis(CameraSpec(preset=preset), orig_center)
                        try:
                            frame = _annotate_frame(
                                plotter.render_static_view(
                                    static_handles, prepared, basis, orig_center, w, h, 1.0
                                ),
                                w,
                                h,
                                label,
                                basis,
                                orig_low,
                                orig_high,
                            )
                        except (OSError, RuntimeError, ValueError, AttributeError):
                            _invalidate_vtk_probe_cache()
                            logging.getLogger(__name__).debug(
                                "VTK static tile render failed; switching remaining tiles to software",
                                exc_info=True,
                            )
                            vtk_active = False
                            static_handles = None
                    if frame is None:
                        frame = _view(
                            plotter if (vtk_active and i == 5) else None,
                            bodies,
                            w,
                            h,
                            CameraSpec(preset=preset),
                            label,
                            plane,
                            explode=False,
                            body_groups=body_groups,
                            prepared_scene=prepared,
                            static_handles=None,
                        )
                sheet.paste(frame, (i % 3 * w, header + i // 3 * h))
        else:
            def render_tile(item):
                i, (preset, label) = item
                plane = None
                if i == 5 and not assembly:
                    points = bodies[0][1].positions
                    plane = SectionPlaneSpec(
                        origin=(points.min(axis=0) + points.max(axis=0)) / 2,
                        normal=(0, 1, 0),
                    )
                return i, _view(
                    None,
                    bodies,
                    w,
                    h,
                    CameraSpec(preset=preset),
                    label,
                    plane,
                    explode=i == 5 and assembly,
                    body_groups=body_groups,
                    prepared_scene=prepared,
                )

            workers = min(6, os.cpu_count() or 1)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, frame in pool.map(render_tile, enumerate(views)):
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
