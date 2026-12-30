"""Faceted kernel. All coordinates and native mesh operations use doubles until display."""

from __future__ import annotations

import itertools
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import manifold3d as m
import numpy as np
import trimesh
from manifold3d import CrossSection, Manifold

from .protocol import (
    Arc2D,
    BBox,
    Bezier2D,
    Circle2D,
    CoonsStyle,
    Curve2D,
    Curve3D,
    CurveEval,
    DistanceResult,
    EdgeId,
    Ellipse2D,
    EntityDescriptor,
    ExportMeshOptions,
    FaceId,
    FallbackRecord,
    FilletShape,
    FillingContinuity,
    GlueMode,
    HlrProjection,
    ImportedPartInfo,
    Interference,
    KernelCapabilities,
    KernelError,
    Line2D,
    MassProperties,
    Mat4,
    MeshOptions,
    OffsetJoin,
    Plane,
    PointClassification,
    PrincipalInertia,
    SectionResult,
    ShapeId,
    StepSchema,
    SurfaceEval,
    Tessellation,
    ValidationResult,
    Vec3,
    WireId,
    compute_entity_signature,
)


def _validate_mesh_options(opts: MeshOptions) -> None:
    for val_name, val in (
        ("linear_deflection", opts.linear_deflection),
        ("angular_deflection", opts.angular_deflection),
        ("min_size", opts.min_size),
        ("interior_deflection", opts.interior_deflection),
    ):
        if val is None and val_name in ("min_size", "interior_deflection"):
            continue
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
            or val <= 0.0
        ):
            raise ValueError(f"Expected finite positive float for {val_name}")


def _operation(fn):
    """Normalize native construction errors and invalid arena handles at the boundary."""

    @wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (
            KeyError,
            IndexError,
            ValueError,
            TypeError,
            RuntimeError,
            OSError,
            m.ManifoldError,
        ) as exc:
            op = fn.__name__
            code = {
                "boolean": "BOOLEAN_FAILED",
                "shell": "SHELL_FAILED",
                "chamfer": "FILLET_FAILED",
                "fillet": "FILLET_FAILED",
                "export_step": "IO_ERROR",
                "import_step": "IO_ERROR",
                "export_stl": "IO_ERROR",
                "import_stl": "IO_ERROR",
            }.get(op, "INVALID_INPUT")
            message = (
                f"Unknown handle or key {exc}"
                if isinstance(exc, KeyError)
                else str(exc)
            )
            raise KernelError(code, op, message or "Invalid geometry") from exc

    return run


def _unit(v):
    length = np.linalg.norm(v)
    if length < 1e-12 or not np.isfinite(length):
        raise ValueError("Degenerate direction")
    return np.asarray(v) / length


def _frame(plane):
    z = _unit(plane.normal)
    y = _unit(np.cross(z, plane.x_dir))
    return np.column_stack((np.cross(y, z), y, z, plane.origin))


def _world(points, plane):
    return points @ _frame(plane)[:, :2].T + plane.origin


def _ccw(points):
    x, y = points.T
    return points[::-1] if x @ np.roll(y, -1) < y @ np.roll(x, -1) else points


def _orient_2d(a, b, c) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _on_segment_2d(a, b, c, eps: float = 1e-9) -> bool:
    return (
        min(a[0], b[0]) - eps <= c[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= c[1] <= max(a[1], b[1]) + eps
    )


def _segments_intersect(p1, p2, p3, p4, eps: float = 1e-9) -> bool:
    d1 = _orient_2d(p3, p4, p1)
    d2 = _orient_2d(p3, p4, p2)
    d3 = _orient_2d(p1, p2, p3)
    d4 = _orient_2d(p1, p2, p4)
    t34 = eps * math.hypot(p4[0] - p3[0], p4[1] - p3[1])
    t12 = eps * math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if ((d1 > t34 and d2 < -t34) or (d1 < -t34 and d2 > t34)) and (
        (d3 > t12 and d4 < -t12) or (d3 < -t12 and d4 > t12)
    ):
        return True
    return (
        (abs(d1) <= t34 and _on_segment_2d(p3, p4, p1, eps))
        or (abs(d2) <= t34 and _on_segment_2d(p3, p4, p2, eps))
        or (abs(d3) <= t12 and _on_segment_2d(p1, p2, p3, eps))
        or (abs(d4) <= t12 and _on_segment_2d(p1, p2, p4, eps))
    )


def _has_self_intersection(loop: np.ndarray, eps: float = 1e-9) -> bool:
    n = len(loop)
    if n < 3:
        return True
    p0 = np.roll(loop, 1, axis=0)
    p1 = loop
    p2 = np.roll(loop, -1, axis=0)
    u = p0 - p1
    v = p2 - p1
    u_len = np.hypot(u[:, 0], u[:, 1])
    v_len = np.hypot(v[:, 0], v[:, 1])
    if np.any(u_len <= 1e-12):
        return True
    cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    dot = u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]
    if np.any((cross <= eps * u_len * v_len) & (dot > 0)):
        return True
    if n < 4:
        return False
    min_x = np.minimum(p1[:, 0], p2[:, 0])
    max_x = np.maximum(p1[:, 0], p2[:, 0])
    min_y = np.minimum(p1[:, 1], p2[:, 1])
    max_y = np.maximum(p1[:, 1], p2[:, 1])
    span_x = float((max_x - min_x).mean()) / max(
        float(max_x.max() - min_x.min()), 1e-12
    )
    span_y = float((max_y - min_y).mean()) / max(
        float(max_y.max() - min_y.min()), 1e-12
    )
    if span_x <= span_y:
        s0, s1, o0, o1 = min_x, max_x, min_y, max_y
    else:
        s0, s1, o0, o1 = min_y, max_y, min_x, max_x
    order = np.argsort(s0, kind="mergesort")
    s0, s1, o0, o1 = s0[order], s1[order], o0[order], o1[order]
    block = 256
    chunk = 2048
    for start in range(0, n, block):
        stop = min(start + block, n)
        block_max = float(s1[start:stop].max())
        end = int(np.searchsorted(s0, block_max + eps, side="right"))
        for j_start in range(start, end, chunk):
            j_stop = min(j_start + chunk, end)
            mask = (
                (s1[start:stop, None] >= s0[None, j_start:j_stop] - eps)
                & (o1[start:stop, None] >= o0[None, j_start:j_stop] - eps)
                & (o1[None, j_start:j_stop] >= o0[start:stop, None] - eps)
            )
            if j_start == start:
                i_pos = np.arange(start, stop)[:, None]
                j_pos = np.arange(j_start, j_stop)[None, :]
                mask &= i_pos < j_pos
            li, lj = np.nonzero(mask)
            if not len(li):
                continue
            orig_i = order[start + li]
            orig_j = order[j_start + lj]
            diff = np.abs(orig_i - orig_j)
            keep = (diff > 1) & (diff < n - 1)
            for i, j in zip(orig_i[keep], orig_j[keep]):
                if _segments_intersect(p1[i], p2[i], p1[j], p2[j], eps):
                    return True
    return False


def _loops_intersect(
    loop_a: np.ndarray, loop_b: np.ndarray, eps: float = 1e-7
) -> bool:
    if len(loop_a) == 0 or len(loop_b) == 0:
        return False
    a1, a2 = loop_a, np.roll(loop_a, -1, axis=0)
    b1, b2 = loop_b, np.roll(loop_b, -1, axis=0)
    a_min_x = np.minimum(a1[:, 0], a2[:, 0])
    a_max_x = np.maximum(a1[:, 0], a2[:, 0])
    a_min_y = np.minimum(a1[:, 1], a2[:, 1])
    a_max_y = np.maximum(a1[:, 1], a2[:, 1])
    b_min_x = np.minimum(b1[:, 0], b2[:, 0])
    b_max_x = np.maximum(b1[:, 0], b2[:, 0])
    b_min_y = np.minimum(b1[:, 1], b2[:, 1])
    b_max_y = np.maximum(b1[:, 1], b2[:, 1])
    tot_x = max(
        float(max(a_max_x.max(), b_max_x.max()) - min(a_min_x.min(), b_min_x.min())),
        1e-12,
    )
    tot_y = max(
        float(max(a_max_y.max(), b_max_y.max()) - min(a_min_y.min(), b_min_y.min())),
        1e-12,
    )
    span_x = (float((a_max_x - a_min_x).mean()) + float((b_max_x - b_min_x).mean())) / (
        2.0 * tot_x
    )
    span_y = (float((a_max_y - a_min_y).mean()) + float((b_max_y - b_min_y).mean())) / (
        2.0 * tot_y
    )
    if span_x <= span_y:
        sa0, sa1, oa0, oa1 = a_min_x, a_max_x, a_min_y, a_max_y
        sb0, sb1, ob0, ob1 = b_min_x, b_max_x, b_min_y, b_max_y
    else:
        sa0, sa1, oa0, oa1 = a_min_y, a_max_y, a_min_x, a_max_x
        sb0, sb1, ob0, ob1 = b_min_y, b_max_y, b_min_x, b_max_x
    ord_a = np.argsort(sa0, kind="mergesort")
    ord_b = np.argsort(sb0, kind="mergesort")
    sa0, sa1, oa0, oa1 = sa0[ord_a], sa1[ord_a], oa0[ord_a], oa1[ord_a]
    sb0, sb1, ob0, ob1 = sb0[ord_b], sb1[ord_b], ob0[ord_b], ob1[ord_b]
    b_prefix_max = np.maximum.accumulate(sb1)
    n_a = len(loop_a)
    block = 256
    chunk = 2048
    for start in range(0, n_a, block):
        stop = min(start + block, n_a)
        block_min = float(sa0[start])
        block_max = float(sa1[start:stop].max())
        lo = int(np.searchsorted(b_prefix_max, block_min - eps, side="left"))
        hi = int(np.searchsorted(sb0, block_max + eps, side="right"))
        for j_start in range(lo, hi, chunk):
            j_stop = min(j_start + chunk, hi)
            mask = (
                (sa1[start:stop, None] >= sb0[None, j_start:j_stop] - eps)
                & (sb1[None, j_start:j_stop] >= sa0[start:stop, None] - eps)
                & (oa1[start:stop, None] >= ob0[None, j_start:j_stop] - eps)
                & (ob1[None, j_start:j_stop] >= oa0[start:stop, None] - eps)
            )
            li, lj = np.nonzero(mask)
            if not len(li):
                continue
            for i, j in zip(ord_a[start + li], ord_b[j_start + lj]):
                if _segments_intersect(a1[i], a2[i], b1[j], b2[j], eps):
                    return True
    return False


def _segment_segment_dist2(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> np.ndarray:
    """Exact squared distance between pairs of closed 3D line segments."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    denom = a * e - b * b
    parallel = denom <= 1e-24 * a * e
    safe_denom = np.where(parallel, 1.0, denom)
    s = np.where(parallel, 0.0, np.clip((b * f - c * e) / safe_denom, 0.0, 1.0))
    t_nom = b * s + f
    safe_a = np.where(a > 0.0, a, 1.0)
    safe_e = np.where(e > 0.0, e, 1.0)
    t = np.where(
        t_nom < 0.0,
        0.0,
        np.where(t_nom > e, 1.0, np.where(e > 0.0, t_nom / safe_e, 0.0)),
    )
    s = np.where(
        t_nom < 0.0,
        np.where(a > 0.0, np.clip(-c / safe_a, 0.0, 1.0), 0.0),
        np.where(
            t_nom > e,
            np.where(a > 0.0, np.clip((b - c) / safe_a, 0.0, 1.0), 0.0),
            s,
        ),
    )
    diff = (p1 + s[:, None] * d1) - (p2 + t[:, None] * d2)
    return np.einsum("ij,ij->i", diff, diff)


def _has_non_topological_edge_contact(
    mesh: trimesh.Trimesh, eps: float = 1e-7
) -> bool:
    """Detect collinear edge overlaps, endpoints on other edges, or crossing edges."""
    edges = mesh.edges_unique
    n = len(edges)
    if n < 2:
        return False
    verts = mesh.vertices
    p0 = verts[edges[:, 0]]
    p1 = verts[edges[:, 1]]
    lo = np.minimum(p0, p1)
    hi = np.maximum(p0, p1)
    spans = hi - lo
    total = np.maximum(hi.max(axis=0) - lo.min(axis=0), 1e-12)
    axis = int(np.argmin(spans.mean(axis=0) / total))
    ax1 = (axis + 1) % 3
    ax2 = (axis + 2) % 3
    order = np.argsort(lo[:, axis], kind="mergesort")
    u = edges[order, 0]
    v = edges[order, 1]
    s_lo = lo[order]
    s_hi = hi[order]
    s_p0 = p0[order]
    s_p1 = p1[order]
    eps2 = eps * eps
    block = 128
    chunk = 1024
    for start in range(0, n, block):
        stop = min(start + block, n)
        block_max = float(s_hi[start:stop, axis].max())
        end = int(np.searchsorted(s_lo[:, axis], block_max + eps, side="right"))
        for j_start in range(start, end, chunk):
            j_stop = min(j_start + chunk, end)
            mask = (
                (
                    s_hi[start:stop, axis][:, None]
                    >= s_lo[j_start:j_stop, axis][None, :] - eps
                )
                & (
                    s_hi[start:stop, ax1][:, None]
                    >= s_lo[j_start:j_stop, ax1][None, :] - eps
                )
                & (
                    s_hi[j_start:j_stop, ax1][None, :]
                    >= s_lo[start:stop, ax1][:, None] - eps
                )
                & (
                    s_hi[start:stop, ax2][:, None]
                    >= s_lo[j_start:j_stop, ax2][None, :] - eps
                )
                & (
                    s_hi[j_start:j_stop, ax2][None, :]
                    >= s_lo[start:stop, ax2][:, None] - eps
                )
            )
            if j_start == start:
                i_idx = np.arange(start, stop)[:, None]
                j_idx = np.arange(j_start, j_stop)[None, :]
                mask &= i_idx < j_idx
            li, lj = np.nonzero(mask)
            if not len(li):
                continue
            ii = start + li
            jj = j_start + lj
            share_v = (
                (u[ii] == u[jj])
                | (u[ii] == v[jj])
                | (v[ii] == u[jj])
                | (v[ii] == v[jj])
            )
            non_adj = ~share_v
            if np.any(non_adj):
                ni, nj = ii[non_adj], jj[non_adj]
                if np.any(
                    _segment_segment_dist2(s_p0[ni], s_p1[ni], s_p0[nj], s_p1[nj])
                    <= eps2
                ):
                    return True
            if np.any(share_v):
                ai, aj = ii[share_v], jj[share_v]
                u_i, v_i, u_j, v_j = u[ai], v[ai], u[aj], v[aj]
                w = np.where((u_i == u_j) | (u_i == v_j), u_i, v_i)
                oa = np.where(u_i == w, v_i, u_i)
                ob = np.where(u_j == w, v_j, u_j)
                da = verts[oa] - verts[w]
                db = verts[ob] - verts[w]
                pos = np.einsum("ij,ij->i", da, db) > 0
                if np.any(pos):
                    da_p, db_p = da[pos], db[pos]
                    cross = np.cross(da_p, db_p)
                    c2 = np.einsum("ij,ij->i", cross, cross)
                    la2 = np.einsum("ij,ij->i", da_p, da_p)
                    lb2 = np.einsum("ij,ij->i", db_p, db_p)
                    if np.any(
                        (c2 <= eps2 * np.maximum(la2, lb2))
                        & (c2 <= 1e-18 * la2 * lb2)
                    ):
                        return True
    return False


def _pierces_face(body, mesh, eps=1e-7):
    """Use Manifold's spatial index to test open edge segments against triangles."""
    segments = mesh.vertices[mesh.edges_unique]
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    for (start, end), length in zip(segments, lengths):
        # RayHit.distance is fractional. Ignore the incident vertex fans and
        # numerical hits on faces containing the full edge.
        for hit in body.ray_cast(start, end):
            if (min(hit.distance, 1 - hit.distance) * length > eps
                    and abs(np.dot(hit.normal, end - start)) > eps):
                return True
    return False


def _loop_normal(points):
    centered = points - points.mean(axis=0)
    return np.cross(centered, np.roll(centered, -1, axis=0)).sum(axis=0)


def _sample(curve):
    if isinstance(curve, Line2D):
        return np.array([curve.start, curve.end], float)
    if isinstance(curve, Circle2D):
        if curve.radius <= 0:
            raise ValueError("Radius must be positive")
        t = np.linspace(0, math.tau, 65)
        return curve.center + curve.radius * np.column_stack((np.cos(t), np.sin(t)))
    if isinstance(curve, Arc2D):
        points = np.array([curve.start, curve.mid, curve.end], float)
        delta = points[1:] - points[0]
        center = points[0] + np.linalg.solve(2 * delta, (delta**2).sum(axis=1))
        start, mid, end = np.arctan2(*(points - center).T[::-1])
        span = (end - start) % math.tau
        if (mid - start) % math.tau > span:
            span -= math.tau
        t = np.linspace(
            start, start + span, max(2, math.ceil(abs(span) * 64 / math.tau)) + 1
        )
        return center + np.linalg.norm(points[0] - center) * np.column_stack(
            (np.cos(t), np.sin(t))
        )
    if isinstance(curve, Ellipse2D):
        if not (
            math.isfinite(curve.major_radius)
            and math.isfinite(curve.minor_radius)
            and curve.major_radius >= curve.minor_radius > 0
        ):
            raise ValueError("Ellipse requires major_radius >= minor_radius > 0")
        span = curve.end_rad - curve.start_rad
        if not (1e-12 < abs(span) <= math.tau + 1e-9):
            raise ValueError("Ellipse angular span must be in (0, 2*pi]")
        n = max(4, math.ceil(abs(span) * 64 / math.tau)) + 1
        t = np.linspace(curve.start_rad, curve.end_rad, n)
        local = np.column_stack(
            (curve.major_radius * np.cos(t), curve.minor_radius * np.sin(t))
        )
        c, s = math.cos(curve.rotation_rad), math.sin(curve.rotation_rad)
        rot = np.array([[c, -s], [s, c]])
        return np.asarray(curve.center, float) + local @ rot.T
    if isinstance(curve, Bezier2D):
        pts = np.asarray(curve.control_points, float)
        if len(pts) < 2:
            raise ValueError("Bezier requires at least two control points")
        n = len(pts) - 1
        weights = (
            np.ones(len(pts), float)
            if curve.weights is None
            else np.asarray(curve.weights, float)
        )
        if len(weights) != len(pts) or np.any(weights <= 0) or not np.isfinite(weights).all():
            raise ValueError("Invalid Bezier weights")
        t = np.linspace(0.0, 1.0, 33)
        binom = np.array([math.comb(n, i) for i in range(n + 1)], float)
        k = np.arange(n + 1)
        basis = binom * (t[:, None] ** k) * ((1.0 - t[:, None]) ** (n - k)) * weights
        return (basis @ pts) / basis.sum(axis=1, keepdims=True)

    # Interpolating Catmull-Rom spline, with periodic or clamped end controls.
    p = np.array(curve.points, float)
    if curve.closed and np.allclose(p[0], p[-1]):
        p = p[:-1]
    if len(p) < 2:
        raise ValueError("Spline needs at least two points")
    controls = np.pad(
        p,
        ((1, 2 if curve.closed else 1), (0, 0)),
        mode="wrap" if curve.closed else "edge",
    )
    t = np.arange(16)[:, None] / 16
    spans = []
    for i in range(len(controls) - 3):
        a, b, c, d = controls[i : i + 4]
        spans.append(
            b
            + 0.5
            * t
            * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
        )
    return np.vstack([*spans, controls[-2]])


def _mesh(body):
    mesh = body.to_mesh64()
    return trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts, process=False)


def _body(vertices, triangles):
    return Manifold(
        m.Mesh64(
            np.array(vertices, dtype=np.float64, order="C"),
            np.array(triangles, dtype=np.uint64, order="C"),
        )
    )


def _resample(p, n):
    # Preserve corners while splitting the longest remaining intervals.
    lengths = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    counts = np.ones(len(p), int)
    for _ in range(n - len(p)):
        counts[np.argmax(lengths / counts)] += 1
    return np.vstack(
        [
            np.linspace(a, b, num, endpoint=False)
            for a, b, num in zip(p, np.roll(p, -1, axis=0), counts)
        ]
    )


def _stitch(layers, bottom, top, closed=False):
    """Join corresponding contours, retaining the reverse winding of holes."""
    count = sum(map(len, bottom))
    starts = np.cumsum([0] + list(map(len, bottom)))
    i = np.arange(count)
    j = i + 1
    j[starts[1:] - 1] = starts[:-1]
    triangles = []
    for layer in range(len(layers) if closed else len(layers) - 1):
        base = layer * count
        nxt = (layer + 1) % len(layers) * count
        triangles.extend(
            [
                np.column_stack((base + i, base + j, nxt + j)),
                np.column_stack((base + i, nxt + j, nxt + i)),
            ]
        )
    if not closed:
        triangles.extend(
            [
                m.triangulate(bottom)[:, ::-1],
                m.triangulate(top) + (len(layers) - 1) * count,
            ]
        )
    vertices = np.vstack(layers)
    faces = np.vstack(triangles)
    body = _body(vertices, faces)
    return _body(vertices, faces[:, ::-1]) if body.volume() < 0 else body


class ManifoldKernel:
    def __init__(self):
        self._ids = itertools.count(1)
        self._shapes: dict[ShapeId, Manifold] = {}
        self._wires: dict[WireId, tuple[np.ndarray, Plane, bool]] = {}
        self._faces: dict[FaceId, tuple[CrossSection, Plane]] = {}
        self._edges = {}
        self._regions = {}
        self._topology = {}
        self._facet_parents = {}
        self._solid_faces = {}

    def capabilities(self) -> KernelCapabilities:
        return KernelCapabilities(
            "manifold",
            getattr(m, "__version__", None) or version("manifold3d"),
            False,
            True,
            False,
            False,
            True,
            False,
        )

    def close(self) -> None:
        for arena in (
            self._shapes,
            self._wires,
            self._faces,
            self._edges,
            self._regions,
            self._topology,
            self._facet_parents,
            self._solid_faces,
        ):
            arena.clear()

    def last_face_history(self) -> None:
        return None

    def fallbacks(self) -> list[FallbackRecord]:
        return []

    def clear_fallbacks(self) -> None:
        return None

    def _solid_face_ids(self, shape, solid):
        return self._solid_faces[solid]

    def _labeled_mesh(self, shape, parents, points=None):
        # Manifold preserves explicit face_id through retriangulation. Use a
        # distinct ID per facet since a smooth cluster need not be planar.
        mesh, entities, groups, _ = self._clusters(shape)
        ids = np.arange(len(mesh.faces), dtype=np.uint64)
        source = np.empty(len(ids), dtype=np.uint64)
        for face, group in zip(entities["face"], groups, strict=True):
            source[group] = face.id
        run = Manifold.reserve_ids(1)
        parents[run] = source
        return Manifold(
            m.Mesh64(
                np.array(mesh.vertices if points is None else points, dtype=np.float64),
                np.array(mesh.faces, dtype=np.uint64),
                run_index=np.array([0, ids.size * 3], dtype=np.uint64),
                run_original_id=np.array([run], dtype=np.uint32),
                face_id=ids,
            )
        )

    def _facet_history(self, shape):
        parents = self._facet_parents.get(shape)
        if parents is None:
            return None
        _, entities, groups, _ = self._clusters(shape)
        return {
            face.id: tuple(int(fid) for fid in np.unique(parents[group]) if fid)
            for face, group in zip(entities["face"], groups, strict=True)
        }

    def _store(self, body, parents=None):
        if body.status() != m.Error.NoError or body.is_empty() or body.volume() <= 0:
            raise ValueError(f"Empty or invalid result ({body.status()})")
        key = ShapeId(next(self._ids))
        self._shapes[key] = body
        if parents is not None:
            mesh = body.to_mesh64()
            lineage = np.zeros(len(mesh.tri_verts), dtype=np.uint64)
            # Generated faces (e.g. half-space caps) have independent runs.
            for i, run in enumerate(mesh.run_original_id):
                source = parents.get(int(run))
                if source is not None:
                    start, stop = (int(v) // 3 for v in mesh.run_index[i:i+2])
                    lineage[start:stop] = source[mesh.face_id[start:stop]]
            self._facet_parents[key] = lineage
        return key

    @_operation
    def make_wire(self, curves: Sequence[Curve2D], plane: Plane) -> WireId:
        points = []
        for curve in curves:
            p = _sample(curve)
            if points and math.dist(points[-1], p[0]) > 1e-7:
                raise ValueError("Disconnected wire")
            points.extend(p[1:] if points else p)
        if len(points) < 2:
            raise ValueError("Empty wire")
        closed = math.dist(points[0], points[-1]) < 1e-7
        p = np.array(points[:-1] if closed else points, dtype=float)
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite wire coordinates")
        if closed:
            if len(p) < 3:
                raise ValueError("Degenerate loop")
            if _has_self_intersection(p):
                raise ValueError("Self-intersecting 2D wire")
            p = _ccw(p)
        key = WireId(next(self._ids))
        self._wires[key] = p, plane, closed
        return key

    def make_wire_3d(self, curves: Sequence[Curve3D]) -> WireId:
        raise KernelError(
            "UNSUPPORTED_OP", "make_wire_3d", "Not supported by ManifoldKernel"
        )

    def make_bspline_surface(
        self,
        poles: Sequence[Sequence[Vec3]],
        *,
        u_degree: int = 3,
        v_degree: int = 3,
        weights: Sequence[Sequence[float]] | None = None,
        u_periodic: bool = False,
        v_periodic: bool = False,
    ) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP",
            "make_bspline_surface",
            "Freeform surfaces are not supported by ManifoldKernel",
        )

    def interpolate_surface(
        self,
        points: Sequence[Sequence[Vec3]],
        *,
        min_degree: int = 3,
        max_degree: int = 8,
        tolerance: float = 1e-4,
    ) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP",
            "interpolate_surface",
            "Freeform surfaces are not supported by ManifoldKernel",
        )

    def make_bezier_surface(
        self,
        poles: Sequence[Sequence[Vec3]],
        *,
        weights: Sequence[Sequence[float]] | None = None,
    ) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP",
            "make_bezier_surface",
            "Freeform surfaces are not supported by ManifoldKernel",
        )

    def make_coons_surface(
        self,
        boundary_wires: Sequence[WireId],
        *,
        style: CoonsStyle = "coons",
    ) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP",
            "make_coons_surface",
            "Freeform surfaces are not supported by ManifoldKernel",
        )

    def make_filling_surface(
        self,
        boundary_wires: Sequence[WireId],
        *,
        continuity: FillingContinuity = "g0",
        support_faces: Sequence[tuple[int, FaceId]] = (),
        constraint_points: Sequence[Vec3] = (),
        degree: int = 3,
    ) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP",
            "make_filling_surface",
            "Freeform surfaces are not supported by ManifoldKernel",
        )

    def make_ruled_surface(self, wire_a: WireId, wire_b: WireId) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP",
            "make_ruled_surface",
            "Freeform surfaces are not supported by ManifoldKernel",
        )

    def make_extruded_surface(
        self, wire: WireId, direction: Vec3, distance: float
    ) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP",
            "make_extruded_surface",
            "Freeform surfaces are not supported by ManifoldKernel",
        )

    def make_revolved_surface(
        self, wire: WireId, axis_origin: Vec3, axis_dir: Vec3, angle_rad: float
    ) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP",
            "make_revolved_surface",
            "Freeform surfaces are not supported by ManifoldKernel",
        )

    def make_planar_surface(
        self, outer: WireId, holes: Sequence[WireId] = ()
    ) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP",
            "make_planar_surface",
            "Freeform surfaces are not supported by ManifoldKernel",
        )

    def sew_shapes(
        self,
        shapes: Sequence[ShapeId],
        *,
        tolerance: float = 1e-4,
        make_solid: bool = True,
    ) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP",
            "sew_shapes",
            "Surface sewing is not supported by ManifoldKernel",
        )

    def project_hlr(
        self,
        shapes: Sequence[ShapeId],
        view_dir: Vec3,
        *,
        up: Vec3 = (0.0, 0.0, 1.0),
        include_hidden: bool = True,
        include_outlines: bool = True,
        include_smooth: bool = False,
        section_plane: Plane | None = None,
        deflection: float = 0.05,
    ) -> HlrProjection:
        raise KernelError(
            "UNSUPPORTED_OP",
            "project_hlr",
            "2D HLR projection is not supported by ManifoldKernel",
        )

    def _loop(self, key):
        p, plane, closed = self._wires[key]
        if not closed:
            raise ValueError("Expected a closed wire")
        return p, plane

    @_operation
    def make_face(self, outer: WireId, holes: Sequence[WireId] = ()) -> FaceId:
        p, plane = self._loop(outer)
        outer_cs = CrossSection([p])
        outer_area = float(outer_cs.area())
        if outer_cs.is_empty() or outer_area <= 0:
            raise ValueError("Empty profile")
        section = outer_cs
        accum_holes = CrossSection()
        prev_holes: list[np.ndarray] = []
        frame = _frame(plane)[:, :3]
        for hole in holes:
            loop, base = self._loop(hole)
            local = (_world(loop, base) - plane.origin) @ frame
            if np.abs(local[:, 2]).max() > 1e-7:
                raise ValueError("Noncoplanar hole")
            h_2d = _ccw(local[:, :2])
            h_cs = CrossSection([h_2d])
            h_area = float(h_cs.area())
            if (
                h_cs.is_empty()
                or h_area <= 0
                or (h_cs ^ outer_cs).is_empty()
                or float((h_cs - outer_cs).area()) > 1e-6
                or float((outer_cs - h_cs).area()) > outer_area - h_area + 1e-5
                or _loops_intersect(p, h_2d)
                or not (accum_holes ^ h_cs).is_empty()
                or any(_loops_intersect(prev, h_2d) for prev in prev_holes)
            ):
                raise ValueError(
                    "Invalid hole: must lie strictly inside outer boundary without overlapping"
                )
            section -= h_cs
            accum_holes += h_cs
            prev_holes.append(h_2d)
        if section.is_empty() or float(section.area()) <= 0:
            raise ValueError("Empty profile")
        key = FaceId(next(self._ids))
        self._faces[key] = section, plane
        return key

    @_operation
    def make_box(self, dx: float, dy: float, dz: float, plane: Plane) -> ShapeId:
        return self._store(
            Manifold.cube([dx, dy, dz], center=False).transform(_frame(plane))
        )

    @_operation
    def make_cylinder(self, radius: float, height: float, plane: Plane) -> ShapeId:
        return self._store(
            Manifold.cylinder(height, radius, radius, 64).transform(_frame(plane))
        )

    @_operation
    def make_cone(self, r1: float, r2: float, height: float, plane: Plane) -> ShapeId:
        if not (math.isfinite(height) and height > 0):
            raise ValueError("Expected finite positive height")
        if not (0 <= r1 < math.inf and 0 <= r2 < math.inf and r1 != r2):
            raise ValueError("Invalid cone radii")
        return self._store(
            Manifold.cylinder(height, r1, r2, 64).transform(_frame(plane))
        )

    @_operation
    def make_sphere(self, radius: float, center: Vec3) -> ShapeId:
        # The initial 48-segment mesh underestimates volume by just over 1%.
        sphere = Manifold.sphere(radius, 48).refine(2)
        sphere = sphere.warp_batch(
            lambda p: p * (radius / np.linalg.norm(p, axis=1, keepdims=True))
        )
        return self._store(sphere.translate(center))

    def make_torus(
        self,
        major_radius: float,
        minor_radius: float,
        plane: Plane,
        angle_rad: float = math.tau,
    ) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP", "make_torus", "Not supported by ManifoldKernel"
        )

    def make_wedge(
        self,
        dx: float,
        dy: float,
        dz: float,
        xmin: float,
        zmin: float,
        xmax: float,
        zmax: float,
        plane: Plane,
    ) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP", "make_wedge", "Not supported by ManifoldKernel"
        )

    @_operation
    def extrude(
        self,
        face: FaceId,
        distance: float,
        symmetric: bool = False,
        *,
        draft_angle_rad: float = 0.0,
    ) -> ShapeId:
        if draft_angle_rad != 0.0:
            raise KernelError(
                "UNSUPPORTED_OP",
                "extrude",
                "ManifoldKernel does not support drafted extrude",
            )
        section, plane = self._faces[face]
        offset = -abs(distance) / 2 if symmetric else min(0, distance)
        solid = Manifold.extrude(section, abs(distance)).translate((0, 0, offset))
        return self._store(solid.transform(_frame(plane)))

    @_operation
    def revolve(
        self, face: FaceId, axis_origin: Vec3, axis_dir: Vec3, angle_rad: float
    ) -> ShapeId:
        if not (math.isfinite(angle_rad) and 0 < abs(angle_rad) <= math.tau + 1e-9):
            raise ValueError("Revolve angle must be in (0, 2*pi] radians")
        if not np.isfinite([axis_origin, axis_dir]).all():
            raise ValueError("Expected a finite axis with nonzero direction")
        section, plane = self._faces[face]
        z = _unit(axis_dir)
        n = _unit(plane.normal)
        if abs(z @ n) > 1e-7 or abs((np.array(axis_origin) - plane.origin) @ n) > 1e-7:
            raise ValueError("Axis must lie in the profile plane")
        x = _unit(np.cross(n, z))
        loops = [_world(p, plane) - axis_origin for p in section.to_polygons()]
        if np.vstack(loops).mean(axis=0) @ x < 0:
            x = -x
        basis = np.column_stack((x, z))
        reverse = np.linalg.det(_frame(plane)[:, :2].T @ basis) < 0
        radial = [(p[::-1] if reverse else p) @ basis for p in loops]
        for contour in radial:
            if contour[:, 0].min() < -1e-7:
                raise ValueError("Profile must not cross the revolve axis")
            contour[:, 0] = np.maximum(contour[:, 0], 0)
        clamped = math.copysign(min(abs(angle_rad), math.tau), angle_rad)
        body = Manifold.revolve(CrossSection(radial), 64, math.degrees(clamped))
        return self._store(
            body.transform(np.column_stack((x, np.cross(z, x), z, axis_origin)))
        )

    @_operation
    def loft(
        self,
        profiles: Sequence[WireId | FaceId],
        ruled: bool = False,
        *,
        guides: Sequence[WireId] = (),
        continuity: Literal["c0", "g1", "c1", "g2", "c2"] = "c2",
        smoothing: bool = False,
        check_compatibility: bool = True,
        start_vertex: Vec3 | None = None,
        end_vertex: Vec3 | None = None,
        solid: bool = True,
    ) -> ShapeId:
        if (
            guides
            or start_vertex is not None
            or end_vertex is not None
            or not solid
            or continuity != "c2"
            or smoothing
            or not check_compatibility
        ):
            raise KernelError(
                "UNSUPPORTED_OP",
                "loft",
                "Advanced loft options (guides, vertices, continuity/smoothing, shell) are not supported by ManifoldKernel",
            )
        sections = []
        for key in profiles:
            if key in self._wires:
                p, plane = self._loop(key)
                loops = [p]
            else:
                section, plane = self._faces[key]
                loops = section.to_polygons()
            sections.append((loops, plane))
        if len(sections) < 2 or len({len(s[0]) for s in sections}) != 1:
            raise ValueError("Need two or more profiles with matching contours")
        sizes = [max(map(len, group)) for group in zip(*(s[0] for s in sections))]
        layers = []
        previous = []
        for loops, plane in sections:
            sampled = [_resample(p, n) for p, n in zip(loops, sizes)]
            world = [_world(p, plane) for p in sampled]
            if layers:
                for i, (cur, prev) in enumerate(zip(world, previous)):
                    if _loop_normal(cur) @ _loop_normal(prev) < 0:
                        cur = cur[::-1]
                        # Reflect the cap frame to preserve its local winding.
                        sampled[i] = sampled[i][::-1] * (1, -1)
                    costs = [
                        ((np.roll(cur, -s, axis=0) - prev) ** 2).sum()
                        for s in range(len(cur))
                    ]
                    start = np.argmin(costs)
                    world[i] = np.roll(cur, -start, axis=0)
                    sampled[i] = np.roll(sampled[i], -start, axis=0)
            else:
                bottom = sampled
            layers.append(np.vstack(world))
            previous = world
        return self._store(_stitch(layers, bottom, sampled))

    @_operation
    def sweep(
        self,
        profile: FaceId | WireId | Sequence[FaceId | WireId],
        path: WireId,
        *,
        mode: Literal[
            "corrected_frenet", "frenet", "fixed", "fixed_binormal"
        ] = "corrected_frenet",
        binormal: Vec3 | None = None,
        aux_spine: WireId | None = None,
        aux_contact: Literal["none", "contact", "contact_on_border"] = "none",
        transition: Literal["transformed", "round", "right"] = "transformed",
        scale_law: Sequence[tuple[float, float]] | None = None,
        make_solid: bool = True,
    ) -> ShapeId:
        if (
            not isinstance(profile, int)
            or mode != "corrected_frenet"
            or binormal is not None
            or aux_spine is not None
            or aux_contact != "none"
            or transition != "transformed"
            or scale_law is not None
            or not make_solid
        ):
            raise KernelError(
                "UNSUPPORTED_OP",
                "sweep",
                "Advanced sweep options are not supported by ManifoldKernel",
            )
        if profile in self._wires:
            p_loop, base = self._loop(profile)
            section = CrossSection([p_loop])
        else:
            section, base = self._faces[profile]
        loops = section.to_polygons()
        p = np.vstack(loops)
        points, plane, closed = self._wires[path]
        route = _world(points, plane)
        segments = np.diff(np.vstack((route, route[0])) if closed else route, axis=0)
        directions = np.array([_unit(v) for v in segments])
        tangents = [
            _unit(directions[i - 1] + directions[i])
            for i in range(len(directions))
            if i or closed
        ]
        if not closed:
            tangents = [directions[0], *tangents, directions[-1]]
        prev = tangents[0]
        x = np.asarray(base.x_dir)
        if np.linalg.norm(np.cross(prev, x)) < 1e-9:
            x = np.asarray(Plane.from_normal((0, 0, 0), prev).x_dir)
        x = _unit(x - prev * (prev @ x))
        layers = []
        for origin, tangent in zip(route, tangents):
            # Shortest rotation between tangents, applied to the previous transverse axis.
            x = _unit(x - (prev + tangent) * (x @ tangent) / (1 + prev @ tangent))
            layers.append(origin + p @ np.stack([x, np.cross(tangent, x)]))
            prev = tangent
        return self._store(_stitch(layers, loops, loops, closed))

    @_operation
    def boolean(
        self,
        op: Literal["union", "cut", "intersect"],
        target: ShapeId,
        tools: Sequence[ShapeId],
        *,
        fuzzy_tol: float = 0.0,
        glue: GlueMode = "off",
        simplify: bool = False,
        allow_fallback: bool = True,
    ) -> ShapeId:
        del allow_fallback
        if fuzzy_tol != 0.0 or glue != "off" or simplify:
            raise KernelError(
                "UNSUPPORTED_OP",
                "boolean",
                "Fuzzy tolerances, glue modes, and simplification are not supported by ManifoldKernel",
            )
        mode = {
            "union": m.OpType.Add,
            "cut": m.OpType.Subtract,
            "intersect": m.OpType.Intersect,
        }[op]
        parents = {}
        operands = [self._labeled_mesh(i, parents) for i in (target, *tools)]
        return self._store(Manifold.batch_boolean(operands, mode), parents)

    def split(
        self,
        target: ShapeId,
        tools: Sequence[ShapeId | Plane],
        *,
        fuzzy_tol: float = 0.0,
        keep_merged: bool = False,
    ) -> list[ShapeId]:
        del target, tools, fuzzy_tol, keep_merged
        raise KernelError("UNSUPPORTED_OP", "split", "Not supported by ManifoldKernel")

    def section(
        self,
        shape: ShapeId,
        tool: Plane | ShapeId,
        *,
        approximate: bool = True,
        deflection: float = 0.05,
    ) -> SectionResult:
        del shape, tool, approximate, deflection
        raise KernelError(
            "UNSUPPORTED_OP", "section", "Not supported by ManifoldKernel"
        )

    def project_wire(
        self,
        wire: WireId,
        target: ShapeId,
        *,
        direction: Vec3 | None = None,
    ) -> list[WireId]:
        del wire, target, direction
        raise KernelError(
            "UNSUPPORTED_OP", "project_wire", "Not supported by ManifoldKernel"
        )

    def imprint(
        self,
        shape: ShapeId,
        wire: WireId,
        *,
        direction: Vec3 | None = None,
        fuzzy_tol: float = 0.0,
    ) -> ShapeId:
        del shape, wire, direction, fuzzy_tol
        raise KernelError(
            "UNSUPPORTED_OP", "imprint", "Not supported by ManifoldKernel"
        )

    def wrap_cylinder(
        self,
        curves: Sequence[Curve2D],
        radius: float,
        plane: Plane,
        *,
        depth: float = 0.0,
        outward: bool = True,
        holes: Sequence[Sequence[Curve2D]] = (),
    ) -> ShapeId:
        del curves, radius, plane, depth, outward, holes
        raise KernelError(
            "UNSUPPORTED_OP", "wrap_cylinder", "Not supported by ManifoldKernel"
        )

    def heal(
        self,
        shape: ShapeId,
        *,
        unify_same_domain: bool = True,
        fix_small_faces: bool = True,
        sew: bool = False,
        tolerance: float = 1e-4,
    ) -> ShapeId:
        del shape, unify_same_domain, fix_small_faces, sew, tolerance
        raise KernelError("UNSUPPORTED_OP", "heal", "Not supported by ManifoldKernel")

    def defeature(
        self,
        shape: ShapeId,
        faces: Sequence[FaceId],
        *,
        fuzzy_tol: float = 0.0,
    ) -> ShapeId:
        del shape, faces, fuzzy_tol
        raise KernelError(
            "UNSUPPORTED_OP", "defeature", "Not supported by ManifoldKernel"
        )

    @_operation
    def transform(self, shape: ShapeId, matrix: Mat4) -> ShapeId:
        m_arr = np.asarray(matrix, dtype=float).reshape(4, 4)
        r = m_arr[:3, :3]
        if not (
            np.isfinite(m_arr).all()
            and np.allclose(m_arr[3], (0, 0, 0, 1))
            and np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            and np.isclose(np.linalg.det(r), 1.0, atol=1e-5)
        ):
            raise ValueError("Expected a proper rigid transform (det=+1)")
        parents = {}
        return self._store(self._labeled_mesh(shape, parents).transform(m_arr[:3]), parents)

    @_operation
    def mirror(self, shape: ShapeId, plane: Plane) -> ShapeId:
        origin = np.asarray(plane.origin)
        parents = {}
        body = self._labeled_mesh(shape, parents)
        return self._store(
            body.translate(-origin).mirror(plane.normal).translate(origin), parents
        )

    def _describe(self, kind, geom, points, center, measure, axis=None, radius=None):
        center = tuple(map(float, center))
        if axis is not None:
            axis = tuple(map(float, axis))
        bounds = BBox(tuple(points.min(axis=0)), tuple(points.max(axis=0)))
        signature = compute_entity_signature(kind, geom, center, measure, axis, radius)
        return EntityDescriptor(
            next(self._ids),
            kind,
            geom,
            bounds,
            center,
            float(measure),
            axis,
            radius,
            signature,
        )

    def _clusters(self, shape):
        if shape in self._topology:
            return self._topology[shape]
        body = self._shapes[shape]
        mesh = _mesh(body)
        normals = mesh.face_normals
        adjacency = mesh.face_adjacency
        smooth = (normals[adjacency[:, 0]] * normals[adjacency[:, 1]]).sum(
            axis=1
        ) > math.cos(math.radians(15))
        parents = self._facet_parents.get(shape)
        if parents is not None:
            # Keep different parent faces and newly generated facets in separate
            # clusters even when their normals pass the smoothing test.
            smooth &= parents[adjacency[:, 0]] == parents[adjacency[:, 1]]
        groups = _components(len(mesh.faces), adjacency[smooth])
        labels = np.empty(len(mesh.faces), int)
        faces = []
        for i, group in enumerate(groups):
            labels[group] = i
            indices = np.unique(mesh.faces[group])
            p = mesh.vertices[indices]
            areas = mesh.area_faces[group]
            center = np.average(mesh.triangles_center[group], weights=areas, axis=0)
            geom, axis, radius = _surface(p, normals[group])
            face = self._describe("face", geom, p, center, areas.sum(), axis, radius)
            faces.append(face)
            self._regions[face.id] = shape, indices, group, face

        # Split disconnected boundaries of the same two faces (e.g. multiple bores).
        boundaries = defaultdict(list)
        for pair, segment in zip(
            labels[adjacency[~smooth]], mesh.face_adjacency_edges[~smooth]
        ):
            if pair[0] != pair[1]:
                boundaries[tuple(sorted(pair))].append(segment)
        edges = []
        polylines = []
        corners = set()
        for (a, b), segments in boundaries.items():
            incident = defaultdict(list)
            for i, segment in enumerate(segments):
                for v in segment:
                    incident[v].append(i)
            corners.update(v for v, adj in incident.items() if len(adj) != 2)
            links = [
                pair for adj in incident.values() for pair in itertools.pairwise(adj)
            ]
            for group in _components(len(segments), links):
                ids = np.asarray(segments)[group]
                lines = mesh.vertices[ids]
                p = mesh.vertices[np.unique(ids)]
                lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
                center = np.average(lines.mean(axis=1), weights=lengths, axis=0)
                geom, axis, radius = _curve(p)
                edge = self._describe(
                    "edge", geom, p, center, lengths.sum(), axis, radius
                )
                self._edges[edge.id] = shape, edge, faces[a], faces[b]
                edges.append(edge)
                polylines.append(lines)

        vertices = [
            self._describe("vertex", "point", v[None, :], v, 0)
            for v in mesh.vertices[sorted(corners)]
        ]
        solids = []
        for component in body.decompose():
            if component.volume() > 0:
                part = _mesh(component)
                solids.append(
                    self._describe(
                        "solid",
                        "solid",
                        part.vertices,
                        part.center_mass,
                        component.volume(),
                    )
                )
                if len(part.faces) == len(mesh.faces):
                    self._solid_faces[solids[-1].id] = [f.id for f in faces]
                else:
                    # A corner can be shared by disjoint components. Match a
                    # whole triangle, independent of decomposition's reindexing.
                    triangles = {frozenset(map(tuple, tri)) for tri in part.triangles}
                    self._solid_faces[solids[-1].id] = [
                        f.id for f, group in zip(faces, groups, strict=True)
                        if frozenset(map(tuple, mesh.triangles[group[0]])) in triangles
                    ]
        entities = {"face": faces, "edge": edges, "solid": solids, "vertex": vertices}
        self._topology[shape] = mesh, entities, groups, polylines
        return self._topology[shape]

    @_operation
    def entities(
        self, shape: ShapeId, kind: Literal["solid", "face", "edge", "vertex"]
    ) -> list[EntityDescriptor]:
        return list(self._clusters(shape)[1][kind])

    @_operation
    def tessellate(
        self,
        shape: ShapeId,
        linear_deflection: float = 0.05,
        angular_deflection: float = 0.25,
        *,
        options: MeshOptions | None = None,
    ) -> Tessellation:
        opts = (
            options
            if options is not None
            else MeshOptions(
                linear_deflection=linear_deflection,
                angular_deflection=angular_deflection,
            )
        )
        _validate_mesh_options(opts)
        mesh, entities, groups, lines = self._clusters(shape)
        # Duplicate across creases but smooth within a logical face.
        positions, normals, indices = [], [], []
        offset = 0
        for group in groups:
            unique, local = np.unique(mesh.faces[group].ravel(), return_inverse=True)
            positions.append(mesh.vertices[unique])
            normal = np.zeros((len(unique), 3))
            np.add.at(
                normal,
                local,
                np.repeat(
                    mesh.face_normals[group] * mesh.area_faces[group, None], 3, axis=0
                ),
            )
            normals.append(normal / np.linalg.norm(normal, axis=1, keepdims=True))
            indices.append(local.reshape(-1, 3) + offset)
            offset += len(unique)
        segments = np.vstack(lines).reshape(-1, 3) if lines else np.empty((0, 3))
        return Tessellation(
            np.vstack(positions).astype(np.float32),
            np.vstack(normals).astype(np.float32),
            np.vstack(indices).astype(np.uint32),
            segments.astype(np.float32),
            _ranges(groups),
            _ranges(lines),
            tuple(entities["face"]),
            tuple(entities["edge"]),
        )

    @_operation
    def validate(
        self, shape: ShapeId, allow_multi_solid: bool = False
    ) -> ValidationResult:
        body = self._shapes[shape]
        mesh = _mesh(body)
        comps = [c for c in body.decompose() if c.volume() > 0]
        count = len(comps)
        closed = (
            body.status() == m.Error.NoError
            and body.num_tri() > 0
            and bool(mesh.is_watertight)
        )
        issues = []
        if not closed:
            issues.append(f"Mesh is not closed ({body.status()})")
        if not math.isfinite(body.volume()) or not body.volume() > 0:
            issues.append("Nonpositive volume")
        if len(mesh.vertices) > 0:
            pts = np.round(mesh.vertices, 7) + 0.0
            unique_pts, inv = np.unique(pts, axis=0, return_inverse=True)
            if len(unique_pts) < len(mesh.vertices):
                edges_geom = np.sort(inv[mesh.edges], axis=1)
                _, edge_counts = np.unique(edges_geom, axis=0, return_counts=True)
                if np.any(edge_counts != 2):
                    issues.append("Non-manifold shared edge detected")
                else:
                    issues.append("Non-manifold pinch vertex detected")
                closed = False
            elif _has_non_topological_edge_contact(mesh):
                issues.append("Non-manifold edge contact detected")
                closed = False
            elif _pierces_face(body, mesh):
                issues.append("Self-intersection: edge pierces face")
                closed = False
        if count == 0:
            issues.append("No solids")
        elif not allow_multi_solid and count != 1:
            issues.append(f"Expected 1 connected solid, found {count}")
        return ValidationResult(not issues, closed, count, tuple(issues))

    @_operation
    def bounding_box(self, shape: ShapeId) -> BBox:
        bounds = self._shapes[shape].bounding_box()
        return BBox(tuple(bounds[:3]), tuple(bounds[3:]))

    @_operation
    def mass_properties(self, shape: ShapeId) -> MassProperties:
        body = self._shapes[shape]
        props = _mesh(body).mass_properties
        return MassProperties(
            float(body.volume()),
            float(body.surface_area()),
            tuple(float(x) for x in props.center_mass),
            tuple(tuple(float(v) for v in row) for row in props.inertia),
        )

    @_operation
    def principal_inertia(self, shape: ShapeId) -> PrincipalInertia:
        mp = self.mass_properties(shape)
        if not (math.isfinite(mp.volume) and mp.volume > 0.0):
            raise ValueError("Principal inertia requires a positive-volume solid")
        tensor = np.asarray(mp.inertia_tensor, dtype=float)
        vals, vecs = np.linalg.eigh(0.5 * (tensor + tensor.T))
        order = np.argsort(vals)[::-1]
        vals = np.maximum(vals[order], 0.0)
        vecs = vecs[:, order]
        if float(np.linalg.det(vecs)) < 0.0:
            vecs[:, 2] = -vecs[:, 2]
        moments = tuple(float(v) for v in vals)
        axes = tuple(tuple(float(c) for c in vecs[:, i]) for i in range(3))
        radii = tuple(float(math.sqrt(v / mp.volume)) for v in vals)
        return PrincipalInertia(
            moments=(moments[0], moments[1], moments[2]),
            axes=(axes[0], axes[1], axes[2]),
            radii_of_gyration=(radii[0], radii[1], radii[2]),
        )

    @_operation
    def classify_points(
        self, shape: ShapeId, points: Sequence[Vec3], tol: float = 1e-6
    ) -> list[PointClassification]:
        if (
            isinstance(tol, bool)
            or not isinstance(tol, (int, float))
            or not math.isfinite(tol)
            or float(tol) < 0.0
        ):
            raise ValueError("Tolerance must be a finite non-negative number")
        mesh = _mesh(self._shapes[shape])
        parsed = [_parse_point(pt) for pt in points]
        if not parsed:
            return []
        pts = np.asarray(parsed, dtype=float)
        _, dists, _ = trimesh.proximity.closest_point_naive(mesh, pts)
        tol_f = float(tol)
        results: list[PointClassification] = ["out"] * len(parsed)
        off_surface = np.nonzero(dists > tol_f)[0]
        on_surface = np.nonzero(dists <= tol_f)[0]
        for idx in on_surface:
            results[int(idx)] = "on"
        if len(off_surface):
            wn = _winding_numbers(mesh.triangles, pts[off_surface])
            for idx, w in zip(off_surface, wn):
                results[int(idx)] = "in" if w > 0.5 else "out"
        return results

    @_operation
    def classify_point(
        self, shape: ShapeId, point: Vec3, tol: float = 1e-6
    ) -> PointClassification:
        return self.classify_points(shape, [point], tol=tol)[0]

    @_operation
    def closest_point(self, shape: ShapeId, point: Vec3) -> DistanceResult:
        mesh = _mesh(self._shapes[shape])
        pt = _parse_point(point)
        pts = np.asarray([pt], dtype=float)
        closest, dists, _ = trimesh.proximity.closest_point_naive(mesh, pts)
        dist = float(dists[0])
        if dist <= 1e-12 or float(_winding_numbers(mesh.triangles, pts)[0]) > 0.5:
            return DistanceResult(0.0, pt, pt)
        foot = tuple(float(c) for c in closest[0])
        return DistanceResult(dist, pt, (foot[0], foot[1], foot[2]))

    def eval_face(
        self, shape: ShapeId, face: FaceId, u_norm: float = 0.5, v_norm: float = 0.5
    ) -> SurfaceEval:
        del shape, face, u_norm, v_norm
        raise KernelError(
            "UNSUPPORTED_OP",
            "eval_face",
            "Analytic surface evaluation is not supported by ManifoldKernel",
        )

    def eval_edge(
        self, shape: ShapeId, edge: EdgeId, t_norm: float = 0.5
    ) -> CurveEval:
        del shape, edge, t_norm
        raise KernelError(
            "UNSUPPORTED_OP",
            "eval_edge",
            "Analytic curve evaluation is not supported by ManifoldKernel",
        )

    def adjacent_faces(
        self, shape: ShapeId, face: FaceId
    ) -> list[EntityDescriptor]:
        del shape, face
        raise KernelError(
            "UNSUPPORTED_OP",
            "adjacent_faces",
            "B-Rep topology adjacency queries are not supported by ManifoldKernel",
        )

    def face_edges(self, shape: ShapeId, face: FaceId) -> list[EntityDescriptor]:
        del shape, face
        raise KernelError(
            "UNSUPPORTED_OP",
            "face_edges",
            "B-Rep topology adjacency queries are not supported by ManifoldKernel",
        )

    def edge_faces(self, shape: ShapeId, edge: EdgeId) -> list[EntityDescriptor]:
        del shape, edge
        raise KernelError(
            "UNSUPPORTED_OP",
            "edge_faces",
            "B-Rep topology adjacency queries are not supported by ManifoldKernel",
        )

    def tangent_edges(
        self, shape: ShapeId, edge: EdgeId, angle_tol_rad: float = 1e-2
    ) -> list[EntityDescriptor]:
        del shape, edge, angle_tol_rad
        raise KernelError(
            "UNSUPPORTED_OP",
            "tangent_edges",
            "B-Rep tangent-chain queries are not supported by ManifoldKernel",
        )

    def _blend(self, shape, edges, d1, d2, rounding, ref_face: FaceId | None = None):
        parents = {}
        body = self._labeled_mesh(shape, parents)
        if not edges or min(d1, d2) <= 0:
            raise ValueError("Expected edges and positive blend distances")
        for key in edges:
            owner, edge, a, b = self._edges[key]
            if (
                owner != shape
                or edge.geom_type != "line"
                or a.geom_type != "plane"
                or b.geom_type != "plane"
            ):
                raise ValueError(
                    "Select straight edges between planar faces of this shape"
                )
            if ref_face is not None:
                if ref_face == b.id:
                    a, b = b, a
                elif ref_face != a.id:
                    raise KernelError(
                        "INVALID_INPUT",
                        "chamfer",
                        f"Edge {key} does not lie on reference face {ref_face}",
                        entity_ids=[key, ref_face],
                    )
            u, v = map(np.asarray, (a.normal_or_axis, b.normal_or_axis))
            point = np.array(edge.centroid)
            # Global half-space trims are local only for supporting face planes.
            vertices = self._clusters(shape)[0].vertices
            if ((vertices - point) @ np.stack((u, v)).T).max() > 1e-7:
                raise ValueError("Cannot trim a reentrant edge")
            angle = math.acos(np.clip(u @ v, -1, 1))
            for face, direction, setback in ((a, v, d1), (b, u, d2)):
                indices, _, _ = self._region(shape, face.id)
                width = ((point - vertices[indices]) @ direction).max() / math.sin(
                    angle
                )
                required = setback * math.tan(angle / 2) if rounding else setback
                if required > width + 1e-8:
                    raise ValueError("Blend exceeds the adjacent face width")
            if rounding:
                center = point - _unit(u + v) * d1 / math.cos(angle / 2)
                for t in np.linspace(0, angle, 13)[1:-1]:
                    n = _unit(math.sin(angle - t) * u + math.sin(t) * v)
                    body = body.trim_by_plane(-n, float(-n @ center - d1))
            else:
                n = _unit(d1 * u + d2 * v)
                corner = point - d1 * _unit(v - u * (u @ v))
                body = body.trim_by_plane(-n, float(-n @ corner))
        return self._store(body, parents)

    @_operation
    def chamfer(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        d1: float,
        d2: float | None = None,
        *,
        ref_face: FaceId | None = None,
        allow_fallback: bool = True,
        allow_radius_fallback: bool = False,
    ) -> ShapeId:
        del allow_fallback, allow_radius_fallback
        return self._blend(
            shape, edges, d1, d1 if d2 is None else d2, False, ref_face=ref_face
        )

    @_operation
    def chamfer_angle(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        distance: float,
        angle_rad: float,
        ref_face: FaceId,
    ) -> ShapeId:
        del shape, edges, distance, angle_rad, ref_face
        raise KernelError(
            "UNSUPPORTED_OP",
            "chamfer_angle",
            "ManifoldKernel does not support distance-angle chamfers",
        )

    @_operation
    def fillet(
        self,
        shape: ShapeId,
        edges: Sequence[EdgeId],
        radius: float,
        *,
        fillet_shape: FilletShape = "rational",
        allow_fallback: bool = True,
        allow_radius_fallback: bool = False,
    ) -> ShapeId:
        del allow_fallback, allow_radius_fallback
        if fillet_shape != "rational":
            raise KernelError(
                "UNSUPPORTED_OP",
                "fillet",
                f"ManifoldKernel does not support fillet_shape={fillet_shape!r}",
            )
        return self._blend(shape, edges, radius, radius, True)

    @_operation
    def fillet_variable(
        self,
        shape: ShapeId,
        edge_radii: Sequence[tuple[EdgeId, Sequence[tuple[float, float]]]],
        *,
        fillet_shape: FilletShape = "rational",
    ) -> ShapeId:
        del shape, edge_radii, fillet_shape
        raise KernelError(
            "UNSUPPORTED_OP",
            "fillet_variable",
            "ManifoldKernel does not support variable-radius fillets",
        )

    def _region(self, shape, key):
        owner, indices, group, face = self._regions[key]
        if owner != shape:
            raise ValueError("Face belongs to a different shape")
        return indices, group, face

    @_operation
    def shell(
        self,
        shape: ShapeId,
        open_faces: Sequence[FaceId],
        thickness: float,
        *,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-5,
        allow_fallback: bool = True,
    ) -> ShapeId:
        del allow_fallback
        if join != "arc":
            raise KernelError(
                "UNSUPPORTED_OP",
                "shell",
                f"ManifoldKernel does not support shell join={join!r}",
            )
        del tolerance
        body = self._shapes[shape]
        distance = abs(thickness)
        if not distance:
            raise ValueError("Zero wall thickness")
        mesh, entities, _, _ = self._clusters(shape)
        openings = [self._region(shape, key) for key in open_faces]
        for _, _, face in openings:
            if face.geom_type != "plane":
                raise ValueError("Opening must be planar")
        faces = entities["face"]
        if all(
            f.geom_type == "plane"
            and ((mesh.vertices - f.centroid) @ f.normal_or_axis).max() < 1e-8
            for f in faces
        ):
            # Supporting planes give exact offsets even on rotated polyhedra.
            interior = body
            for face in faces:
                if face.id not in open_faces:
                    inward = -np.asarray(face.normal_or_axis)
                    interior = interior.trim_by_plane(
                        inward, inward @ face.centroid + distance
                    )
        else:
            # For concavities use erosion. Extend openings first so the cutter exits.
            extended = body
            for _, group, face in openings:
                normal = np.asarray(face.normal_or_axis)
                for tri in mesh.triangles[group]:
                    extended += Manifold.hull_points(
                        np.vstack([tri, tri + 2 * distance * normal])
                    )
            interior = extended.minkowski_difference(Manifold.sphere(distance, 16))
        if interior.is_empty() or interior.volume() <= 0:
            raise ValueError("Wall thickness leaves no interior")
        parents = {}
        return self._store(self._labeled_mesh(shape, parents) - interior, parents)

    @_operation
    def offset_3d(
        self,
        shape: ShapeId,
        distance: float,
        *,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-5,
        allow_fallback: bool = True,
    ) -> ShapeId:
        del shape, distance, join, tolerance, allow_fallback
        raise KernelError(
            "UNSUPPORTED_OP",
            "offset_3d",
            "ManifoldKernel does not support 3D solid offset",
        )

    @_operation
    def thicken(
        self,
        target: ShapeId | FaceId,
        thickness: float,
        *,
        symmetric: bool = False,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-4,
        allow_fallback: bool = True,
    ) -> ShapeId:
        del target, thickness, symmetric, join, tolerance, allow_fallback
        raise KernelError(
            "UNSUPPORTED_OP",
            "thicken",
            "ManifoldKernel does not support surface thickening",
        )

    @_operation
    def draft(
        self,
        shape: ShapeId,
        faces: Sequence[FaceId],
        pull_dir: Vec3,
        angle_rad: float,
        neutral_plane: Plane,
    ) -> ShapeId:
        mesh = self._clusters(shape)[0]
        points = np.array(mesh.vertices)
        pull = _unit(pull_dir)
        neutral = _unit(neutral_plane.normal)
        if not faces or abs(pull @ neutral) < 1e-9 or abs(angle_rad) >= math.pi / 2:
            raise ValueError("Invalid draft faces, angle or pull direction")
        heights = (mesh.vertices - neutral_plane.origin) @ neutral / (pull @ neutral)
        incident = defaultdict(list)
        for key in set(faces):
            indices, _, face = self._region(shape, key)
            if face.geom_type != "plane":
                raise ValueError("Draft requires planar side faces")
            n = np.array(face.normal_or_axis)
            outward = _unit(n - pull * (n @ pull))
            for index in indices:
                incident[index].append(outward)
        offsets = heights * math.tan(angle_rad)
        for index, normals in incident.items():
            # Intersect the offset planes while keeping the pull coordinate fixed.
            rhs = [offsets[index]] * len(normals) + [0.0]
            points[index] += np.linalg.lstsq([*normals, pull], rhs, rcond=None)[0]
        parents = {}
        return self._store(self._labeled_mesh(shape, parents, points), parents)

    @_operation
    def min_distance(self, a: ShapeId, b: ShapeId) -> DistanceResult:
        left, right = self._shapes[a], self._shapes[b]
        return _distance(left, right, left ^ right)

    @_operation
    def interference(
        self, parts: Mapping[str, ShapeId], clearance_tol: float = 0.0
    ) -> list[Interference]:
        if not (math.isfinite(clearance_tol) and clearance_tol >= 0):
            raise ValueError("Invalid clearance")
        boxes = {k: self.bounding_box(v) for k, v in parts.items()}
        results = []
        for (name, a), (other, b) in itertools.combinations(parts.items(), 2):
            box_a, box_b = boxes[name], boxes[other]
            if any(
                max(a_lo, b_lo) - min(a_hi, b_hi) > clearance_tol + 1e-9
                for a_lo, b_lo, a_hi, b_hi in zip(
                    box_a.min_pt, box_b.min_pt, box_a.max_pt, box_b.max_pt
                )
            ):
                continue
            left, right = self._shapes[a], self._shapes[b]
            overlap = left ^ right
            overlap_vol = max(0.0, float(overlap.volume()))
            distance = _distance(left, right, overlap).distance
            if overlap_vol > 1e-6 or (
                clearance_tol > 0.0 and distance < clearance_tol - 1e-9
            ):
                results.append(Interference(name, other, overlap_vol, distance))
        return results

    @_operation
    def export_step(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        colors: Mapping[str, tuple[float, float, float]] | None = None,
        groups: Mapping[str, str] | None = None,
        materials: Mapping[str, tuple[str, float]] | None = None,
        schema: StepSchema | None = None,
    ) -> None:
        del colors, groups, materials
        if schema not in (None, "AP214CD"):
            raise KernelError(
                "UNSUPPORTED_OP",
                "export_step",
                f"Manifold supports only AP214CD, requested {schema!r}",
            )
        if not parts:
            raise ValueError("No STEP parts")
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        writer = _StepWriter()
        for name, (key, matrix) in parts.items():
            writer.add(
                name, _mesh(self._shapes[key].transform(np.reshape(matrix, (4, 4))[:3]))
            )
        dest.write_text(writer.render(), encoding="utf8")

    @_operation
    def import_step(self, path: str) -> dict[str, ShapeId]:
        bodies = _read_step(Path(path).read_text(encoding="utf8"))
        return {name: self._store(body) for name, body in bodies.items()}

    def import_step_metadata(self, path: str) -> list[ImportedPartInfo]:
        raise KernelError(
            "UNSUPPORTED_OP",
            "import_step_metadata",
            "XCAF STEP metadata import is not supported by ManifoldKernel",
        )

    def export_iges(
        self, parts: Mapping[str, tuple[ShapeId, Mat4]], path: str
    ) -> None:
        raise KernelError(
            "UNSUPPORTED_OP",
            "export_iges",
            "IGES export is not supported by ManifoldKernel",
        )

    def import_iges(self, path: str) -> dict[str, ShapeId]:
        raise KernelError(
            "UNSUPPORTED_OP",
            "import_iges",
            "IGES import is not supported by ManifoldKernel",
        )

    def export_brep(self, shape: ShapeId | list[ShapeId], path: str) -> None:
        raise KernelError(
            "UNSUPPORTED_OP",
            "export_brep",
            "Native OCCT BREP export is not supported by ManifoldKernel",
        )

    def import_brep(self, path: str) -> ShapeId:
        raise KernelError(
            "UNSUPPORTED_OP",
            "import_brep",
            "Native OCCT BREP import is not supported by ManifoldKernel",
        )

    @_operation
    def export_stl(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        ascii_mode: bool = False,
        mesh_options: ExportMeshOptions | None = None,
    ) -> None:
        if mesh_options is not None:
            if isinstance(mesh_options, Mapping):
                for name in parts:
                    _validate_mesh_options(mesh_options[name])
            else:
                _validate_mesh_options(mesh_options)
        if not parts:
            raise ValueError("No STL parts")
        meshes = [
            _mesh(self._shapes[key].transform(np.reshape(matrix, (4, 4))[:3]))
            for key, matrix in parts.values()
        ]
        combined = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        combined.export(str(dest), file_type="stl_ascii" if ascii_mode else "stl")

    @_operation
    def import_stl(self, path: str) -> ShapeId:
        src = Path(path)
        if not src.is_file():
            raise ValueError(f"Missing STL file {path}")
        loaded = trimesh.load(str(src), file_type="stl", force="mesh")
        if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
            raise ValueError("STL file contains no triangles")
        return self._store(_body(loaded.vertices, loaded.faces))

    def export_gltf(
        self,
        parts: Mapping[str, tuple[ShapeId, Mat4]],
        path: str,
        *,
        colors: Mapping[str, tuple[float, float, float]] | None = None,
        groups: Mapping[str, str] | None = None,
        binary: bool = True,
        mesh_options: ExportMeshOptions | None = None,
    ) -> None:
        raise KernelError(
            "UNSUPPORTED_OP",
            "export_gltf",
            "XCAF glTF export is not supported by ManifoldKernel",
        )


def _parse_point(point: Vec3) -> Vec3:
    if len(point) != 3:
        raise ValueError("Expected a 3D point")
    coords: list[float] = []
    for c in point:
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c):
            raise ValueError("Point coordinates must be finite numbers")
        coords.append(float(c))
    return coords[0], coords[1], coords[2]


def _winding_numbers(triangles: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Exact generalized winding number (solid angle / 4pi) for watertight meshes."""
    out = np.empty(len(points), dtype=float)
    chunk = 64
    for start in range(0, len(points), chunk):
        pts = points[start : start + chunk]
        v0 = triangles[None, :, 0, :] - pts[:, None, :]
        v1 = triangles[None, :, 1, :] - pts[:, None, :]
        v2 = triangles[None, :, 2, :] - pts[:, None, :]
        la = np.linalg.norm(v0, axis=-1)
        lb = np.linalg.norm(v1, axis=-1)
        lc = np.linalg.norm(v2, axis=-1)
        num = np.einsum("ijk,ijk->ij", v0, np.cross(v1, v2))
        denom = (
            la * lb * lc
            + np.einsum("ijk,ijk->ij", v0, v1) * lc
            + np.einsum("ijk,ijk->ij", v1, v2) * la
            + np.einsum("ijk,ijk->ij", v2, v0) * lb
        )
        out[start : start + chunk] = (
            2.0 * np.arctan2(num, denom).sum(axis=-1) / (4.0 * math.pi)
        )
    return out


def _components(size, links):
    neighbors = [[] for _ in range(size)]
    for i, j in links:
        neighbors[i].append(j)
        neighbors[j].append(i)
    seen = set()
    groups = []
    for i in range(size):
        if i in seen:
            continue
        group = [i]
        seen.add(i)
        for v in group:
            for n in neighbors[v]:
                if n not in seen:
                    group.append(n)
                    seen.add(n)
        groups.append(group)
    return groups


def _ranges(groups):
    lengths = np.array(list(map(len, groups)), dtype=np.uint32)
    return np.column_stack((np.cumsum(lengths) - lengths, lengths)).astype(np.uint32)


def _canonical(axis):
    return axis if axis[np.argmax(abs(axis))] >= 0 else -axis


def _radius(points, rel_tol=1e-5):
    """Least-squares circumradius, rejecting noncircular / nonspherical samples."""
    delta = points - points.mean(axis=0)
    squared = (delta * delta).sum(axis=1)
    center = np.linalg.lstsq(2 * delta, squared - squared.mean(), rcond=None)[0]
    radii = np.linalg.norm(delta - center, axis=1)
    if np.ptp(radii) < max(1e-7, radii.mean() * rel_tol):
        return float(radii.mean())


def _surface(p, normals):
    if np.allclose(normals, normals[0], atol=1e-7):
        return "plane", normals[0], None
    _, s, axes = np.linalg.svd(normals - normals.mean(axis=0), full_matrices=False)
    if len(s) == 3 and s[-1] < 1e-6 and s[1] > 1e-6:
        axis = _canonical(axes[-1])
        if abs(axis @ normals[0]) > 1e-6:
            return "cone", axis, None
        # Boolean cuts add vertices along chords. Allow twice the 64-gon
        # sagitta to account for drift in the fitted center on partial arcs.
        radius = _radius(p @ axes[:2].T, rel_tol=2 * (1 - math.cos(math.pi / 64)))
        if radius:
            return "cylinder", axis, radius
    if len(p) > 4 and (radius := _radius(p)):
        return "sphere", (0.0, 0.0, 1.0), radius
    return "nurbs", normals[0], None


def _curve(p):
    _, s, axes = np.linalg.svd(p - p.mean(axis=0), full_matrices=False)
    if s[1] < 1e-7:
        return "line", _canonical(axes[0]), None
    if s[2] < 1e-7 and (radius := _radius(p)):
        return "circle", _canonical(axes[-1]), radius
    return "bspline", None, None


def _near_pairs(a, b, gap):
    """Stream primitive pairs whose bounding boxes can contain closest points."""
    lo, hi = b.min(axis=1), b.max(axis=1)
    lower, upper = a.min(axis=1) - gap, a.max(axis=1) + gap
    for start in range(0, len(a), 64):
        mask = np.ones((min(64, len(a) - start), len(b)), bool)
        for axis in range(3):
            mask &= lower[start : start + 64, None, axis] <= hi[:, axis]
            mask &= upper[start : start + 64, None, axis] >= lo[:, axis]
        i, j = np.nonzero(mask)
        if len(i):
            yield a[start + i], b[j]


def _distance(left, right, overlap):
    if not overlap.is_empty() and overlap.volume() > 0:
        witness = tuple(overlap.to_mesh64().vert_properties[0, :3])
        return DistanceResult(0.0, witness, witness)
    a, b = _mesh(left), _mesh(right)
    bound = np.linalg.norm(a.vertices[0] - b.vertices[0]) + 1
    gap = left.min_gap(right, float(bound))
    tolerance = 1e-9 * max(1.0, gap)
    best = DistanceResult(math.inf, (), ())

    def consider(p, q):
        nonlocal best
        distances = np.linalg.norm(p - q, axis=1)
        i = np.argmin(distances)
        if distances[i] < best.distance:
            d = float(distances[i])
            best = DistanceResult(0.0 if d < 1e-12 else d, tuple(p[i]), tuple(q[i]))
        return best.distance <= gap + tolerance

    # For disjoint polyhedra the minimizer is vertex/face or interior edge/edge.
    for source, target in [(a, b), (b, a)]:
        for vertices, triangles in _near_pairs(
            source.vertices[:, None, :], target.triangles, gap + tolerance
        ):
            p = vertices[:, 0]
            q = trimesh.triangles.closest_point(triangles, p)
            if source is b:
                p, q = q, p
            if consider(p, q):
                return best
    for first, second in _near_pairs(
        a.vertices[a.edges_unique], b.vertices[b.edges_unique], gap + tolerance
    ):
        p, q = first[:, 0], second[:, 0]
        u, v = first[:, 1] - p, second[:, 1] - q
        cross = np.cross(u, v)
        denom = (cross * cross).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (np.cross(q - p, v) * cross).sum(axis=1) / denom
            t = (np.cross(q - p, u) * cross).sum(axis=1) / denom
        keep = (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
        if keep.any() and consider(
            p[keep] + s[keep, None] * u[keep], q[keep] + t[keep, None] * v[keep]
        ):
            return best
    return best


def _numbers(values):
    return "(" + ",".join(repr(float(x)).upper() for x in values) + ")"


class _StepWriter:
    """AP214 in millimetres with placements baked into each named faceted body."""

    def __init__(self):
        self.records = []
        self.app = self.emit("APPLICATION_CONTEXT('automotive design')")
        self.emit(
            f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,{self.app})"
        )
        length = self.emit("(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))")
        angle = self.emit("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
        solid = self.emit("(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT())")
        self.context = self.emit(
            f"(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT(({length},{angle},{solid})) REPRESENTATION_CONTEXT('','3D'))"
        )
        self.product_context = self.emit(f"PRODUCT_CONTEXT('',{self.app},'mechanical')")
        self.definition_context = self.emit(
            f"PRODUCT_DEFINITION_CONTEXT('part definition',{self.app},'design')"
        )

    def emit(self, record):
        ref = f"#{len(self.records) + 1}"
        self.records.append(f"{ref}={record};")
        return ref

    def add(self, name, mesh):
        label = "'" + name.replace("'", "''") + "'"
        points = [
            self.emit(f"CARTESIAN_POINT('',{_numbers(v)})") for v in mesh.vertices
        ]
        faces = []
        for tri, normal in zip(mesh.faces, mesh.face_normals):
            refs = ",".join(points[i] for i in tri)
            loop = self.emit(f"POLY_LOOP('',({refs}))")
            bound = self.emit(f"FACE_OUTER_BOUND('',{loop},.T.)")
            x = _unit(mesh.vertices[tri[1]] - mesh.vertices[tri[0]])
            axis = self.emit(f"DIRECTION('',{_numbers(normal)})")
            ref = self.emit(f"DIRECTION('',{_numbers(x)})")
            placement = self.emit(
                f"AXIS2_PLACEMENT_3D('',{points[tri[0]]},{axis},{ref})"
            )
            plane = self.emit(f"PLANE('',{placement})")
            faces.append(self.emit(f"FACE_SURFACE('',({bound}),{plane},.T.)"))
        shell = self.emit(f"CLOSED_SHELL('',({','.join(faces)}))")
        brep = self.emit(f"FACETED_BREP({label},{shell})")
        rep = self.emit(
            f"FACETED_BREP_SHAPE_REPRESENTATION({label},({brep}),{self.context})"
        )
        product = self.emit(f"PRODUCT({label},{label},'',({self.product_context}))")
        formation = self.emit(f"PRODUCT_DEFINITION_FORMATION('','',{product})")
        definition = self.emit(
            f"PRODUCT_DEFINITION('design','',{formation},{self.definition_context})"
        )
        shape = self.emit(f"PRODUCT_DEFINITION_SHAPE('','',{definition})")
        self.emit(f"SHAPE_DEFINITION_REPRESENTATION({shape},{rep})")

    def render(self):
        header = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Faceted B-Rep'),'2;1');
FILE_NAME('parts.step','2000-01-01T00:00:00',('Astra'),('Astra'),'manifold3d','Astra','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
"""
        return header + "\n".join(self.records) + "\nENDSEC;\nEND-ISO-10303-21;\n"


def _read_step(text):
    # Parse only the faceted subset. Follow references, independent of record order.
    records = {}
    pattern = r"#(\d+)\s*=\s*(\w+)\s*\(((?:'[^']*'|[^';])*)\)\s*;"
    for match in re.finditer(pattern, text):
        key, kind, args = match.groups()
        records[key] = kind, args

    def refs(key, *expected):
        kind, args = records[key]
        if kind not in expected:
            raise ValueError(f"Expected {expected}, got {kind}")
        return re.findall(r"#(\d+)", args)

    bodies = {}
    for kind, args in records.values():
        if kind != "FACETED_BREP":
            continue
        match = re.fullmatch(r"\s*'((?:''|[^'])*)'\s*,\s*#(\d+)\s*", args)
        if not match:
            raise ValueError("Malformed FACETED_BREP")
        name, shell = match.groups()
        name = name.replace("''", "'") or f"part_{len(bodies) + 1}"
        if name in bodies:
            raise ValueError(f"Duplicate body {name}")
        points, triangles = {}, []
        for face in refs(shell, "CLOSED_SHELL"):
            bound = refs(face, "FACE", "FACE_SURFACE")[0]
            (loop,) = refs(bound, "FACE_OUTER_BOUND")
            ids = []
            polygon = refs(loop, "POLY_LOOP")
            if records[bound][1].rstrip().endswith(".F."):
                polygon.reverse()
            for point in polygon:
                if point not in points:
                    entity, params = records[point]
                    if entity != "CARTESIAN_POINT":
                        raise ValueError("Expected CARTESIAN_POINT")
                    values = params.split("(")[-1].rstrip(" )").split(",")
                    x, y, z = map(float, values)
                    points[point] = len(points), (x, y, z)
                ids.append(points[point][0])
            if len(ids) < 3:
                raise ValueError("Degenerate POLY_LOOP")
            if len(ids) == 3:
                triangles.append(ids)
            else:
                # Triangulate in the loop's oriented plane, including concave faces.
                coords = np.array([points[p][1] for p in polygon])
                coords -= coords[0]
                normal = _unit(
                    np.cross(coords, np.roll(coords, -1, axis=0)).sum(axis=0)
                )
                x = _unit(coords[1])
                contour = coords @ np.column_stack((x, np.cross(normal, x)))
                triangles.extend(np.asarray(ids)[m.triangulate([contour])])
        bodies[name] = _body([v for _, v in points.values()], triangles)
    if not bodies:
        raise ValueError("No FACETED_BREP bodies found")
    return bodies
