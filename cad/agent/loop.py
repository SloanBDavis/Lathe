"""Closed autonomous edit -> build -> verify -> visual critic -> fix loop."""

from __future__ import annotations

import difflib
import json
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cad.agent.llm import (
    LLMClient,
    VisualCritique,
    apply_unified_diff,
    encode_image_content_part,
    extract_code_update,
    is_unified_diff,
)
from cad.agent.tools import CadToolset
from cad.runtime.models import BuildReport, SelectionContext

_DSL_CHEAT_SHEET = """\
# cad.dsl Quick Reference (millimeters, Z-up)
- Import DSL symbols from `cad.dsl`. Define `build(p: PARAMS) -> Part | Assembly` or set `RESULT`.
  Axis constants include `X`, `Y`, `Z`, `NEG_X`, `NEG_Y`, and `NEG_Z`.
  ```python
  class PARAMS(Params):
      width = Param(40.0, min=20.0, max=80.0, unit="mm")
      state = Param("open", choices=("open", "fist"))
  ```
- Primitives & sketches:
  - `Part.box(dx, dy, dz, plane=Plane.xy(), centered=(False, False, False))`,
    `Part.cylinder(radius, height, plane=Plane.xy(), centered_z=False)`,
    `Part.cone(r1, r2, height)`, `Part.sphere(radius, center=(0,0,0))`,
    `Part.torus(major_radius, minor_radius)`, `Part.wedge(dx, dy, dz, xmin, zmin, xmax, zmax)`.
  - `Sketch(plane)` profiles: `rect(width, height)`, `rounded_rect(width, height, corner_radius)`,
    `regular_polygon(sides, radius)`, `polygon(points)`, `circle(radius)`, `ellipse(major_radius, minor_radius)`,
    `bezier(control_points)`, `spline(points)`, `slot(length, width)` (overall length).
    Use `move_to(x, y).line_to(x, y).arc_to(mid_xy, end_xy).close()` for custom loops.
  - Add inner loops with `hole(inner_sketch)`, `polygon_hole(points)`, `circle_hole(radius, center)`,
    or `slot_hole(length, width, center)`. Use `mirror(axis="x", offset=0.0)`,
    `offset(distance)` for a single closed loop, or `Sketch.from_dxf(path, layer=..., plane=...)`.
- 3D curves & solid construction:
  - `Wire3D().move_to(x, y, z).line_to(x, y, z).arc_to(mid, end)`,
    `Wire3D().circle(radius, plane)`, `ellipse(major_radius, minor_radius, plane)`,
    `spline(points)`, `bezier(control_points)`, `Wire3D.helix(pitch, height, radius, plane=..., left_handed=...)`.
  - `Part.extrude(sketch, distance, symmetric=False, draft_angle_deg=0.0)`,
    `Part.revolve(sketch, axis_origin, axis_dir, angle_deg=360.0)`.
  - `Part.sweep(profile_or_profiles, path, mode="corrected_frenet", binormal=..., aux_spine=...,
    scale_law=..., transition="transformed")`. Modes also include `frenet`, `fixed`, `fixed_binormal`.
  - `Part.loft(profiles, ruled=False, guides=..., continuity="c2", start_vertex=..., end_vertex=...)`.
- Mechanical features:
  - `Part.hole(diameter, depth=None, plane=..., center=...)` drills along the negative plane normal.
    On a part use `counterbore_hole(diameter, cbore_diameter, cbore_depth)`,
    `countersink_hole(diameter, csink_diameter, csink_angle_deg=90.0)`,
    `metric_clearance_hole("M6", fit="normal", head="none")`, or `metric_tapped_hole("M6")` for the tap drill.
  - `Part.thread("M6", length, internal=False, left_handed=False)` models an ISO 68-1 thread.
    `part.rib(sketch, thickness, symmetric=True)` fuses an extruded rib to the part.
  - `part.pattern_grid(nx, ny, dx, dy)`, `pattern_linear(count, spacing)` (spacing is a 3D vector),
    `pattern_circular(count, axis_origin, axis_dir, total_angle_deg=360.0)` return lists of parts.
- Dress-up, booleans & repair:
  - `part.fillet(edges, radius, fillet_shape="rational", allow_radius_fallback=False)`,
    `fillet_variable(edges, r_start, r_end)` or pass `(fraction, radius)` stations as `r_start`.
    `chamfer(edges, d1, d2=None, ref_face=...)`, `chamfer_angle(edges, distance, angle_deg, ref_face)`.
  - `shell(open_faces, thickness, join="arc", tolerance=1e-5)`,
    `offset_3d(distance, join=..., tolerance=...)`, `thicken(thickness, symmetric=False)`,
    `draft(faces, pull_dir, angle_deg, neutral_plane)`.
  - `a.union(b)` (`a | b`), `a.cut(b)` (`a - b`), `a.intersect(b)` (`a & b`).
    The methods accept `fuzzy_tol`, `glue`, `simplify`, and `allow_fallback`.
    `part.split(*tools, fuzzy_tol=...)` returns parts, and `section(tool)` returns section curves and measurements.
    `imprint(wire, direction=...)`, `Part.wrap_cylinder(sketch, radius, depth=...)`,
    `part.emboss_cylinder(sketch, radius, depth, deboss=...)`, `heal(tolerance=...)`, `defeature(faces)`.
  - `part.translate(dx, dy, dz)`, `rotate(axis, angle_deg, origin=...)`, `mirror(plane)`.
  - The runtime records automatic recovery in `BuildReport.fallbacks`. Use the reported
    `max_feasible_radius` from a failed fillet to revise the radius or edge selection.
- Freeform surfaces:
  - `Surface.bspline(poles, u_degree=..., v_degree=..., weights=...)`,
    `Surface.interpolate(points)` and `Surface.bezier(poles, weights=...)` use grids of 3D points.
  - `Surface.coons(boundaries)`, `Surface.filling(boundaries, continuity=..., support_faces=...)`,
    `Surface.planar(sketch, holes=...)`, `Surface.ruled(wire_a, wire_b)`,
    `Surface.extrude(wire, direction, distance)`, `Surface.revolve(wire, axis_origin, axis_dir, angle_deg=...)`.
  - `Surface.sew(surfaces, tolerance=...)` makes a shell. Use `Surface.sew_to_solid(surfaces)`
    for closed shells or `surface.thicken(thickness, symmetric=...)` for a solid.
- Geometry & persistent selectors:
  - Select by geometry or feature identity across rebuilds. `FaceSelector` methods include
    `top()`, `bottom()`, `left()`, `right()`, `front()`, `back()`, `largest()`, `smallest()`,
    `planar()`, `cylindrical()`, and `normal_to(Z)`. Edge selectors include
    `parallel_to(Z)`, `perpendicular_to(Z)`, `circular()`, `linear()`, `radius(r)`, and `near(point)`.
  - Record provenance with `with feature("name", tags=("machined",)):`, `with tag("name"):`, or `part = part.tag("name")`.
    Filter with `part.faces(feature=..., tag=...)`, `part.edges(feature=..., tag=...)`,
    `.from_feature(name)`, `.tagged(name)`, and `part.edges().between_features(feature_a, feature_b)`.
  - `part.principal_inertia()`, `classify_point(point)`, `classify_points(points)`, `contains_point(point)`,
    `closest_point(point)`, `eval_face(face, u_norm=0.5, v_norm=0.5)`, `eval_edge(edge, t_norm=0.5)`.
    `adjacent_faces(face)`, `edges_of_face(face)`, `faces_of_edge(edge)`, `tangent_edges(edge, angle_tol_deg=1.0)`,
    and `EdgeSelector.tangent_chain` let you select connected geometry.
- Assemblies, poses & verification:
  - `Assembly().add("name", part, color=(r,g,b), group="frame").add_instance("inst", part, translate=(x,y,z), rotate=(Z, 90))`.
    Add a `Joint` with `add_joint`, or use `add_fixed_joint`, `add_revolute_joint`, `add_prismatic_joint`,
    `add_cylindrical_joint`, or `add_ball_joint` with a joint name, parent and child.
  - `assembly.define_pose(name, values)`, `solve_pose(name_or_values)`,
    `verify_poses(poses, min_clearance=..., exclude_adjacent=...)`, `expect_poses_valid(assembly, poses)`.
  - Assert design intent with `expect_volume`, `expect_bbox`, `expect_clearance`,
    `expect_min_clearance`, `expect_no_interference`, and `expect_custom`.
- Materials & BOM:
  - `Material` presets: `AL_6061`, `AL_7075`, `STEEL_304`, `STEEL_4140`, `TI_6AL4V`,
    `BRASS_C360`, `COPPER_C110`, `TPU_95A`, `PLA`, `PETG`, `ABS`, `DELRIN_POM`, `NYLON_PA12`, `CARBON_CF`.
  - `Part.with_material(material)`, `Part.mass_g()`, `Assembly.mass_properties()` (parallel-axis inertia), `Assembly.bom()`.
- Drawings & interop:
  - On a part or assembly: `project_hlr(view, include_hidden=..., section_plane=...)`,
    `export_svg(path, view="3view")`, `export_dxf(path, view="top")`.
  - Parts and assemblies offer `export_step(path, schema="AP242DIS")`, `export_iges(path)`, and `export_stl(path)`.
    Use `Part.export_brep(path)` and `Assembly.export_gltf(path, binary=...)`.
    Set per-part tessellation with `Part.with_mesh_quality(...)`.
  - `Part.import_step(path)` and `Part.import_iges(path)` return named parts.
    `Part.import_brep(path)` and `Part.import_stl(path)` return a single part.
"""

_SYSTEM_PROMPT = (
    "You are an expert mechanical CAD engineer writing parametric Python models "
    "using `cad.dsl`. Always return a complete, self-contained `model.py` inside "
    "a ```python ... ``` fenced code block (or a valid unified diff inside ```diff ... ```). "
    "Ensure geometry is a valid closed manifold across the full PARAMS sweep range. "
    "When reference images are attached, use the labeled dimensions and reconcile "
    "orthographic views. State assumptions about dimensions the drawing leaves unspecified.\n\n"
    + _DSL_CHEAT_SHEET
)


@dataclass
class AgentLoopConfig:
    """Configuration for bounded autonomous edit-verify-fix iterations."""

    max_iterations: int = 5
    run_sweep: bool = True
    enable_visual_critic: bool = True
    git_guard: bool = True
    kernel: str = "occt"
    rubric: list[dict[str, Any]] | None = None


@dataclass
class IterationRecord:
    """Per-iteration telemetry and verification outcomes."""

    iteration: int
    stage_reached: int
    ok: bool
    errors: list[str]
    visual_critique: VisualCritique | None
    prompt_tokens: int
    completion_tokens: int
    elapsed_ms: float


@dataclass
class AgentRunResult:
    """Final outcome of an autonomous agent loop execution."""

    ok: bool
    iterations: list[IterationRecord]
    final_report: BuildReport | None
    rolled_back: bool
    total_tokens: int
    elapsed_ms: float
    summary: str


class GitGuard:
    """Checkpoint/rollback guard and diff stats helper for model.py edits."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace).resolve()
        self.is_git_repo = self._detect_git_repo()
        self.last_git_status: str | None = None

    def _detect_git_repo(self) -> bool:
        try:
            proc = subprocess.run(
                ["git", "-C", str(self.workspace), "rev-parse", "--is-inside-work-tree"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            return proc.returncode == 0 and proc.stdout.strip() == "true"
        except (OSError, subprocess.TimeoutExpired):
            return False

    def snapshot(self, file_path: Path) -> str | None:
        """Read and return original file contents (None if file does not exist)."""
        path = Path(file_path)
        if self.is_git_repo:
            try:
                proc = subprocess.run(
                    ["git", "-C", str(self.workspace), "status", "--porcelain", "--", str(path)],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5,
                )
                if proc.returncode == 0:
                    self.last_git_status = proc.stdout.strip()
            except (OSError, subprocess.TimeoutExpired):
                self.last_git_status = None

        if not path.is_file():
            return None
        with path.open("r", encoding="utf-8", newline="") as handle:
            return handle.read()

    def rollback(self, file_path: Path, original_content: str | None) -> None:
        """Restore *file_path* to its snapshotted state (or delete if newly created)."""
        path = Path(file_path)
        if original_content is None:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(original_content)

    @staticmethod
    def diff_stats(original: str, updated: str) -> dict[str, int]:
        """Compute added and removed line counts via difflib.unified_diff."""
        diff = difflib.unified_diff(
            original.splitlines(),
            updated.splitlines(),
            fromfile="original",
            tofile="updated",
            lineterm="",
        )
        added = 0
        removed = 0
        for line in diff:
            if line.startswith(("+++", "---")):
                continue
            if line.startswith("+"):
                added += 1
            elif line.startswith("-"):
                removed += 1
        return {"added": added, "removed": removed}


def _format_selection_context(selection: SelectionContext | None) -> str:
    if selection is None:
        return ""
    lines = [
        "## Human Selection Context",
        f"- body: {selection.body}",
        f"- kind: {selection.kind}",
        f"- entity_id: {selection.entity_id}",
        f"- geom_type: {selection.geom_type}",
        f"- face_signature: {selection.face_signature}",
        f"- area_or_length: {selection.area_or_length:.4g}",
        f"- centroid: {selection.centroid}",
        f"- hit_point: {selection.hit_point}",
    ]
    if selection.normal_or_axis is not None:
        lines.append(f"- normal_or_axis: {selection.normal_or_axis}")
    if selection.radius is not None:
        lines.append(f"- radius: {selection.radius:.4g}")
    if selection.provenance:
        lines.append(f"- provenance: {selection.provenance}")
    return "\n".join(lines)


def _format_initial_prompt(
    brief: str,
    current_source: str | None,
    selection: SelectionContext | None,
    rubric: list[dict[str, Any]] | None,
) -> str:
    sections = [f"## Engineering Brief\n{brief.strip()}"]
    sel_block = _format_selection_context(selection)
    if sel_block:
        sections.append(sel_block)
    if rubric:
        sections.append(f"## Visual Rubric\n{json.dumps(rubric, indent=2)}")
    if current_source is not None:
        sections.append(
            f"## Current model.py\n```python\n{current_source.rstrip()}\n```"
        )
    else:
        sections.append("## Current model.py\n(No existing model.py — create it from scratch.)")
    sections.append(
        "Return the updated `model.py` inside a ```python ... ``` block."
    )
    return "\n\n".join(sections)


def _reference_image_part(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".svg":
        if not path.is_file():
            raise FileNotFoundError(f"SVG reference file not found: {path}")
        return {"type": "text", "text": f"SVG reference file (path only): {path}"}
    return encode_image_content_part(path)


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _format_numeric_delta(actual: Any, expected: Any) -> str:
    if _is_number(actual) and _is_number(expected):
        delta = float(actual) - float(expected)
        if expected:
            pct = (delta / float(expected)) * 100.0
            return f"actual={actual:.6g}, expected={expected:.6g}, delta={delta:+.6g} ({pct:+.2f}%)"
        return f"actual={actual:.6g}, expected={expected:.6g}, delta={delta:+.6g}"
    if (
        isinstance(actual, (list, tuple))
        and isinstance(expected, (list, tuple))
        and len(actual) == len(expected)
        and all(_is_number(a) and _is_number(b) for a, b in zip(actual, expected))
    ):
        deltas = [round(float(a) - float(b), 6) for a, b in zip(actual, expected)]
        return f"actual={list(actual)}, expected={list(expected)}, delta={deltas}"
    return f"actual={actual!r}, expected={expected!r}"


def _format_build_diagnostics(report: BuildReport) -> tuple[str, list[str]]:
    """Build both a detailed prompt feedback block and concise error strings."""
    lines = [
        f"## Verification Failed (Stage {report.stage_reached})",
        f"Kernel: {report.kernel} | Build time: {report.build_time_ms:.1f} ms",
    ]
    error_list: list[str] = []

    if report.errors:
        lines.append("### Errors")
        for err in report.errors:
            loc = f" line {err.line}" if err.line is not None else ""
            op = f" op={err.op}" if err.op else ""
            summary = f"[Stage {err.stage} {err.code}{op}{loc}] {err.message}"
            error_list.append(summary)
            lines.append(f"- {summary}")
            if err.traceback and err.stage == 0:
                tb_lines = err.traceback.strip().splitlines()[-20:]
                lines.append("```text\n" + "\n".join(tb_lines) + "\n```")

    if report.fallbacks:
        lines.append("### Logged Kernel Fallbacks")
        lines.extend(f"- {fallback.model_dump_json()}" for fallback in report.fallbacks)

    invalid_bodies = [
        b for b in report.bodies if not b.valid or not b.is_closed_manifold or b.solid_count < 1
    ]
    if invalid_bodies:
        lines.append("### Stage 1 Topology / Validity Issues")
        for b in invalid_bodies:
            msg = (
                f"Body {b.name!r}: valid={b.valid}, closed_manifold={b.is_closed_manifold}, "
                f"solid_count={b.solid_count}, issues={b.issues}"
            )
            lines.append(f"- {msg}")
            if msg not in error_list:
                error_list.append(msg)

    failed_assertions = [a for a in report.assertions if not a.passed]
    if failed_assertions:
        lines.append("### Stage 2 Assertion Deltas")
        for a in failed_assertions:
            delta_str = _format_numeric_delta(a.actual, a.expected)
            msg = f"{a.name}: {a.message} ({delta_str})"
            lines.append(f"- {msg}")
            if msg not in error_list:
                error_list.append(msg)

    if report.interferences:
        lines.append("### Stage 2 Assembly Interferences")
        for inter in report.interferences:
            msg = (
                f"Interference {inter.part_a} <-> {inter.part_b}: "
                f"overlap_volume={inter.overlap_volume:.6g} mm^3, "
                f"min_distance={inter.min_distance:.6g} mm"
            )
            lines.append(f"- {msg}")

    if report.sweep is not None and report.sweep.ran and not report.sweep.passed:
        lines.append("### Stage 2 Parametric Sweep Failures")
        for sample in report.sweep.samples:
            if not sample.ok:
                msg = (
                    f"Sweep sample {sample.label!r} params={sample.params}: "
                    f"{sample.error or 'failed'}"
                )
                lines.append(f"- {msg}")
                if msg not in error_list:
                    error_list.append(msg)

    if report.bodies:
        lines.append("### Current Body Measurements")
        for b in report.bodies:
            size = tuple(
                round(hi - lo, 4) for lo, hi in zip(b.bbox.min_pt, b.bbox.max_pt)
            )
            lines.append(
                f"- {b.name}: volume={b.volume:.4f} mm^3, bbox_size={size} mm, "
                f"faces={b.face_count}, edges={b.edge_count}"
            )

    lines.append(
        "Fix all issues above and return the corrected `model.py` in a ```python ... ``` block."
    )
    if not error_list:
        error_list.append(f"Build failed at stage {report.stage_reached}")
    return "\n".join(lines), error_list


def _summarize_report_for_critic(report: BuildReport) -> dict[str, Any]:
    return {
        "ok": report.ok,
        "stage_reached": report.stage_reached,
        "kernel": report.kernel,
        "params_values": report.params_values,
        "bodies": [
            {
                "name": b.name,
                "valid": b.valid,
                "is_closed_manifold": b.is_closed_manifold,
                "solid_count": b.solid_count,
                "volume": b.volume,
                "surface_area": b.surface_area,
                "bbox": b.bbox.model_dump(),
                "face_count": b.face_count,
                "edge_count": b.edge_count,
                "hole_count": len(b.hole_summary),
            }
            for b in report.bodies
        ],
        "interferences": [i.model_dump() for i in report.interferences],
        "assertions": [a.model_dump() for a in report.assertions],
        "sweep": report.sweep.model_dump() if report.sweep else None,
        "errors": [e.model_dump() for e in report.errors],
        "fallbacks": [fallback.model_dump() for fallback in report.fallbacks],
    }


def _validate_custom_view_output_path(
    workspace: Path,
    tool_path: str,
    output_path: Any,
    iteration: int,
) -> str:
    """Restrict suggested custom view destinations to safe PNGs inside .cad-cache/."""
    if output_path is None:
        candidate_str = f".cad-cache/custom_view_iter_{iteration}.png"
    elif isinstance(output_path, str):
        candidate_str = output_path
    else:
        raise ValueError(
            "Unsafe custom view output_path: expected string, "
            f"got {type(output_path).__name__}"
        )

    if (
        not candidate_str
        or candidate_str != candidate_str.strip()
        or "\x00" in candidate_str
        or candidate_str.startswith(("/", "\\"))
        or candidate_str.endswith(("/", "\\"))
        or "\\" in candidate_str
    ):
        raise ValueError(f"Unsafe custom view output_path: {candidate_str!r}")

    raw_path = Path(candidate_str)
    if raw_path.is_absolute() or raw_path.anchor:
        raise ValueError(
            f"Absolute custom view output_path is not allowed: {candidate_str!r}"
        )
    if ".." in raw_path.parts:
        raise ValueError(
            f"Path traversal in custom view output_path is not allowed: {candidate_str!r}"
        )
    if len(raw_path.parts) < 2 or raw_path.parts[0] != ".cad-cache":
        raise ValueError(
            f"Custom view output_path must be inside '.cad-cache/': {candidate_str!r}"
        )
    if raw_path.suffix.lower() != ".png":
        raise ValueError(
            f"Custom view output_path must be a .png file: {candidate_str!r}"
        )

    ws_root = Path(workspace).resolve()
    cache_dir = ws_root / ".cad-cache"
    if cache_dir.is_symlink():
        raise ValueError(
            "Refusing custom view output_path: '.cad-cache' is a symlink"
        )

    candidate_abs = ws_root / raw_path
    try:
        resolved_dest = candidate_abs.resolve()
    except RuntimeError as exc:
        raise ValueError(
            f"Cannot resolve custom view output_path {candidate_str!r}: {exc}"
        ) from exc

    if not resolved_dest.is_relative_to(cache_dir) or resolved_dest == cache_dir:
        raise ValueError(
            f"Custom view output_path resolves outside '.cad-cache/': {candidate_str!r}"
        )
    if resolved_dest.suffix.lower() != ".png":
        raise ValueError(
            f"Resolved custom view output_path must be a .png file: {candidate_str!r}"
        )
    if resolved_dest.is_dir():
        raise ValueError(
            f"Custom view output_path points to a directory: {candidate_str!r}"
        )

    if tool_path:
        model_raw = Path(tool_path)
        model_abs = model_raw if model_raw.is_absolute() else (ws_root / model_raw)
        model_resolved = model_abs.resolve()
        if resolved_dest == model_resolved or candidate_abs == model_abs:
            raise ValueError(
                f"Custom view output_path collides with model path: {candidate_str!r}"
            )
        try:
            same_as_model = resolved_dest.samefile(model_resolved)
        except FileNotFoundError:
            same_as_model = False
        except OSError as exc:
            raise ValueError(
                f"Cannot verify file identity for custom view output_path "
                f"{candidate_str!r}: {exc}"
            ) from exc
        if same_as_model:
            raise ValueError(
                "Custom view output_path shares file identity with model path: "
                f"{candidate_str!r}"
            )

    return resolved_dest.relative_to(ws_root).as_posix()


def _invoke_suggested_custom_view(
    toolset: CadToolset,
    tool_path: str,
    suggestion: dict[str, Any],
    iteration: int,
) -> dict[str, Any] | None:
    """Call toolset.render_custom_view using either flat camera or structured payload."""
    safe_output_path = _validate_custom_view_output_path(
        toolset.workspace,
        tool_path,
        suggestion.get("output_path"),
        iteration,
    )
    if "camera" in suggestion and isinstance(suggestion["camera"], dict):
        camera = suggestion["camera"]
    else:
        camera_keys = {"position", "target", "up", "preset", "zoom"}
        camera = {k: v for k, v in suggestion.items() if k in camera_keys}
        if not camera:
            camera = {"preset": "iso"}

    return toolset.render_custom_view(
        camera=camera,
        section_plane=suggestion.get("section_plane"),
        highlight_entities=suggestion.get("highlight_entities"),
        bodies=suggestion.get("bodies"),
        path=tool_path,
        output_path=safe_output_path,
    )


class AgentLoop:
    """Autonomous edit-verify-fix loop implementing PromptRunner."""

    def __init__(
        self,
        toolset: CadToolset,
        llm: LLMClient,
        config: AgentLoopConfig | None = None,
    ) -> None:
        self.toolset = toolset
        self.llm = llm
        self.config = config or AgentLoopConfig()
        self.git_guard = GitGuard(toolset.workspace)

    def _resolve_model_path(self, model_path: Path) -> tuple[Path, str]:
        path = Path(model_path)
        if not path.is_absolute():
            path = (self.toolset.workspace / path).resolve()
        else:
            path = path.resolve()
        try:
            rel = str(path.relative_to(self.toolset.workspace))
        except ValueError:
            rel = str(path)
        return path, rel

    def _resolve_selection(
        self, selection: SelectionContext | None
    ) -> SelectionContext | None:
        if selection is not None:
            return selection
        stored = self.toolset.get_human_selection()
        if stored.get("has_selection") and stored.get("selection"):
            return SelectionContext.model_validate(stored["selection"])
        return None

    def run(
        self,
        model_path: Path,
        brief: str,
        selection: SelectionContext | None = None,
        *,
        kernel: str | None = None,
        reference_images: Sequence[Path | str] | None = None,
    ) -> AgentRunResult:
        run_start = time.monotonic()
        target_path, tool_path = self._resolve_model_path(model_path)
        active_kernel = kernel or self.config.kernel
        active_selection = self._resolve_selection(selection)

        original_content = self.git_guard.snapshot(target_path)
        current_source = original_content

        initial_text = _format_initial_prompt(
            brief=brief,
            current_source=current_source,
            selection=active_selection,
            rubric=self.config.rubric,
        )
        content: str | list[dict[str, Any]] = initial_text
        if reference_images:
            content = [
                {"type": "text", "text": initial_text},
                *(_reference_image_part(Path(path)) for path in reference_images),
            ]
        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]

        iterations: list[IterationRecord] = []
        final_report: BuildReport | None = None
        total_tokens = 0
        max_iters = max(1, self.config.max_iterations)
        wrote_model = False
        succeeded = False
        rolled_back = False

        try:
            for iteration in range(1, max_iters + 1):
                iter_start = time.monotonic()
                response = self.llm.generate_model_edit(
                    system_prompt=_SYSTEM_PROMPT,
                    messages=list(messages),
                )
                prompt_tokens = response.prompt_tokens
                completion_tokens = response.completion_tokens
                total_tokens += prompt_tokens + completion_tokens
                messages.append({"role": "assistant", "content": response.content})

                candidate = (
                    response.code_update
                    if response.code_update is not None
                    else extract_code_update(response.content)
                )
                if candidate is None:
                    err_msg = "LLM response did not contain a Python code block or diff patch."
                    iterations.append(
                        IterationRecord(
                            iteration=iteration,
                            stage_reached=0,
                            ok=False,
                            errors=[err_msg],
                            visual_critique=None,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            elapsed_ms=(time.monotonic() - iter_start) * 1000.0,
                        )
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"{err_msg} Provide the full `model.py` inside a "
                                "```python ... ``` fenced code block."
                            ),
                        }
                    )
                    continue

                if is_unified_diff(candidate):
                    try:
                        new_source = apply_unified_diff(current_source or "", candidate)
                    except ValueError as exc:
                        err_msg = f"Failed to apply unified diff patch: {exc}"
                        iterations.append(
                            IterationRecord(
                                iteration=iteration,
                                stage_reached=0,
                                ok=False,
                                errors=[err_msg],
                                visual_critique=None,
                                prompt_tokens=prompt_tokens,
                                completion_tokens=completion_tokens,
                                elapsed_ms=(time.monotonic() - iter_start) * 1000.0,
                            )
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"{err_msg}\nReturn the full updated `model.py` "
                                    "inside a ```python ... ``` block."
                                ),
                            }
                        )
                        continue
                else:
                    new_source = candidate

                target_path.parent.mkdir(parents=True, exist_ok=True)
                wrote_model = True
                with target_path.open("w", encoding="utf-8", newline="") as handle:
                    handle.write(new_source)
                current_source = new_source

                raw_report = self.toolset.build_and_verify(
                    path=tool_path,
                    run_sweep=self.config.run_sweep,
                    kernel=active_kernel,
                )
                report = BuildReport.model_validate(raw_report)
                final_report = report

                # Short-circuit: never run visual critic when Stage 0, 1, or 2 fails.
                if not report.ok:
                    diagnostic_text, iter_errors = _format_build_diagnostics(report)
                    iterations.append(
                        IterationRecord(
                            iteration=iteration,
                            stage_reached=report.stage_reached,
                            ok=False,
                            errors=iter_errors,
                            visual_critique=None,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            elapsed_ms=(time.monotonic() - iter_start) * 1000.0,
                        )
                    )
                    messages.append({"role": "user", "content": diagnostic_text})
                    continue

                # Stages 0-2 passed; run Stage 3 visual critic if enabled.
                critique: VisualCritique | None = None
                if self.config.enable_visual_critic:
                    sheet_str = report.artifacts.get("contact_sheet", "")
                    critique = self.llm.critique_contact_sheet(
                        brief=brief,
                        image_path=Path(sheet_str),
                        report_summary=_summarize_report_for_critic(report),
                        rubric=self.config.rubric,
                    )
                    custom_view_info: dict[str, Any] | None = None
                    if critique.suggested_custom_view:
                        try:
                            custom_view_info = _invoke_suggested_custom_view(
                                self.toolset,
                                tool_path,
                                critique.suggested_custom_view,
                                iteration,
                            )
                        except (ValueError, RuntimeError, OSError) as exc:
                            custom_view_info = {"ok": False, "error": str(exc)}

                    if not critique.passed:
                        iter_errors = list(critique.defects) or [
                            critique.summary or "Visual critique rejected the render."
                        ]
                        iterations.append(
                            IterationRecord(
                                iteration=iteration,
                                stage_reached=3,
                                ok=False,
                                errors=iter_errors,
                                visual_critique=critique,
                                prompt_tokens=prompt_tokens,
                                completion_tokens=completion_tokens,
                                elapsed_ms=(time.monotonic() - iter_start) * 1000.0,
                            )
                        )
                        defect_lines = "\n".join(f"- {d}" for d in iter_errors)
                        extra_view = ""
                        if custom_view_info and custom_view_info.get("ok"):
                            extra_view = (
                                f"\nRendered requested custom view at: "
                                f"{custom_view_info['image_path']}"
                            )
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "## Stage 3 Visual Critique Failed\n"
                                    f"Summary: {critique.summary}\n"
                                    f"Defects:\n{defect_lines}{extra_view}\n\n"
                                    "Fix these visual defects and return the updated `model.py` "
                                    "in a ```python ... ``` block."
                                ),
                            }
                        )
                        continue

                iterations.append(
                    IterationRecord(
                        iteration=iteration,
                        stage_reached=3 if critique is not None else report.stage_reached,
                        ok=True,
                        errors=[],
                        visual_critique=critique,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        elapsed_ms=(time.monotonic() - iter_start) * 1000.0,
                    )
                )
                diff_note = ""
                if original_content is not None:
                    stats = self.git_guard.diff_stats(original_content, current_source)
                    diff_note = f" (+{stats['added']}/-{stats['removed']} lines)"
                result = AgentRunResult(
                    ok=True,
                    iterations=iterations,
                    final_report=report,
                    rolled_back=False,
                    total_tokens=total_tokens,
                    elapsed_ms=(time.monotonic() - run_start) * 1000.0,
                    summary=(
                        f"Converged in {iteration} iteration(s) on {active_kernel}"
                        f"{diff_note}."
                    ),
                )
                succeeded = True
                return result

            if self.config.git_guard and wrote_model:
                self.git_guard.rollback(target_path, original_content)
                rolled_back = True

            last_stage = iterations[-1].stage_reached if iterations else 0
            last_errors = "; ".join(iterations[-1].errors) if iterations else "no iterations"
            return AgentRunResult(
                ok=False,
                iterations=iterations,
                final_report=final_report,
                rolled_back=rolled_back,
                total_tokens=total_tokens,
                elapsed_ms=(time.monotonic() - run_start) * 1000.0,
                summary=(
                    f"Failed to converge within {max_iters} iteration(s) "
                    f"(last stage {last_stage}: {last_errors})."
                    + (" Rolled back model.py." if rolled_back else "")
                ),
            )
        finally:
            if (
                self.config.git_guard
                and wrote_model
                and not succeeded
                and not rolled_back
            ):
                self.git_guard.rollback(target_path, original_content)

    def run_edit(
        self,
        model_path: Path,
        prompt: str,
        selection: SelectionContext | None = None,
        kernel: str = "occt",
        reference_images: Sequence[Path | str] | None = None,
    ) -> dict[str, Any]:
        """PromptRunner protocol entrypoint used by the local viewer server."""
        result = self.run(
            model_path=model_path,
            brief=prompt,
            selection=selection,
            kernel=kernel,
            reference_images=reference_images,
        )
        return {
            "ok": result.ok,
            "summary": result.summary,
            "report": (
                result.final_report.model_dump()
                if result.final_report is not None
                else None
            ),
            "rolled_back": result.rolled_back,
            "iterations": len(result.iterations),
            "total_tokens": result.total_tokens,
            "elapsed_ms": result.elapsed_ms,
        }
