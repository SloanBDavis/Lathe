"""Immutable build-scoped shape handles. Public angles are in degrees."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from inspect import Parameter, signature
from math import isfinite, radians
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from cad.kernel.protocol import (
    BBox,
    CurveEval,
    DistanceResult,
    EdgeId,
    EntityDescriptor,
    FaceId,
    FilletShape,
    GlueMode,
    HlrProjection,
    Kernel,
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
    ValidationResult,
    Vec3,
    WireId,
    mat4_identity,
    mat4_rotate_axis,
    mat4_translate,
)

from .context import current_context
from .context import feature as _feature_scope
from .context import tag as _tag_scope
from .materials import Material
from .selectors import EdgeSelector, EntitySet, FaceSelector, SolidSelector, Z

if TYPE_CHECKING:
    from .curves3d import Wire3D
    from .sketch import Sketch

_XY = Plane.xy()
Color = tuple[float, float, float]
Selection = Sequence[int | EntityDescriptor]


def _ids(selection: Selection) -> list[int]:
    return [e.id if isinstance(e, EntityDescriptor) else e for e in selection]


def _entity_id(entity: int | EntityDescriptor | EntitySet) -> int:
    if isinstance(entity, EntitySet):
        entity = entity.single()
    return entity.id if isinstance(entity, EntityDescriptor) else entity


def _face(profile: Sketch | FaceId) -> FaceId:
    return profile if isinstance(profile, int) else profile.to_face()


def _required_arg[T](name: str, value: T | None, alias: str, legacy: T | None) -> T:
    if value is not None:
        if legacy is not None:
            raise TypeError(f"Specify only one of {name} and {alias}")
        return value
    if legacy is None:
        raise TypeError(f"Missing required argument: {name}")
    return legacy


def _wire(path: Sketch | Wire3D | WireId) -> WireId:
    return path if isinstance(path, int) else path.to_wire()


def _kernel():
    return current_context().kernel


def mat4_rotate_axis_deg(
    axis: Vec3, angle_deg: float, origin: Vec3 = (0.0, 0.0, 0.0)
) -> Mat4:
    return mat4_rotate_axis(axis, radians(angle_deg), origin)


def _validate_shape(
    kernel: Kernel, shape: ShapeId, allow_multi_solid: bool
) -> ValidationResult:
    # Manifold still exposes the older validate(shape) signature.
    params = signature(kernel.validate).parameters
    if "allow_multi_solid" not in params and not any(
        p.kind == Parameter.VAR_KEYWORD for p in params.values()
    ):
        check = kernel.validate(shape)
        if not allow_multi_solid and check.solid_count != 1:
            issue = f"Expected 1 connected solid, found {check.solid_count}"
            return replace(check, valid=False, issues=(*check.issues, issue))
        return check
    return kernel.validate(shape, allow_multi_solid=allow_multi_solid)


@contextmanager
def _scoped_identity(
    feat: str | None = None, tags: Sequence[str] = ()
) -> Iterator[None]:
    if feat is not None:
        with _feature_scope(feat, tags=tags):
            yield
    elif tags:
        with _tag_scope(*(tags if not isinstance(tags, str) else (tags,))):
            yield
    else:
        yield


@dataclass(frozen=True)
class Part:
    shape_id: ShapeId
    name: str = ""
    color: Color | None = None
    allow_multi_solid: bool = False
    material: Material | None = None
    mesh_options: MeshOptions | None = None
    _prov_id: int | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self._prov_id is None:
            try:
                ctx = current_context()
            except RuntimeError:
                return  # Detached handles can also be used for report construction.
            self._bind_provenance(ctx)

    def _bind_provenance(self, ctx) -> int:
        if self._prov_id is None:
            node = ctx.provenance.bind(ctx.kernel, self.shape_id)
            object.__setattr__(self, "_prov_id", node)
            return node
        return self._prov_id

    @classmethod
    def _new(cls, op: str, shape: ShapeId) -> Part:
        prov_id = current_context().record_op(op, shape)
        return cls(shape, _prov_id=prov_id)

    def _modified(
        self, op: str, shape: ShapeId, tools: Sequence[Part] = ()
    ) -> Part:
        prov_id = current_context().record_op(
            op,
            shape,
            (self.shape_id,),
            tool_shape_ids=tuple(t.shape_id for t in tools),
            self_prov_ids=(self._prov_id,),
            tool_prov_ids=tuple(t._prov_id for t in tools),
        )
        return replace(self, shape_id=shape, _prov_id=prov_id)

    def tag(self, *tags: str) -> Part:
        """Attach one or more semantic tags to this part's faces for downstream selection."""
        if not tags:
            return self
        ctx = current_context()
        prov_id = ctx.add_tags(self.shape_id, tags, prov_id=self._bind_provenance(ctx))
        return replace(self, _prov_id=prov_id)

    def with_feature(self, name: str) -> Part:
        """Attach a semantic feature name to this part's faces for downstream selection."""
        ctx = current_context()
        prov_id = ctx.add_feature(self.shape_id, name, prov_id=self._bind_provenance(ctx))
        return replace(self, _prov_id=prov_id)

    @classmethod
    def box(
        cls,
        dx: float,
        dy: float,
        dz: float,
        plane: Plane = _XY,
        centered: tuple[bool, bool, bool] = (False, False, False),
    ) -> Part:
        if any(centered):
            frame = Plane.from_normal(plane.origin, plane.normal, plane.x_dir)
            axes = np.array(
                [frame.x_dir, np.cross(frame.normal, frame.x_dir), frame.normal]
            )
            shift = (np.array([dx, dy, dz]) * centered / 2) @ axes
            plane = replace(frame, origin=tuple((frame.origin - shift).tolist()))
        return cls._new("box", _kernel().make_box(dx, dy, dz, plane))

    @classmethod
    def cylinder(
        cls,
        radius: float,
        height: float,
        plane: Plane = _XY,
        centered_z: bool = False,
    ) -> Part:
        if centered_z:
            frame = Plane.from_normal(plane.origin, plane.normal, plane.x_dir)
            plane = replace(
                frame,
                origin=tuple(
                    a - height * n / 2 for a, n in zip(frame.origin, frame.normal)
                ),
            )
        return cls._new("cylinder", _kernel().make_cylinder(radius, height, plane))

    @classmethod
    def cone(cls, r1: float, r2: float, height: float, plane: Plane = _XY) -> Part:
        return cls._new("cone", _kernel().make_cone(r1, r2, height, plane))

    @classmethod
    def sphere(cls, radius: float, center: Vec3 = (0, 0, 0)) -> Part:
        return cls._new("sphere", _kernel().make_sphere(radius, center))

    @classmethod
    def torus(
        cls,
        major_radius: float,
        minor_radius: float,
        plane: Plane = _XY,
        angle_deg: float = 360.0,
    ) -> Part:
        return cls._new(
            "torus",
            _kernel().make_torus(major_radius, minor_radius, plane, radians(angle_deg)),
        )

    @classmethod
    def wedge(
        cls,
        dx: float,
        dy: float,
        dz: float,
        xmin: float,
        zmin: float,
        xmax: float,
        zmax: float,
        plane: Plane = _XY,
    ) -> Part:
        return cls._new(
            "wedge",
            _kernel().make_wedge(dx, dy, dz, xmin, zmin, xmax, zmax, plane),
        )

    @classmethod
    def thread(
        cls,
        spec_or_pitch: str | float,
        length: float,
        *,
        diameter: float | None = None,
        internal: bool = False,
        left_handed: bool = False,
        clearance: float = 0.0,
        plane: Plane = _XY,
        lead_in_chamfer: bool = True,
    ) -> Part:
        from .curves3d import make_iso_thread

        return make_iso_thread(
            spec_or_pitch,
            length,
            diameter=diameter,
            internal=internal,
            left_handed=left_handed,
            clearance=clearance,
            plane=plane,
            lead_in_chamfer=lead_in_chamfer,
        )

    @classmethod
    def extrude(
        cls,
        sketch_or_face: Sketch | FaceId,
        distance: float,
        symmetric: bool = False,
        *,
        draft_angle_deg: float = 0.0,
    ) -> Part:
        if draft_angle_deg != 0.0:
            shape = _kernel().extrude(
                _face(sketch_or_face),
                distance,
                symmetric,
                draft_angle_rad=radians(draft_angle_deg),
            )
        else:
            shape = _kernel().extrude(_face(sketch_or_face), distance, symmetric)
        return cls._new("extrude", shape)

    @classmethod
    def revolve(
        cls,
        sketch_or_face: Sketch | FaceId,
        axis_origin: Vec3,
        axis_dir: Vec3,
        angle_deg: float = 360.0,
    ) -> Part:
        return cls._new(
            "revolve",
            _kernel().revolve(
                _face(sketch_or_face), axis_origin, axis_dir, radians(angle_deg)
            ),
        )

    @classmethod
    def sweep(
        cls,
        profile_or_profiles: (
            Sketch | Wire3D | FaceId | WireId | Sequence[Sketch | Wire3D | FaceId | WireId]
        ) | None = None,
        path: Sketch | Wire3D | WireId | None = None,
        *,
        profile_sketch: Sketch | None = None,
        path_sketch: Sketch | None = None,
        mode: Literal[
            "corrected_frenet", "frenet", "fixed", "fixed_binormal"
        ] = "corrected_frenet",
        binormal: Vec3 | None = None,
        aux_spine: Sketch | Wire3D | WireId | None = None,
        aux_contact: Literal["none", "contact", "contact_on_border"] = "none",
        transition: Literal["transformed", "round", "right"] = "transformed",
        scale_law: Sequence[tuple[float, float]] | None = None,
        make_solid: bool = True,
    ) -> Part:
        profile_or_profiles = _required_arg(
            "profile_or_profiles", profile_or_profiles, "profile_sketch", profile_sketch
        )
        path = _required_arg("path", path, "path_sketch", path_sketch)

        def resolve_profile(item: Sketch | Wire3D | FaceId | WireId) -> FaceId | WireId:
            if isinstance(item, int):
                return item
            if make_solid and hasattr(item, "to_face"):
                return item.to_face()
            return item.to_wire()

        if isinstance(profile_or_profiles, Sequence) and not isinstance(
            profile_or_profiles, (str, bytes)
        ):
            profile_arg: FaceId | WireId | list[FaceId | WireId] = [
                resolve_profile(p) for p in profile_or_profiles
            ]
        else:
            profile_arg = resolve_profile(profile_or_profiles)

        aux_wire = None if aux_spine is None else _wire(aux_spine)
        return cls._new(
            "sweep",
            _kernel().sweep(
                profile_arg,
                _wire(path),
                mode=mode,
                binormal=binormal,
                aux_spine=aux_wire,
                aux_contact=aux_contact,
                transition=transition,
                scale_law=scale_law,
                make_solid=make_solid,
            ),
        )

    @classmethod
    def loft(
        cls,
        profiles: Sequence[Sketch | Wire3D | WireId | FaceId] | None = None,
        ruled: bool = False,
        *,
        sketches: Sequence[Sketch] | None = None,
        guides: Sequence[Sketch | Wire3D | WireId] = (),
        continuity: Literal["c0", "g1", "c1", "g2", "c2"] = "c2",
        smoothing: bool = False,
        check_compatibility: bool = True,
        start_vertex: Vec3 | None = None,
        end_vertex: Vec3 | None = None,
        solid: bool = True,
    ) -> Part:
        profiles = _required_arg("profiles", profiles, "sketches", sketches)
        kernel = _kernel()
        guide_wires = tuple(_wire(g) for g in guides)
        loft_kwargs = {
            "guides": guide_wires,
            "continuity": continuity,
            "smoothing": smoothing,
            "check_compatibility": check_compatibility,
            "start_vertex": start_vertex,
            "end_vertex": end_vertex,
            "solid": solid,
        }
        if not profiles:
            return cls._new("loft", kernel.loft([], ruled, **loft_kwargs))

        all_sketches = all(hasattr(p, "_holes") for p in profiles)
        if all_sketches:
            counts = {len(s._holes) for s in profiles}
            if len(counts) > 1:
                raise ValueError("All loft sketches must have the same number of holes")
            outer_wires = [s.to_wire() for s in profiles]
            hole_count = len(profiles[0]._holes)
            hole_wires = [
                [kernel.make_wire(h, s.plane) for h in s._holes] for s in profiles
            ]
            if hole_count:
                for outer, holes in zip(outer_wires, hole_wires, strict=True):
                    kernel.make_face(outer, holes)
            result = cls._new("loft", kernel.loft(outer_wires, ruled, **loft_kwargs))
            for i in range(hole_count):
                wires = [section_holes[i] for section_holes in hole_wires]
                result = result.cut(
                    cls._new("loft", kernel.loft(wires, ruled, **loft_kwargs))
                )
            return result

        wire_ids: list[WireId | FaceId] = [
            p if isinstance(p, int) else p.to_wire() for p in profiles
        ]
        return cls._new("loft", kernel.loft(wire_ids, ruled, **loft_kwargs))

    @classmethod
    def wrap_cylinder(
        cls,
        sketch: Sketch,
        radius: float,
        plane: Plane = _XY,
        *,
        depth: float = 0.0,
        outward: bool = True,
    ) -> Part:
        kwargs: dict[str, object] = {"depth": depth, "outward": outward}
        if sketch._holes:
            kwargs["holes"] = sketch._holes
        return cls._new(
            "wrap_cylinder",
            _kernel().wrap_cylinder(sketch._curves, radius, plane, **kwargs),
        )

    @classmethod
    def import_step(cls, path: str) -> dict[str, Part]:
        return {
            name: cls._new("import_step", shape).named(name)
            for name, shape in _kernel().import_step(path).items()
        }

    @classmethod
    def import_iges(cls, path: str | Path) -> dict[str, Part]:
        return {
            name: cls._new("import_iges", shape).named(name)
            for name, shape in _kernel().import_iges(str(path)).items()
        }

    @classmethod
    def import_brep(cls, path: str | Path) -> Part:
        return cls._new("import_brep", _kernel().import_brep(str(path)))

    @classmethod
    def import_stl(cls, path: str | Path) -> Part:
        return cls._new("import_stl", _kernel().import_stl(str(path)))

    def _boolean(
        self,
        op: Literal["union", "cut", "intersect"],
        others: Sequence[Part],
        *,
        fuzzy_tol: float = 0.0,
        glue: GlueMode = "off",
        simplify: bool = False,
        allow_fallback: bool = True,
    ) -> Part:
        tools = [p.shape_id for p in others]
        kwargs: dict[str, object] = {}
        if fuzzy_tol != 0.0:
            kwargs["fuzzy_tol"] = fuzzy_tol
        if glue != "off":
            kwargs["glue"] = glue
        if simplify:
            kwargs["simplify"] = simplify
        if not isinstance(allow_fallback, bool):
            raise TypeError("allow_fallback must be a bool")
        if not allow_fallback:
            kwargs["allow_fallback"] = allow_fallback
        shape = _kernel().boolean(op, self.shape_id, tools, **kwargs)
        return self._modified(op, shape, others)

    def union(
        self,
        *others: Part,
        fuzzy_tol: float = 0.0,
        glue: GlueMode = "off",
        simplify: bool = False,
        allow_fallback: bool = True,
    ) -> Part:
        return self._boolean(
            "union",
            others,
            fuzzy_tol=fuzzy_tol,
            glue=glue,
            simplify=simplify,
            allow_fallback=allow_fallback,
        )

    def cut(
        self,
        *others: Part,
        fuzzy_tol: float = 0.0,
        glue: GlueMode = "off",
        simplify: bool = False,
        allow_fallback: bool = True,
    ) -> Part:
        return self._boolean(
            "cut",
            others,
            fuzzy_tol=fuzzy_tol,
            glue=glue,
            simplify=simplify,
            allow_fallback=allow_fallback,
        )

    def intersect(
        self,
        *others: Part,
        fuzzy_tol: float = 0.0,
        glue: GlueMode = "off",
        simplify: bool = False,
        allow_fallback: bool = True,
    ) -> Part:
        return self._boolean(
            "intersect",
            others,
            fuzzy_tol=fuzzy_tol,
            glue=glue,
            simplify=simplify,
            allow_fallback=allow_fallback,
        )

    __or__ = union
    __sub__ = cut
    __and__ = intersect

    def split(
        self,
        *tools: Part | Plane,
        fuzzy_tol: float = 0.0,
        keep_merged: bool = False,
    ) -> list[Part]:
        tool_args: list[ShapeId | Plane] = [
            t if isinstance(t, Plane) else t.shape_id for t in tools
        ]
        shape_tools = [t for t in tools if not isinstance(t, Plane)]
        results = _kernel().split(
            self.shape_id, tool_args, fuzzy_tol=fuzzy_tol, keep_merged=keep_merged
        )
        return [self._modified("split", sid, shape_tools) for sid in results]

    def section(
        self,
        tool: Plane | Part,
        *,
        approximate: bool = True,
        deflection: float = 0.05,
    ) -> SectionResult:
        tool_arg: Plane | ShapeId = tool if isinstance(tool, Plane) else tool.shape_id
        return _kernel().section(
            self.shape_id, tool_arg, approximate=approximate, deflection=deflection
        )

    def imprint(
        self,
        wire: Sketch | Wire3D | WireId,
        *,
        direction: Vec3 | None = None,
        fuzzy_tol: float = 0.0,
    ) -> Part:
        return self._modified(
            "imprint",
            _kernel().imprint(
                self.shape_id, _wire(wire), direction=direction, fuzzy_tol=fuzzy_tol
            ),
        )

    def emboss_cylinder(
        self,
        sketch: Sketch,
        radius: float,
        depth: float,
        plane: Plane = _XY,
        *,
        deboss: bool = False,
    ) -> Part:
        if (
            isinstance(depth, bool)
            or not isinstance(depth, (int, float))
            or not isfinite(depth)
            or depth <= 0.0
        ):
            raise ValueError(f"Expected finite positive depth, got {depth!r}")
        tool = Part.wrap_cylinder(
            sketch, radius, plane, depth=float(depth), outward=not deboss
        )
        return self.cut(tool) if deboss else self.union(tool)

    def heal(
        self,
        *,
        unify_same_domain: bool = True,
        fix_small_faces: bool = True,
        sew: bool = False,
        tolerance: float = 1e-4,
    ) -> Part:
        return self._modified(
            "heal",
            _kernel().heal(
                self.shape_id,
                unify_same_domain=unify_same_domain,
                fix_small_faces=fix_small_faces,
                sew=sew,
                tolerance=tolerance,
            ),
        )

    def defeature(self, faces: Selection, *, fuzzy_tol: float = 0.0) -> Part:
        return self._modified(
            "defeature",
            _kernel().defeature(self.shape_id, _ids(faces), fuzzy_tol=fuzzy_tol),
        )

    def fillet(
        self,
        edges: Selection,
        radius: float,
        *,
        fillet_shape: FilletShape = "rational",
        allow_fallback: bool = True,
        allow_radius_fallback: bool = False,
    ) -> Part:
        kwargs: dict[str, object] = {}
        if fillet_shape != "rational":
            kwargs["fillet_shape"] = fillet_shape
        if not isinstance(allow_fallback, bool):
            raise TypeError("allow_fallback must be a bool")
        if not allow_fallback:
            kwargs["allow_fallback"] = allow_fallback
        if not isinstance(allow_radius_fallback, bool):
            raise TypeError("allow_radius_fallback must be a bool")
        if allow_radius_fallback:
            kwargs["allow_radius_fallback"] = allow_radius_fallback
        shape = _kernel().fillet(self.shape_id, _ids(edges), radius, **kwargs)
        return self._modified("fillet", shape)

    def fillet_variable(
        self,
        edges: Selection,
        r_start: float | Sequence[tuple[float, float]],
        r_end: float | None = None,
        *,
        fillet_shape: FilletShape = "rational",
    ) -> Part:
        if isinstance(r_start, (int, float)) and not isinstance(r_start, bool):
            if r_end is None or isinstance(r_end, bool):
                raise ValueError("r_end is required when r_start is a scalar radius")
            stations: tuple[tuple[float, float], ...] = (
                (0.0, float(r_start)),
                (1.0, float(r_end)),
            )
        else:
            if r_end is not None:
                raise ValueError(
                    "r_end must be omitted when passing (u_norm, radius) stations"
                )
            stations = tuple((float(u), float(r)) for u, r in r_start)
        edge_radii = [(EdgeId(eid), stations) for eid in _ids(edges)]
        return self._modified(
            "fillet_variable",
            _kernel().fillet_variable(
                self.shape_id, edge_radii, fillet_shape=fillet_shape
            ),
        )

    def chamfer(
        self,
        edges: Selection,
        d1: float,
        d2: float | None = None,
        *,
        ref_face: int | EntityDescriptor | None = None,
        allow_fallback: bool = True,
        allow_radius_fallback: bool = False,
    ) -> Part:
        kwargs: dict[str, object] = {}
        if ref_face is not None:
            kwargs["ref_face"] = FaceId(_entity_id(ref_face))
        if not isinstance(allow_fallback, bool):
            raise TypeError("allow_fallback must be a bool")
        if not allow_fallback:
            kwargs["allow_fallback"] = allow_fallback
        if not isinstance(allow_radius_fallback, bool):
            raise TypeError("allow_radius_fallback must be a bool")
        if allow_radius_fallback:
            kwargs["allow_radius_fallback"] = allow_radius_fallback
        shape = _kernel().chamfer(self.shape_id, _ids(edges), d1, d2, **kwargs)
        return self._modified("chamfer", shape)

    def chamfer_angle(
        self,
        edges: Selection,
        distance: float,
        angle_deg: float,
        ref_face: int | EntityDescriptor,
    ) -> Part:
        return self._modified(
            "chamfer_angle",
            _kernel().chamfer_angle(
                self.shape_id,
                _ids(edges),
                distance,
                radians(angle_deg),
                FaceId(_entity_id(ref_face)),
            ),
        )

    def shell(
        self,
        open_faces: Selection,
        thickness: float,
        *,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-5,
        allow_fallback: bool = True,
    ) -> Part:
        kwargs: dict[str, object] = {}
        if join != "arc":
            kwargs["join"] = join
        if tolerance != 1e-5:
            kwargs["tolerance"] = tolerance
        if not isinstance(allow_fallback, bool):
            raise TypeError("allow_fallback must be a bool")
        if not allow_fallback:
            kwargs["allow_fallback"] = allow_fallback
        shape = _kernel().shell(self.shape_id, _ids(open_faces), thickness, **kwargs)
        return self._modified("shell", shape)

    def offset_3d(
        self,
        distance: float,
        *,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-5,
        allow_fallback: bool = True,
    ) -> Part:
        kwargs: dict[str, object] = {"join": join, "tolerance": tolerance}
        if not isinstance(allow_fallback, bool):
            raise TypeError("allow_fallback must be a bool")
        if not allow_fallback:
            kwargs["allow_fallback"] = allow_fallback
        return self._modified(
            "offset_3d",
            _kernel().offset_3d(self.shape_id, distance, **kwargs),
        )

    def thicken(
        self,
        thickness: float,
        *,
        symmetric: bool = False,
        join: OffsetJoin = "arc",
        tolerance: float = 1e-4,
        allow_fallback: bool = True,
    ) -> Part:
        kwargs: dict[str, object] = {
            "symmetric": symmetric,
            "join": join,
            "tolerance": tolerance,
        }
        if not isinstance(allow_fallback, bool):
            raise TypeError("allow_fallback must be a bool")
        if not allow_fallback:
            kwargs["allow_fallback"] = allow_fallback
        return self._modified(
            "thicken",
            _kernel().thicken(self.shape_id, thickness, **kwargs),
        )

    def draft(
        self, faces: Selection, pull_dir: Vec3, angle_deg: float, neutral_plane: Plane
    ) -> Part:
        return self._modified(
            "draft",
            _kernel().draft(
                self.shape_id, _ids(faces), pull_dir, radians(angle_deg), neutral_plane
            ),
        )

    def translate(self, dx: float, dy: float, dz: float) -> Part:
        return self.transform(mat4_translate(dx, dy, dz))

    def rotate(self, axis: Vec3, angle_deg: float, origin: Vec3 = (0, 0, 0)) -> Part:
        return self.transform(mat4_rotate_axis_deg(axis, angle_deg, origin))

    def transform(self, matrix: Mat4) -> Part:
        return self._modified("transform", _kernel().transform(self.shape_id, matrix))

    def mirror(self, plane: Plane) -> Part:
        return self._modified("mirror", _kernel().mirror(self.shape_id, plane))

    def hole(
        self,
        diameter: float,
        depth: float | None = None,
        *,
        plane: Plane | None = None,
        center: tuple[float, float] = (0.0, 0.0),
        feature: str | None = None,
        tags: Sequence[str] = (),
    ) -> Part:
        """Drill along the negative plane normal, through all by default."""
        from .features import make_hole_cutter

        with _scoped_identity(feature, tags):
            return self.cut(make_hole_cutter(self, diameter, depth, plane, center))

    def counterbore_hole(
        self,
        diameter: float,
        cbore_diameter: float,
        cbore_depth: float,
        depth: float | None = None,
        *,
        plane: Plane | None = None,
        center: tuple[float, float] = (0.0, 0.0),
        feature: str | None = None,
        tags: Sequence[str] = (),
    ) -> Part:
        from .features import make_counterbore_cutter

        with _scoped_identity(feature, tags):
            return self.cut(
                make_counterbore_cutter(
                    self, diameter, cbore_diameter, cbore_depth, depth, plane, center
                )
            )

    def countersink_hole(
        self,
        diameter: float,
        csink_diameter: float,
        csink_angle_deg: float = 90.0,
        depth: float | None = None,
        *,
        plane: Plane | None = None,
        center: tuple[float, float] = (0.0, 0.0),
        feature: str | None = None,
        tags: Sequence[str] = (),
    ) -> Part:
        from .features import make_countersink_cutter

        with _scoped_identity(feature, tags):
            return self.cut(
                make_countersink_cutter(
                    self, diameter, csink_diameter, csink_angle_deg, depth, plane, center
                )
            )

    def metric_clearance_hole(
        self,
        spec: str,
        *,
        fit: Literal["close", "normal", "loose"] = "normal",
        head: Literal["none", "cbore", "csink"] = "none",
        depth: float | None = None,
        plane: Plane | None = None,
        center: tuple[float, float] = (0.0, 0.0),
        feature: str | None = None,
        tags: Sequence[str] = (),
    ) -> Part:
        from .features import metric_spec

        size = metric_spec(spec)
        fits = {
            "close": size.clearance_close,
            "normal": size.clearance_normal,
            "loose": size.clearance_loose,
        }
        if fit not in fits:
            raise ValueError(f"Unknown clearance fit: {fit}")
        d = fits[fit]
        if head == "none":
            return self.hole(
                d, depth, plane=plane, center=center, feature=feature, tags=tags
            )
        if head == "cbore":
            return self.counterbore_hole(
                d,
                size.cbore_d,
                size.cbore_depth,
                depth,
                plane=plane,
                center=center,
                feature=feature,
                tags=tags,
            )
        if head == "csink":
            return self.countersink_hole(
                d,
                size.csink_d,
                depth=depth,
                plane=plane,
                center=center,
                feature=feature,
                tags=tags,
            )
        raise ValueError(f"Unknown head style: {head}")

    def metric_tapped_hole(
        self,
        spec: str,
        depth: float | None = None,
        *,
        plane: Plane | None = None,
        center: tuple[float, float] = (0.0, 0.0),
        feature: str | None = None,
        tags: Sequence[str] = (),
    ) -> Part:
        """Cut the coarse tap drill only, leaving threads unmodeled."""
        from .features import metric_spec

        return self.hole(
            metric_spec(spec).tap_drill_d,
            depth,
            plane=plane,
            center=center,
            feature=feature,
            tags=tags,
        )

    def rib(
        self,
        sketch: Sketch,
        thickness: float,
        symmetric: bool = True,
        *,
        feature: str | None = None,
        tags: Sequence[str] = (),
    ) -> Part:
        with _scoped_identity(feature, tags):
            return self.union(sketch.extrude(thickness, symmetric=symmetric))

    def pattern_grid(
        self, nx: int, ny: int, dx: float, dy: float, *, plane: Plane | None = None
    ) -> list[Part]:
        """Row-major grid starting at this part, with X varying fastest."""
        if nx < 1 or ny < 1:
            raise ValueError("Grid counts must be positive")
        plane = plane or _XY
        frame = Plane.from_normal(plane.origin, plane.normal, plane.x_dir)
        x = np.array(frame.x_dir) * dx
        y = np.cross(frame.normal, frame.x_dir) * dy
        return [
            self if i == j == 0 else self.translate(*(i * x + j * y))
            for j in range(ny)
            for i in range(nx)
        ]

    def pattern_linear(self, count: int, spacing: Vec3) -> list[Part]:
        if count < 1:
            raise ValueError("Expected positive count")
        return [self] + [
            self.translate(*(i * d for d in spacing)) for i in range(1, count)
        ]

    def pattern_circular(
        self,
        count: int,
        axis_origin: Vec3 = (0, 0, 0),
        axis_dir: Vec3 = Z,
        total_angle_deg: float = 360.0,
    ) -> list[Part]:
        """Include both endpoints for partial arcs and omit the duplicate at 360°."""
        if count < 1:
            raise ValueError("Expected positive count")
        intervals = count if abs(total_angle_deg) == 360 else max(count - 1, 1)
        return [self] + [
            self.rotate(axis_dir, i * total_angle_deg / intervals, axis_origin)
            for i in range(1, count)
        ]

    def faces(
        self, *, feature: str | None = None, tag: str | None = None
    ) -> FaceSelector:
        selector = FaceSelector(
            _kernel().entities(self.shape_id, "face"),
            shape_id=self.shape_id,
            prov_id=self._prov_id,
        )
        if feature is not None:
            selector = selector.from_feature(feature)
        if tag is not None:
            selector = selector.tagged(tag)
        return selector

    def edges(
        self, *, feature: str | None = None, tag: str | None = None
    ) -> EdgeSelector:
        selector = EdgeSelector(
            _kernel().entities(self.shape_id, "edge"),
            shape_id=self.shape_id,
            prov_id=self._prov_id,
        )
        if feature is not None:
            selector = selector.from_feature(feature)
        if tag is not None:
            selector = selector.tagged(tag)
        return selector

    def solids(self) -> SolidSelector:
        return SolidSelector(
            _kernel().entities(self.shape_id, "solid"),
            shape_id=self.shape_id,
            prov_id=self._prov_id,
        )

    def adjacent_faces(
        self, face: int | EntityDescriptor | FaceSelector
    ) -> FaceSelector:
        return FaceSelector(
            _kernel().adjacent_faces(self.shape_id, FaceId(_entity_id(face))),
            shape_id=self.shape_id,
            prov_id=self._prov_id,
        )

    def edges_of_face(
        self, face: int | EntityDescriptor | FaceSelector
    ) -> EdgeSelector:
        return EdgeSelector(
            _kernel().face_edges(self.shape_id, FaceId(_entity_id(face))),
            shape_id=self.shape_id,
            prov_id=self._prov_id,
        )

    def faces_of_edge(
        self, edge: int | EntityDescriptor | EdgeSelector
    ) -> FaceSelector:
        return FaceSelector(
            _kernel().edge_faces(self.shape_id, EdgeId(_entity_id(edge))),
            shape_id=self.shape_id,
            prov_id=self._prov_id,
        )

    def tangent_edges(
        self,
        edge: int | EntityDescriptor | EdgeSelector,
        angle_tol_deg: float = 1.0,
    ) -> EdgeSelector:
        return EdgeSelector(
            _kernel().tangent_edges(
                self.shape_id,
                EdgeId(_entity_id(edge)),
                angle_tol_rad=radians(angle_tol_deg),
            ),
            shape_id=self.shape_id,
            prov_id=self._prov_id,
        )

    def bbox(self) -> BBox:
        return _kernel().bounding_box(self.shape_id)

    def with_material(self, material: Material) -> Part:
        """Return a copy with the material applied, preserving any existing color."""
        color = material.color if self.color is None else self.color
        return replace(self, material=material, color=color)

    def with_mesh_quality(
        self,
        *,
        linear_deflection: float = 0.05,
        angular_deflection: float = 0.25,
        relative: bool = False,
        in_parallel: bool = True,
        min_size: float | None = None,
        interior_deflection: float | None = None,
        control_surface_deflection: bool = True,
        force_face_deflection: bool = False,
        options: MeshOptions | None = None,
    ) -> Part:
        """Attach per-part adaptive tessellation options."""
        opts = (
            options
            if options is not None
            else MeshOptions(
                linear_deflection=linear_deflection,
                angular_deflection=angular_deflection,
                relative=relative,
                in_parallel=in_parallel,
                min_size=min_size,
                interior_deflection=interior_deflection,
                control_surface_deflection=control_surface_deflection,
                force_face_deflection=force_face_deflection,
            )
        )
        for field_name, value in (
            ("linear_deflection", opts.linear_deflection),
            ("angular_deflection", opts.angular_deflection),
            ("min_size", opts.min_size),
            ("interior_deflection", opts.interior_deflection),
        ):
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"Expected finite positive float for {field_name}")
        return replace(self, mesh_options=opts)

    def export_step(
        self, path: str | Path, *, schema: StepSchema | None = None
    ) -> None:
        part_name = self.name or "part"
        colors = {part_name: self.color} if self.color is not None else None
        materials = (
            {part_name: (self.material.name, float(self.material.density_g_cm3))}
            if self.material is not None
            else None
        )
        _kernel().export_step(
            {part_name: (self.shape_id, mat4_identity())},
            str(path),
            colors=colors,
            materials=materials,
            schema=schema,
        )

    def export_iges(self, path: str | Path) -> None:
        part_name = self.name or "part"
        _kernel().export_iges(
            {part_name: (self.shape_id, mat4_identity())}, str(path)
        )

    def export_brep(self, path: str | Path) -> None:
        _kernel().export_brep(self.shape_id, str(path))

    def export_stl(
        self,
        path: str | Path,
        *,
        ascii_mode: bool = False,
        mesh_options: MeshOptions | None = None,
    ) -> None:
        part_name = self.name or "part"
        _kernel().export_stl(
            {part_name: (self.shape_id, mat4_identity())},
            str(path),
            ascii_mode=ascii_mode,
            mesh_options=self.mesh_options if mesh_options is None else mesh_options,
        )

    def mass_g(self, default_density_g_cm3: float = 1.0) -> float:
        """Mass in grams, using the fallback density only for unassigned parts."""
        density = (
            self.material.density_g_mm3
            if self.material
            else default_density_g_cm3 * 1e-3
        )
        return self.mass_properties().volume * density

    def mass_properties(self) -> MassProperties:
        return _kernel().mass_properties(self.shape_id)

    def principal_inertia(self) -> PrincipalInertia:
        return _kernel().principal_inertia(self.shape_id)

    def classify_point(self, point: Vec3, tol: float = 1e-6) -> PointClassification:
        return _kernel().classify_point(self.shape_id, point, tol=tol)

    def classify_points(
        self, points: Sequence[Vec3], tol: float = 1e-6
    ) -> list[PointClassification]:
        return _kernel().classify_points(self.shape_id, points, tol=tol)

    def contains_point(self, point: Vec3, tol: float = 1e-6) -> bool:
        """Return True if point lies inside or on the boundary of this solid."""
        return self.classify_point(point, tol=tol) != "out"

    def closest_point(self, point: Vec3) -> DistanceResult:
        return _kernel().closest_point(self.shape_id, point)

    def eval_face(
        self,
        face: int | EntityDescriptor | FaceSelector,
        u_norm: float = 0.5,
        v_norm: float = 0.5,
    ) -> SurfaceEval:
        return _kernel().eval_face(
            self.shape_id,
            FaceId(_entity_id(face)),
            u_norm=u_norm,
            v_norm=v_norm,
        )

    def eval_edge(
        self,
        edge: int | EntityDescriptor | EdgeSelector,
        t_norm: float = 0.5,
    ) -> CurveEval:
        return _kernel().eval_edge(
            self.shape_id,
            EdgeId(_entity_id(edge)),
            t_norm=t_norm,
        )

    def as_multi_solid(self, allow: bool = True) -> Part:
        return replace(self, allow_multi_solid=allow)

    def validate(self, allow_multi_solid: bool | None = None) -> ValidationResult:
        flag = (
            self.allow_multi_solid if allow_multi_solid is None else allow_multi_solid
        )
        return _validate_shape(_kernel(), self.shape_id, flag)

    def min_distance(self, other: Part) -> DistanceResult:
        return _kernel().min_distance(self.shape_id, other.shape_id)

    def named(self, name: str, color: Color | None = None) -> Part:
        part = replace(self, name=name, color=self.color if color is None else color)
        current_context().named_parts[name] = part
        return part

    def project_hlr(
        self,
        view: str | Vec3 = "iso",
        *,
        up: Vec3 = (0.0, 0.0, 1.0),
        include_hidden: bool = True,
        include_outlines: bool = True,
        include_smooth: bool = False,
        section_plane: Plane | None = None,
        deflection: float = 0.05,
    ) -> HlrProjection:
        from .drawing import resolve_view_dir

        return _kernel().project_hlr(
            [self.shape_id],
            resolve_view_dir(view),
            up=up,
            include_hidden=include_hidden,
            include_outlines=include_outlines,
            include_smooth=include_smooth,
            section_plane=section_plane,
            deflection=deflection,
        )

    def export_svg(
        self,
        output_path: str | Path,
        *,
        view: str | Vec3 = "3view",
        up: Vec3 = (0.0, 0.0, 1.0),
        include_hidden: bool = True,
        include_outlines: bool = True,
        include_smooth: bool = False,
        section_plane: Plane | None = None,
        show_dims: bool = True,
        margin_mm: float = 10.0,
        title: str = "",
        deflection: float = 0.05,
    ) -> Path:
        from .drawing import THREE_VIEW_ORDER, write_svg

        if isinstance(view, str) and view.strip().lower() == "3view":
            views = {
                name: self.project_hlr(
                    name,
                    up=up,
                    include_hidden=include_hidden,
                    include_outlines=include_outlines,
                    include_smooth=include_smooth,
                    section_plane=section_plane,
                    deflection=deflection,
                )
                for name in THREE_VIEW_ORDER
            }
            return write_svg(
                views,
                output_path,
                margin_mm=margin_mm,
                show_hidden=include_hidden,
                show_dims=show_dims,
                title=title or self.name,
            )
        proj = self.project_hlr(
            view,
            up=up,
            include_hidden=include_hidden,
            include_outlines=include_outlines,
            include_smooth=include_smooth,
            section_plane=section_plane,
            deflection=deflection,
        )
        return write_svg(
            proj,
            output_path,
            margin_mm=margin_mm,
            show_hidden=include_hidden,
            show_dims=show_dims,
            title=title or self.name,
        )

    def export_dxf(
        self,
        output_path: str | Path,
        *,
        view: str | Vec3 = "top",
        up: Vec3 = (0.0, 0.0, 1.0),
        include_hidden: bool = True,
        include_outlines: bool = True,
        include_smooth: bool = False,
        section_plane: Plane | None = None,
        deflection: float = 0.05,
    ) -> Path:
        from .drawing import write_dxf

        proj = self.project_hlr(
            view,
            up=up,
            include_hidden=include_hidden,
            include_outlines=include_outlines,
            include_smooth=include_smooth,
            section_plane=section_plane,
            deflection=deflection,
        )
        return write_dxf(proj, output_path, include_hidden=include_hidden)
