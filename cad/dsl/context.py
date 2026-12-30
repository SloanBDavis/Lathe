"""Per-build state, source tracking and measured model expectations."""

from __future__ import annotations

import inspect
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from cad.kernel.protocol import FaceId, Interference, Kernel, ShapeId, Vec3

_DSL_DIR = os.path.dirname(os.path.abspath(__file__))

if TYPE_CHECKING:
    from .assembly import Assembly
    from .part import Part


@dataclass(frozen=True)
class ExpectationRecord:
    name: str
    passed: bool
    message: str = ""
    actual: Any = None
    expected: Any = None
    clearances: tuple[Interference, ...] = ()


@dataclass(frozen=True)
class _ProvOp:
    shape_id: ShapeId
    previous: tuple[ShapeId, ...]
    label: str
    history: Mapping[FaceId, tuple[FaceId, ...]] | Callable[[], Mapping[FaceId, tuple[FaceId, ...]] | None] | None


def _shape_face_ids(kernel: Kernel, shape: ShapeId) -> list[int]:
    fast_ids = getattr(kernel, "_face_ids", None)
    if fast_ids is not None:
        return fast_ids(shape)
    return [face.id for face in kernel.entities(shape, "face")]


@dataclass
class ProvenanceTracker:
    labels: dict[ShapeId, dict[int, str]] = field(default_factory=dict)
    signatures: dict[ShapeId, dict[str, str]] = field(default_factory=dict)
    _ops: dict[ShapeId, _ProvOp] = field(default_factory=dict)
    _kernel: Kernel | None = field(default=None, repr=False)

    def _record_eager(
        self,
        kernel: Kernel,
        shape: ShapeId,
        previous: Sequence[ShapeId],
        label: str,
        history: Mapping[FaceId, tuple[FaceId, ...]] | None,
    ) -> None:
        for prev in previous:
            if prev not in self.labels and prev in self._ops:
                self.resolve(prev)
            if history is None and prev not in self.signatures and prev in self.labels:
                prev_labels = self.labels[prev]
                self.signatures[prev] = {
                    face.signature: prev_labels[face.id]
                    for face in kernel.entities(prev, "face")
                    if face.signature and face.id in prev_labels
                }
        by_id = {i: s for p in previous for i, s in self.labels.get(p, {}).items()}
        by_signature = {
            k: s for p in previous for k, s in self.signatures.get(p, {}).items()
        }
        faces = {}
        signatures = {}
        for face in kernel.entities(shape, "face"):
            source = label
            if history is None:
                source = by_signature.get(face.signature, label)
            else:
                parents = history.get(face.id, ())
                # A single ancestor includes transformed or trimmed faces.
                # Multi-parent patches (e.g. blends) belong to this operation.
                if len(parents) == 1:
                    source = by_id.get(parents[0], label)
                elif not parents:
                    source = by_id.get(face.id, label)
            faces[face.id] = source
            if face.signature:
                signatures[face.signature] = source
        self.labels[shape] = faces
        self.signatures[shape] = signatures

    def record(
        self, kernel: Kernel, shape: ShapeId, previous: Sequence[ShapeId], label: str
    ) -> None:
        self._kernel = kernel
        if not kernel.capabilities().op_history:
            self._record_eager(kernel, shape, previous, label, None)
            return

        lazy_getter = getattr(kernel, "_take_lazy_history", None)
        history = (
            lazy_getter() if lazy_getter is not None else kernel.last_face_history()
        )
        prev_tuple = tuple(previous)
        # Identity rigid transforms can return the same ShapeId; keep prior provenance.
        if shape in prev_tuple and (shape in self._ops or shape in self.labels):
            if len(prev_tuple) == 1:
                return
            if shape not in self.labels:
                self.resolve(shape)
        if prev_tuple and history is None:
            self._record_eager(kernel, shape, prev_tuple, label, None)
            return
        # Register face handles eagerly (O(F), no geometry evaluation) to preserve
        # deterministic FaceId allocation order across builds without eager descriptors.
        register_faces = getattr(kernel, "_face_ids", None)
        if register_faces is not None:
            register_faces(shape)
        self._ops[shape] = _ProvOp(shape, prev_tuple, label, history)

    def resolve(self, shape: ShapeId) -> dict[int, str]:
        if shape in self.labels:
            return self.labels[shape]
        if shape not in self._ops or self._kernel is None:
            return {}

        stack: list[tuple[ShapeId, bool]] = [(shape, False)]
        visited: set[ShapeId] = set()
        while stack:
            sid, ready = stack.pop()
            if sid in self.labels:
                continue
            op = self._ops.get(sid)
            if op is None:
                continue
            if not ready:
                if sid in visited:
                    continue
                visited.add(sid)
                stack.append((sid, True))
                for prev in op.previous:
                    if (
                        prev not in self.labels
                        and prev in self._ops
                        and prev not in visited
                    ):
                        stack.append((prev, False))
                continue

            face_ids = _shape_face_ids(self._kernel, sid)
            if not op.previous:
                self.labels[sid] = dict.fromkeys(face_ids, op.label)
                continue

            by_id = {
                fid: src
                for p in op.previous
                for fid, src in self.labels.get(p, {}).items()
            }
            history = op.history() if callable(op.history) else op.history
            faces: dict[int, str] = {}
            if history is None:
                for fid in face_ids:
                    faces[fid] = by_id.get(fid, op.label)
            else:
                for fid in face_ids:
                    parents = history.get(fid, ())
                    if len(parents) == 1:
                        faces[fid] = by_id.get(parents[0], op.label)
                    elif not parents:
                        faces[fid] = by_id.get(fid, op.label)
                    else:
                        faces[fid] = op.label
            self.labels[sid] = faces

        return self.labels.get(shape, {})


@dataclass
class BuildContext:
    kernel: Kernel
    provenance: ProvenanceTracker = field(default_factory=ProvenanceTracker)
    expectations: list[ExpectationRecord] = field(default_factory=list)
    feature_stack: list[str] = field(default_factory=list)
    model_file: str | None = None
    named_parts: dict[str, Part] = field(default_factory=dict)

    _interference_cache: dict[
        tuple[tuple[tuple[str, int], ...], float], list[Interference]
    ] = field(default_factory=dict)
    _pair_cache: dict[tuple[int, int], list[Interference]] = field(default_factory=dict)

    def check_interferences(
        self, parts: Mapping[str, ShapeId], clearance_tol: float = 0.0
    ) -> list[Interference]:
        signature = tuple(sorted((name, int(sid)) for name, sid in parts.items()))
        key = (signature, float(clearance_tol))
        cached = self._interference_cache.get(key)
        if cached is not None:
            return list(cached)

        # A clearance check may use temporary names for the same two shapes.
        pair = None
        if len(parts) == 2 and clearance_tol == 0.0:
            a, b = parts
            pair = (min(parts.values()), max(parts.values()))
            if pair in self._pair_cache:
                return [
                    Interference(a, b, i.overlap_volume, i.min_distance)
                    for i in self._pair_cache[pair]
                ]

        results = self.kernel.interference(parts, clearance_tol)
        self._interference_cache[key] = results
        if clearance_tol > 0.0:
            self._interference_cache.setdefault(
                (signature, 0.0), [i for i in results if i.overlap_volume > 1e-6]
            )
        if pair is not None:
            self._pair_cache[pair] = results
        return list(results)

    def record_op(
        self,
        op_name: str,
        shape_id: ShapeId,
        prev_shape_ids: Sequence[ShapeId] = (),
        caller_depth: int = 2,
    ) -> None:
        frame = inspect.currentframe()
        location = op_name
        try:
            for _ in range(caller_depth):
                if frame is not None:
                    frame = frame.f_back
            model = os.path.basename(self.model_file) if self.model_file else None
            fallback = None
            dirname = os.path.dirname
            basename = os.path.basename
            while frame is not None:
                filename = frame.f_code.co_filename
                if dirname(filename) != _DSL_DIR:
                    fname = basename(filename)
                    if fallback is None:
                        fallback = f"{model or fname}:{frame.f_lineno}"
                    if model is None or fname == model:
                        location = f"{fname}:{frame.f_lineno}"
                        break
                frame = frame.f_back
            else:
                location = fallback or op_name
        finally:
            del frame
        if self.feature_stack:
            location += f" ({self.feature_stack[-1]})"
        self.provenance.record(self.kernel, shape_id, prev_shape_ids, location)

    def face_provenance(self, shape_id: ShapeId) -> dict[int, str]:
        return self.provenance.resolve(shape_id).copy()


_active: ContextVar[BuildContext] = ContextVar("cad_build")


def current_context() -> BuildContext:
    try:
        return _active.get()
    except LookupError:
        raise RuntimeError("Modeling requires an active build_context") from None


@contextmanager
def build_context(
    kernel: Kernel, model_file: str | None = None
) -> Iterator[BuildContext]:
    """Activate a build. The caller retains ownership of the kernel."""
    ctx = BuildContext(kernel, model_file=model_file)
    token = _active.set(ctx)
    try:
        yield ctx
    finally:
        _active.reset(token)


@contextmanager
def feature(name: str) -> Iterator[None]:
    stack = current_context().feature_stack
    stack.append(name)
    try:
        yield
    finally:
        stack.pop()


def expect_custom(
    name: str,
    passed: bool,
    message: str = "",
    actual: Any = None,
    expected: Any = None,
    *,
    clearances: Sequence[Interference] = (),
):
    current_context().expectations.append(
        ExpectationRecord(
            name, bool(passed), message, actual, expected, tuple(clearances)
        )
    )


def expect_volume(part: Part, target: float, tol_pct: float = 1.0, name: str = ""):
    actual = part.mass_properties().volume
    expect_custom(
        name or "volume",
        abs(actual - target) <= abs(target) * tol_pct / 100,
        f"Volume within {tol_pct}% of target",
        actual,
        target,
    )


def expect_bbox(target: Part | Assembly, size: Vec3, tol: float = 0.5, name: str = ""):
    actual = target.bbox().size
    expect_custom(
        name or "bbox",
        all(abs(a - b) <= tol for a, b in zip(actual, size, strict=True)),
        f"Dimensions within {tol} mm",
        actual,
        size,
    )


def expect_clearance(
    part_a: str | Part, part_b: str | Part, min_clearance: float, name: str = ""
):
    def resolve(part):
        return current_context().named_parts[part] if isinstance(part, str) else part

    p_a, p_b = resolve(part_a), resolve(part_b)
    actual = p_a.min_distance(p_b).distance
    if actual <= 1e-9:
        pairs = current_context().check_interferences(
            {"_a": p_a.shape_id, "_b": p_b.shape_id}, clearance_tol=0.0
        )
        for pair in pairs:
            if pair.overlap_volume > 1e-6:
                return expect_custom(
                    name or "clearance",
                    False,
                    f"Parts overlap by {pair.overlap_volume:g} mm³",
                    -pair.overlap_volume,
                    min_clearance,
                )
    expect_custom(
        name or "clearance",
        actual >= min_clearance,
        "Minimum clearance in mm",
        actual,
        min_clearance,
    )


def expect_no_interference(assembly: Assembly, tol: float = 1e-3, name: str = ""):
    overlaps = [i for i in assembly.check_interferences() if i.overlap_volume > tol]
    message = ", ".join(
        f"{i.part_a}/{i.part_b}: {i.overlap_volume:g} mm³" for i in overlaps
    )
    expect_custom(name or "no_interference", not overlaps, message, len(overlaps), 0)


def expect_min_clearance(
    assembly: Assembly,
    min_clearance: float,
    *,
    exclude_pairs: Sequence[tuple[str, str]] = (),
    exclude_adjacent: bool = False,
    exclude_prefixes: Sequence[tuple[str, str]] = (),
    tol: float = 1e-6,
    name: str = "",
) -> list[Interference]:
    """Check running clearance between all non-excluded assembly bodies."""
    if not 0 < min_clearance < math.inf:
        raise ValueError(
            "min_clearance must be positive (use expect_no_interference for zero)"
        )
    if not 0 <= tol < math.inf:
        raise ValueError("tol must be finite and non-negative")
    excluded = {tuple(sorted((a, b))) for a, b in exclude_pairs}
    if exclude_adjacent and hasattr(assembly, "adjacent_pairs"):
        excluded.update(tuple(sorted(pair)) for pair in assembly.adjacent_pairs())

    violations = []
    messages = []
    for pair in assembly.check_interferences(clearance_tol=min_clearance):
        a, b = pair.part_a, pair.part_b
        if tuple(sorted((a, b))) in excluded or any(
            (a.startswith(pa) and b.startswith(pb))
            or (a.startswith(pb) and b.startswith(pa))
            for pa, pb in exclude_prefixes
        ):
            continue
        if pair.overlap_volume > tol:
            detail = f"COLLISION overlap={pair.overlap_volume:g} mm³"
        elif pair.min_distance < min_clearance - tol:
            gap = (
                "TOUCHING gap=0"
                if pair.min_distance <= tol
                else f"gap={pair.min_distance:.4f}"
            )
            detail = f"{gap} mm (< {min_clearance:g} mm)"
        else:
            continue
        violations.append(pair)
        messages.append(f"{a}/{b}: {detail}")

    expect_custom(
        name or f"min_clearance_{min_clearance:g}mm",
        not violations,
        "; ".join(messages) or "No clearance violations",
        actual=min((pair.min_distance for pair in violations), default=0),
        expected=min_clearance,
        clearances=violations,
    )
    return violations
