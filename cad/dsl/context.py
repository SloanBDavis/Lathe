"""Per-build state, source tracking and measured model expectations."""

from __future__ import annotations

import inspect
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from cad.kernel.protocol import (
    EdgeId,
    FaceId,
    Interference,
    Kernel,
    KernelError,
    MeshOptions,
    ShapeId,
    Vec3,
)

_DSL_DIR = os.path.dirname(os.path.abspath(__file__))

if TYPE_CHECKING:
    from .assembly import Assembly
    from .part import Part


@dataclass(frozen=True)
class EntityProvenance:
    source: str
    features: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    op: str = ""


@dataclass(frozen=True)
class ExpectationRecord:
    name: str
    passed: bool
    message: str = ""
    actual: Any = None
    expected: Any = None
    clearances: tuple[Interference, ...] = ()


def _merge_ordered(first: Sequence[str], second: Sequence[str]) -> tuple[str, ...]:
    if not second:
        return tuple(dict.fromkeys(first)) if len(first) > 1 else tuple(first)
    if not first:
        return tuple(dict.fromkeys(second))
    return tuple(dict.fromkeys((*first, *second)))


def _normalize_tags(tags: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(tags, str):
        if not tags:
            raise ValueError("Tag must be a non-empty string")
        return (tags,)
    out: list[str] = []
    for item in tags:
        if not isinstance(item, str) or not item:
            raise ValueError("Tag must be a non-empty string")
        out.append(item)
    return tuple(out)


def _validate_feature_name(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError("Feature name must be a non-empty string")
    return name


@dataclass(frozen=True)
class _ProvNode:
    node_id: int
    shape_id: ShapeId
    kind: Literal["op", "overlay"]
    parent_node: int | None = None
    add_features: tuple[str, ...] = ()
    add_tags: tuple[str, ...] = ()
    self_prev: tuple[int, ...] = ()
    tool_prev: tuple[int, ...] = ()
    label: str = ""
    features: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    op: str = ""
    history: (
        Mapping[FaceId, tuple[FaceId, ...]]
        | Callable[[], Mapping[FaceId, tuple[FaceId, ...]] | None]
        | None
    ) = None


def _shape_face_ids(kernel: Kernel, shape: ShapeId) -> list[int]:
    fast_ids = getattr(kernel, "_face_ids", None)
    if fast_ids is not None:
        return fast_ids(shape)
    return [face.id for face in kernel.entities(shape, "face")]


def _edge_face_ids(kernel: Kernel, shape_id: ShapeId) -> dict[int, tuple[int, ...]]:
    """Build a batched edge_id -> tuple[face_id, ...] incidence map via Kernel protocol."""
    fast_fn = getattr(kernel, "_edge_face_ids", None)
    if fast_fn is not None:
        return fast_fn(shape_id)

    edges = kernel.entities(shape_id, "edge")
    if not edges:
        return {}
    face_ids = _shape_face_ids(kernel, shape_id)
    if not face_ids:
        return {e.id: () for e in edges}

    # Build incidence by inverting face_edges() (one call per face, avoiding
    # per-edge ancestor-map rebuilds while staying 100% kernel-agnostic).
    inc_lists: dict[int, list[int]] = {e.id: [] for e in edges}
    unsupported = False
    for fid in face_ids:
        try:
            f_edges = kernel.face_edges(shape_id, FaceId(fid))
        except KernelError as exc:
            if exc.code == "UNSUPPORTED_OP":
                unsupported = True
                break
            raise
        for edge in f_edges:
            bucket = inc_lists.get(edge.id)
            if bucket is not None and fid not in bucket:
                bucket.append(fid)

    if not unsupported:
        return {eid: tuple(fids) for eid, fids in inc_lists.items()}

    # Fallback for kernels that expose internal edge->(face_a, face_b) tuples
    # (e.g. faceted backends without B-Rep face_edges queries).
    edge_table = getattr(kernel, "_edges", None)
    if isinstance(edge_table, Mapping):
        incidence: dict[int, tuple[int, ...]] = {}
        for edge in edges:
            entry = edge_table.get(edge.id)
            if isinstance(entry, tuple) and len(entry) >= 4:
                face_a, face_b = entry[2], entry[3]
                fa_id = getattr(face_a, "id", None)
                fb_id = getattr(face_b, "id", None)
                if isinstance(fa_id, int) and isinstance(fb_id, int):
                    incidence[edge.id] = (
                        (fa_id,) if fa_id == fb_id else (fa_id, fb_id)
                    )
                    continue
            incidence[edge.id] = ()
        return incidence

    # Final fallback: per-edge kernel.edge_faces().
    incidence = {}
    for edge in edges:
        try:
            faces = kernel.edge_faces(shape_id, EdgeId(edge.id))
        except KernelError as exc:
            if exc.code == "UNSUPPORTED_OP":
                return {}
            raise
        incidence[edge.id] = tuple(f.id for f in faces)
    return incidence


def _merge_tool_provenance(
    tool_prov: EntityProvenance,
    label: str,
    features: tuple[str, ...],
    tags: tuple[str, ...],
    op: str,
) -> EntityProvenance:
    merged_features = _merge_ordered(tool_prov.features, features)
    merged_tags = _merge_ordered(tool_prov.tags, tags)
    source = label if (not tool_prov.features and features) else (tool_prov.source or label)
    return EntityProvenance(
        source=source,
        features=merged_features,
        tags=merged_tags,
        op=tool_prov.op or op,
    )


@dataclass
class ProvenanceTracker:
    labels: dict[ShapeId, dict[int, str]] = field(default_factory=dict)
    signatures: dict[ShapeId, dict[str, str]] = field(default_factory=dict)
    _nodes: dict[int, _ProvNode] = field(default_factory=dict)
    _latest: dict[ShapeId, int] = field(default_factory=dict)
    _resolved_info: dict[int, dict[int, EntityProvenance]] = field(default_factory=dict)
    _resolved_sigs: dict[int, dict[str, EntityProvenance]] = field(default_factory=dict)
    _next_node_id: int = 1
    _kernel: Kernel | None = field(default=None, repr=False)

    def _alloc_node_id(self) -> int:
        nid = self._next_node_id
        self._next_node_id += 1
        return nid

    def _resolve_prev_node_ids(
        self,
        shape_ids: Sequence[ShapeId],
        prov_ids: Sequence[int | None],
    ) -> tuple[int, ...]:
        resolved: list[int] = []
        for i, sid in enumerate(shape_ids):
            pid = prov_ids[i] if i < len(prov_ids) else None
            if pid is None:
                pid = self._latest.get(sid)
            if pid is not None and pid in self._nodes:
                resolved.append(pid)
        return tuple(resolved)

    def _cache_node_result(
        self,
        node_id: int,
        shape: ShapeId,
        faces: dict[int, EntityProvenance],
        sigs: dict[str, EntityProvenance] | None = None,
    ) -> None:
        self._resolved_info[node_id] = faces
        if sigs is not None:
            self._resolved_sigs[node_id] = sigs
        if self._latest.get(shape) == node_id:
            self.labels[shape] = {fid: ep.source for fid, ep in faces.items()}
            if sigs is not None:
                self.signatures[shape] = {k: ep.source for k, ep in sigs.items()}

    def _record_eager(
        self,
        kernel: Kernel,
        node: _ProvNode,
        history: Mapping[FaceId, tuple[FaceId, ...]] | None,
    ) -> None:
        for prev_id in (*node.self_prev, *node.tool_prev):
            if prev_id not in self._resolved_info:
                self._resolve_node(prev_id)
            if (
                history is None
                and prev_id not in self._resolved_sigs
                and prev_id in self._resolved_info
            ):
                prev_node = self._nodes[prev_id]
                prev_info = self._resolved_info[prev_id]
                self._resolved_sigs[prev_id] = {
                    face.signature: prev_info[face.id]
                    for face in kernel.entities(prev_node.shape_id, "face")
                    if face.signature and face.id in prev_info
                }

        self_by_id = {
            fid: ep
            for pid in node.self_prev
            for fid, ep in self._resolved_info.get(pid, {}).items()
        }
        tool_by_id = {
            fid: ep
            for pid in node.tool_prev
            for fid, ep in self._resolved_info.get(pid, {}).items()
        }
        self_by_sig = {
            k: ep
            for pid in node.self_prev
            for k, ep in self._resolved_sigs.get(pid, {}).items()
        }
        tool_by_sig = {
            k: ep
            for pid in node.tool_prev
            for k, ep in self._resolved_sigs.get(pid, {}).items()
        }
        default_ep = EntityProvenance(
            source=node.label,
            features=node.features,
            tags=node.tags,
            op=node.op,
        )

        faces: dict[int, EntityProvenance] = {}
        sigs: dict[str, EntityProvenance] = {}
        for face in kernel.entities(node.shape_id, "face"):
            if history is None:
                if face.signature and face.signature in self_by_sig:
                    ep = self_by_sig[face.signature]
                elif face.signature and face.signature in tool_by_sig:
                    ep = _merge_tool_provenance(
                        tool_by_sig[face.signature],
                        node.label,
                        node.features,
                        node.tags,
                        node.op,
                    )
                else:
                    ep = default_ep
            else:
                ep = self._pick_face_provenance(
                    face.id,
                    history.get(face.id, ()),
                    self_by_id,
                    tool_by_id,
                    default_ep,
                    node,
                )
            faces[face.id] = ep
            if face.signature:
                sigs[face.signature] = ep
        self._cache_node_result(node.node_id, node.shape_id, faces, sigs)

    def _pick_face_provenance(
        self,
        fid: int,
        parents: tuple[FaceId, ...],
        self_by_id: dict[int, EntityProvenance],
        tool_by_id: dict[int, EntityProvenance],
        default_ep: EntityProvenance,
        node: _ProvNode,
    ) -> EntityProvenance:
        if len(parents) == 1:
            pid = parents[0]
            if pid in self_by_id and pid not in tool_by_id:
                return self_by_id[pid]
            if pid in tool_by_id and pid not in self_by_id:
                return _merge_tool_provenance(
                    tool_by_id[pid],
                    node.label,
                    node.features,
                    node.tags,
                    node.op,
                )
            if pid in self_by_id:
                return self_by_id[pid]
            return default_ep
        if not parents:
            if fid in self_by_id and fid not in tool_by_id:
                return self_by_id[fid]
            if fid in tool_by_id and fid not in self_by_id:
                return _merge_tool_provenance(
                    tool_by_id[fid],
                    node.label,
                    node.features,
                    node.tags,
                    node.op,
                )
            if fid in self_by_id:
                return self_by_id[fid]
            return default_ep
        # Multi-parent face (len(parents) >= 2).
        # For heal() without explicit active feature/tag wrapper, preserve shared
        # provenance when all unified faces share identical identity.
        if node.op == "heal" and not node.features and not node.tags:
            parent_eps = [self_by_id[p] for p in parents if p in self_by_id]
            if len(parent_eps) == len(parents) and len(set(parent_eps)) == 1:
                return parent_eps[0]
        # For booleans where multiple faces merged or coplanar faces overlapped:
        if node.tool_prev:
            in_self = [self_by_id[p] for p in parents if p in self_by_id]
            in_tool = [tool_by_id[p] for p in parents if p in tool_by_id]
            # Coplanar overlap between self and tool (or unified self faces):
            # the face already belonged to self, so retain self's provenance.
            if in_self and len(set(in_self)) == 1:
                return in_self[0]
            if in_self and node.op == "cut":
                # Mixed stock ancestry cannot establish a tool identity.
                return EntityProvenance(source=node.label)
            if in_tool and not in_self:
                base_features = tuple(
                    dict.fromkeys(f for ep in in_tool for f in ep.features)
                )
                base_tags = tuple(
                    dict.fromkeys(t for ep in in_tool for t in ep.tags)
                )
                return EntityProvenance(
                    source=node.label,
                    features=_merge_ordered(base_features, node.features),
                    tags=_merge_ordered(base_tags, node.tags),
                    op=node.op,
                )
        return default_ep

    def record(
        self,
        kernel: Kernel,
        shape: ShapeId,
        previous: Sequence[ShapeId],
        label: str,
        *,
        tools: Sequence[ShapeId] = (),
        features: Sequence[str] = (),
        tags: Sequence[str] = (),
        op: str = "",
        self_prov_ids: Sequence[int | None] = (),
        tool_prov_ids: Sequence[int | None] = (),
    ) -> int:
        self._kernel = kernel
        self_prev = self._resolve_prev_node_ids(previous, self_prov_ids)
        tool_prev = self._resolve_prev_node_ids(tools, tool_prov_ids)
        feat_tuple = tuple(dict.fromkeys(features)) if features else ()
        tag_tuple = tuple(dict.fromkeys(tags)) if tags else ()

        # Identity rigid transforms can return the same ShapeId; keep prior provenance.
        if (
            not tool_prev
            and not tools
            and len(previous) == 1
            and shape == previous[0]
            and len(self_prev) == 1
        ):
            self._latest[shape] = self_prev[0]
            return self_prev[0]

        if not kernel.capabilities().op_history:
            nid = self._alloc_node_id()
            node = _ProvNode(
                node_id=nid,
                shape_id=shape,
                kind="op",
                self_prev=self_prev,
                tool_prev=tool_prev,
                label=label,
                features=feat_tuple,
                tags=tag_tuple,
                op=op,
                history=None,
            )
            self._nodes[nid] = node
            self._latest[shape] = nid
            lineage = getattr(kernel, "_facet_history", None)
            self._record_eager(kernel, node, lineage(shape) if lineage else None)
            return nid

        lazy_getter = getattr(kernel, "_take_lazy_history", None)
        history = (
            lazy_getter() if lazy_getter is not None else kernel.last_face_history()
        )
        nid = self._alloc_node_id()
        node = _ProvNode(
            node_id=nid,
            shape_id=shape,
            kind="op",
            self_prev=self_prev,
            tool_prev=tool_prev,
            label=label,
            features=feat_tuple,
            tags=tag_tuple,
            op=op,
            history=history,
        )
        self._nodes[nid] = node
        self._latest[shape] = nid

        if (self_prev or tool_prev) and history is None:
            self._record_eager(kernel, node, None)
            return nid

        # Register face handles eagerly (O(F), no geometry evaluation) to preserve
        # deterministic FaceId allocation order across builds without eager descriptors.
        register_faces = getattr(kernel, "_face_ids", None)
        if register_faces is not None:
            register_faces(shape)
        return nid

    def bind(self, kernel: Kernel, shape: ShapeId) -> int:
        """Bind a raw handle to the geometry before any branch-local overlays."""
        node = self._latest.get(shape)
        while node is not None and self._nodes[node].kind == "overlay":
            parent = self._nodes[node].parent_node
            if parent is None:
                break
            node = parent
        return node if node is not None else self.add_overlay(kernel, shape)

    def add_overlay(
        self,
        kernel: Kernel,
        shape: ShapeId,
        *,
        features: Sequence[str] = (),
        tags: Sequence[str] = (),
        prov_id: int | None = None,
    ) -> int:
        self._kernel = kernel
        parent = prov_id if (prov_id is not None and prov_id in self._nodes) else self._latest.get(shape)
        add_features = tuple(dict.fromkeys(features))
        add_tags = tuple(dict.fromkeys(tags))
        if not add_features and not add_tags and parent is not None:
            return parent
        nid = self._alloc_node_id()
        node = _ProvNode(
            node_id=nid,
            shape_id=shape,
            kind="overlay",
            parent_node=parent,
            add_features=add_features,
            add_tags=add_tags,
        )
        self._nodes[nid] = node
        self._latest[shape] = nid
        if not kernel.capabilities().op_history:
            self._resolve_node(nid)
        return nid

    def _resolve_node(self, target_id: int) -> dict[int, EntityProvenance]:
        if target_id in self._resolved_info:
            return self._resolved_info[target_id]
        if target_id not in self._nodes or self._kernel is None:
            return {}

        stack: list[tuple[int, bool]] = [(target_id, False)]
        visited: set[int] = set()
        while stack:
            nid, ready = stack.pop()
            if nid in self._resolved_info:
                continue
            node = self._nodes.get(nid)
            if node is None:
                continue
            if not ready:
                if nid in visited:
                    continue
                visited.add(nid)
                stack.append((nid, True))
                deps = (
                    (node.parent_node,)
                    if node.kind == "overlay" and node.parent_node is not None
                    else (*node.self_prev, *node.tool_prev)
                )
                for dep in deps:
                    if (
                        dep not in self._resolved_info
                        and dep in self._nodes
                        and dep not in visited
                    ):
                        stack.append((dep, False))
                continue

            if node.kind == "overlay":
                parent_map = (
                    self._resolved_info.get(node.parent_node, {})
                    if node.parent_node is not None
                    else {}
                )
                if parent_map:
                    faces = {
                        fid: EntityProvenance(
                            source=ep.source,
                            features=_merge_ordered(ep.features, node.add_features),
                            tags=_merge_ordered(ep.tags, node.add_tags),
                            op=ep.op,
                        )
                        for fid, ep in parent_map.items()
                    }
                else:
                    face_ids = _shape_face_ids(self._kernel, node.shape_id)
                    base_ep = EntityProvenance(
                        source="",
                        features=node.add_features,
                        tags=node.add_tags,
                        op="",
                    )
                    faces = dict.fromkeys(face_ids, base_ep)
                parent_sigs = (
                    self._resolved_sigs.get(node.parent_node)
                    if node.parent_node is not None
                    else None
                )
                sigs = (
                    {
                        k: EntityProvenance(
                            source=ep.source,
                            features=_merge_ordered(ep.features, node.add_features),
                            tags=_merge_ordered(ep.tags, node.add_tags),
                            op=ep.op,
                        )
                        for k, ep in parent_sigs.items()
                    }
                    if parent_sigs is not None
                    else None
                )
                self._cache_node_result(nid, node.shape_id, faces, sigs)
                continue

            face_ids = _shape_face_ids(self._kernel, node.shape_id)
            default_ep = EntityProvenance(
                source=node.label,
                features=node.features,
                tags=node.tags,
                op=node.op,
            )
            if not node.self_prev and not node.tool_prev:
                faces = dict.fromkeys(face_ids, default_ep)
                self._cache_node_result(nid, node.shape_id, faces)
                continue

            self_by_id = {
                fid: ep
                for pid in node.self_prev
                for fid, ep in self._resolved_info.get(pid, {}).items()
            }
            tool_by_id = {
                fid: ep
                for pid in node.tool_prev
                for fid, ep in self._resolved_info.get(pid, {}).items()
            }
            history = node.history() if callable(node.history) else node.history
            faces = {}
            if history is None:
                for fid in face_ids:
                    faces[fid] = self._pick_face_provenance(
                        fid, (), self_by_id, tool_by_id, default_ep, node
                    )
            else:
                for fid in face_ids:
                    faces[fid] = self._pick_face_provenance(
                        fid,
                        history.get(fid, ()),
                        self_by_id,
                        tool_by_id,
                        default_ep,
                        node,
                    )
            self._cache_node_result(nid, node.shape_id, faces)

        return self._resolved_info.get(target_id, {})

    def resolve_info(
        self, shape: ShapeId, *, prov_id: int | None = None
    ) -> dict[int, EntityProvenance]:
        nid = prov_id if (prov_id is not None and prov_id in self._nodes) else self._latest.get(shape)
        if nid is None:
            return {}
        return self._resolve_node(nid)

    def resolve(
        self, shape: ShapeId, *, prov_id: int | None = None
    ) -> dict[int, str]:
        if prov_id is None and shape in self.labels:
            return self.labels[shape]
        info = self.resolve_info(shape, prov_id=prov_id)
        if not info:
            return {}
        result = {fid: ep.source for fid, ep in info.items()}
        if prov_id is None or self._latest.get(shape) == prov_id:
            self.labels[shape] = result
        return result


@dataclass
class BuildContext:
    kernel: Kernel
    provenance: ProvenanceTracker = field(default_factory=ProvenanceTracker)
    expectations: list[ExpectationRecord] = field(default_factory=list)
    feature_stack: list[str] = field(default_factory=list)
    tag_stack: list[str] = field(default_factory=list)
    model_file: str | None = None
    prototype_options: MeshOptions | None = None
    named_parts: dict[str, Part] = field(default_factory=dict)

    _interference_cache: dict[
        tuple[tuple[tuple[str, int], ...], float], list[Interference]
    ] = field(default_factory=dict)
    _pair_cache: dict[tuple[int, int], list[Interference]] = field(default_factory=dict)
    _edge_incidence_cache: dict[ShapeId, dict[int, tuple[int, ...]]] = field(
        default_factory=dict
    )

    def check_interferences(
        self, parts: Mapping[str, ShapeId], clearance_tol: float = 0.0
    ) -> list[Interference]:
        signature = tuple((name, int(sid)) for name, sid in parts.items())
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
        *,
        tool_shape_ids: Sequence[ShapeId] = (),
        self_prov_ids: Sequence[int | None] = (),
        tool_prov_ids: Sequence[int | None] = (),
    ) -> int:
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
        return self.provenance.record(
            self.kernel,
            shape_id,
            prev_shape_ids,
            location,
            tools=tool_shape_ids,
            features=self.feature_stack,
            tags=self.tag_stack,
            op=op_name,
            self_prov_ids=self_prov_ids,
            tool_prov_ids=tool_prov_ids,
        )

    def add_tags(
        self,
        shape_id: ShapeId,
        tags: Sequence[str],
        *,
        prov_id: int | None = None,
    ) -> int:
        norm = _normalize_tags(tags)
        return self.provenance.add_overlay(
            self.kernel, shape_id, tags=norm, prov_id=prov_id
        )

    def add_feature(
        self,
        shape_id: ShapeId,
        name: str,
        *,
        prov_id: int | None = None,
    ) -> int:
        feat = _validate_feature_name(name)
        return self.provenance.add_overlay(
            self.kernel, shape_id, features=(feat,), prov_id=prov_id
        )

    def _edge_face_ids(self, shape_id: ShapeId) -> dict[int, tuple[int, ...]]:
        cached = self._edge_incidence_cache.get(shape_id)
        if cached is not None:
            return cached
        incidence = _edge_face_ids(self.kernel, shape_id)
        self._edge_incidence_cache[shape_id] = incidence
        return incidence

    def face_provenance(
        self, shape_id: ShapeId, *, prov_id: int | None = None
    ) -> dict[int, str]:
        return self.provenance.resolve(shape_id, prov_id=prov_id).copy()

    def face_provenance_info(
        self, shape_id: ShapeId, *, prov_id: int | None = None
    ) -> dict[int, EntityProvenance]:
        return self.provenance.resolve_info(shape_id, prov_id=prov_id).copy()

    def edge_provenance_info(
        self, shape_id: ShapeId, *, prov_id: int | None = None
    ) -> dict[int, EntityProvenance]:
        face_info = self.provenance.resolve_info(shape_id, prov_id=prov_id)
        if not face_info:
            return {}
        incidence = self._edge_face_ids(shape_id)
        if not incidence:
            return {}
        result: dict[int, EntityProvenance] = {}
        for eid, fids in incidence.items():
            inc_provs = [face_info[fid] for fid in fids if fid in face_info]
            if not inc_provs:
                continue
            if len(inc_provs) == 1:
                result[eid] = inc_provs[0]
                continue
            first = inc_provs[0]
            if all(ep == first for ep in inc_provs[1:]):
                result[eid] = first
                continue
            sources = tuple(dict.fromkeys(ep.source for ep in inc_provs if ep.source))
            features = tuple(dict.fromkeys(f for ep in inc_provs for f in ep.features))
            tags = tuple(dict.fromkeys(t for ep in inc_provs for t in ep.tags))
            ops = tuple(dict.fromkeys(ep.op for ep in inc_provs if ep.op))
            result[eid] = EntityProvenance(
                source=", ".join(sources),
                features=features,
                tags=tags,
                op=ops[0] if len(ops) == 1 else "",
            )
        return result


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
def feature(name: str, *, tags: Sequence[str] = ()) -> Iterator[None]:
    feat = _validate_feature_name(name)
    norm_tags = _normalize_tags(tags) if tags else ()
    ctx = current_context()
    ctx.feature_stack.append(feat)
    if norm_tags:
        ctx.tag_stack.extend(norm_tags)
    try:
        yield
    finally:
        ctx.feature_stack.pop()
        if norm_tags:
            del ctx.tag_stack[-len(norm_tags) :]


@contextmanager
def tag(*tags: str) -> Iterator[None]:
    norm_tags = _normalize_tags(tags) if tags else ()
    ctx = current_context()
    if norm_tags:
        ctx.tag_stack.extend(norm_tags)
    try:
        yield
    finally:
        if norm_tags:
            del ctx.tag_stack[-len(norm_tags) :]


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
