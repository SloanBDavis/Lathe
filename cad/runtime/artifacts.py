"""Content-addressed build outputs in kernel coordinates (mm, Z up)."""

import hashlib
import json
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pydantic_core
from pydantic import ValidationError

from cad.kernel.protocol import EntityDescriptor, Tessellation, Vec3

from .models import BuildReport, PickMap

PALETTE = (
    (0.50, 0.65, 0.77),
    (0.65, 0.73, 0.76),
    (0.41, 0.59, 0.61),
    (0.69, 0.60, 0.48),
)


# Bump whenever entity ID allocation, geometry semantics, or pick-map format changes
# so pre-upgrade cached artifacts cannot collide with fresh inspection/highlights.
ARTIFACT_CACHE_VERSION = 3


def compute_content_hash(
    model_source: str,
    params_override: dict[str, Any] | None,
    kernel_name: str,
    extra_files: Mapping[str, bytes] | None = None,
    *,
    cache_version: int = ARTIFACT_CACHE_VERSION,
) -> str:
    files = {
        name: hashlib.sha256(data).hexdigest()
        for name, data in (extra_files or {}).items()
    }
    payload = json.dumps(
        [cache_version, model_source, params_override or {}, kernel_name, files],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class CacheManager:
    def __init__(self, root: Path | None = None):
        self.root = root if root is not None else Path.cwd() / ".cad-cache"

    def _entry(self, content_hash: str) -> Path:
        if (
            not content_hash
            or content_hash == ".."
            or Path(content_hash).name != content_hash
        ):
            raise ValueError("Expected a single cache key")
        return self.root / content_hash

    def entry_dir(self, content_hash: str) -> Path:
        path = self._entry(content_hash)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def has_valid_build(self, content_hash: str) -> bool:
        path = self._entry(content_hash)
        return (path / "build_report.json").is_file() and (path / "model.glb").is_file()

    def load_report(self, content_hash: str) -> BuildReport | None:
        try:
            return BuildReport.model_validate_json(
                (self._entry(content_hash) / "build_report.json").read_bytes()
            )
        except (FileNotFoundError, ValidationError):
            return None

    def save_report(self, content_hash: str, report: BuildReport) -> Path:
        path = self.entry_dir(content_hash) / "build_report.json"
        path.write_text(report.model_dump_json(), encoding="utf-8")
        return path


def write_glb(
    bodies: Sequence[tuple[str, Tessellation, Vec3 | None]], output_path: Path
) -> Path:
    """Pack raw arrays directly so no exporter can renumber vertices or faces."""
    binary = bytearray()
    views, accessors, nodes, meshes, materials = [], [], [], [], []

    def append_array(data, *, indices=False, bounds=False):
        array = np.asarray(data, dtype="<u4" if indices else "<f4")
        index = len(views)
        views.append(
            {
                "buffer": 0,
                "byteOffset": len(binary),
                "byteLength": array.nbytes,
                "target": 34963 if indices else 34962,
            }
        )
        binary.extend(array.tobytes())
        accessor = {
            "bufferView": index,
            "componentType": 5125 if indices else 5126,
            "count": array.size if indices else len(array),
            "type": "SCALAR" if indices else "VEC3",
        }
        if bounds:
            accessor.update(
                min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist()
            )
        accessors.append(accessor)
        return index

    for i, (name, mesh, color) in enumerate(bodies):
        attributes = {
            "POSITION": append_array(mesh.positions, bounds=True),
            "NORMAL": append_array(mesh.normals),
        }
        primitive = {
            "attributes": attributes,
            "indices": append_array(mesh.indices, indices=True),
            "material": i,
            "mode": 4,
        }
        meshes.append({"name": name, "primitives": [primitive]})
        nodes.append({"name": name, "mesh": i})
        rgba = list(
            map(float, color if color is not None else PALETTE[i % len(PALETTE)])
        )
        if len(rgba) == 3:
            rgba.append(1.0)
        materials.append(
            {
                "pbrMetallicRoughness": {
                    "baseColorFactor": rgba,
                    "metallicFactor": 0.25,
                    "roughnessFactor": 0.55,
                },
                "alphaMode": "BLEND" if rgba[3] < 1 else "OPAQUE",
            }
        )

    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    metadata = json.dumps(document, separators=(",", ":"), allow_nan=False).encode()
    metadata += b" " * (-len(metadata) % 4)
    # Each BIN array consists of 32-bit components, already aligned to four bytes.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, 28 + len(metadata) + len(binary)))
        out.write(struct.pack("<I4s", len(metadata), b"JSON"))
        out.write(metadata)
        out.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        out.write(binary)
    return output_path


def write_pick_map(
    bodies: Sequence[
        tuple[str, Tessellation, Mapping[int, Any]]
        | tuple[str, Tessellation, Mapping[int, Any], Mapping[int, Any]]
    ],
    content_hash: str,
    output_path: Path,
    *,
    return_model: bool = True,
) -> PickMap | None:
    def entity_dict(
        entity: EntityDescriptor, provenance: Mapping[int, Any]
    ) -> dict[str, Any]:
        entry = provenance.get(entity.id)
        prov_source: str | None = None
        features: list[str] = []
        tags: list[str] = []
        if isinstance(entry, str):
            prov_source = entry
        elif entry is not None:
            prov_source = getattr(entry, "source", None) or None
            raw_features = getattr(entry, "features", ())
            if raw_features:
                features = list(raw_features)
            raw_tags = getattr(entry, "tags", ())
            if raw_tags:
                tags = list(raw_tags)
        return {
            "id": int(entity.id),
            "kind": entity.kind,
            "geom_type": entity.geom_type,
            "bbox": {
                "min_pt": [float(v) for v in entity.bbox.min_pt],
                "max_pt": [float(v) for v in entity.bbox.max_pt],
            },
            "centroid": [float(v) for v in entity.centroid],
            "area_or_length": float(entity.area_or_length),
            "normal_or_axis": (
                [float(v) for v in entity.normal_or_axis]
                if entity.normal_or_axis is not None
                else None
            ),
            "radius": float(entity.radius) if entity.radius is not None else None,
            "signature": entity.signature,
            "provenance": prov_source,
            "features": features,
            "tags": tags,
        }

    pick_bodies: list[dict[str, Any]] = []
    for i, item in enumerate(bodies):
        if len(item) == 4:
            name, mesh, face_prov, edge_prov = item
        else:
            name, mesh, face_prov = item
            edge_prov = face_prov
        pick_bodies.append(
            {
                "name": name,
                "mesh_index": i,
                "face_tri_ranges": mesh.face_tri_ranges.tolist(),
                "edge_seg_ranges": mesh.edge_seg_ranges.tolist(),
                "edge_positions": mesh.edge_positions.ravel().tolist(),
                "faces": [entity_dict(face, face_prov) for face in mesh.faces],
                "edges": [entity_dict(edge, edge_prov) for edge in mesh.edges],
            }
        )

    payload = {
        "version": "1.0",
        "content_hash": content_hash,
        "bodies": pick_bodies,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(pydantic_core.to_json(payload))
    if not return_model:
        return None
    return PickMap.model_validate(payload)
