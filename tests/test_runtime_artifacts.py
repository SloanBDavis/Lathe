import json
import struct
from dataclasses import replace

import numpy as np
import pytest
import trimesh
from pydantic import ValidationError

from cad.kernel.protocol import BBox, EntityDescriptor, Tessellation
from cad.runtime.artifacts import (
    CacheManager,
    compute_content_hash,
    write_glb,
    write_pick_map,
)
from cad.runtime.models import BuildReport, PickMap, SelectionContext


def box(offset=0):
    points = np.array(
        [
            [0, 0, 0],
            [3, 0, 0],
            [3, 2, 0],
            [0, 2, 0],
            [0, 0, 1],
            [3, 0, 1],
            [3, 2, 1],
            [0, 2, 1],
        ],
        np.float32,
    )
    points[:, 0] += offset
    quads = np.array(
        [
            [0, 1, 5, 4],
            [4, 5, 6, 7],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
            [3, 2, 1, 0],
        ]
    )
    segments = np.array(
        [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ]
    )

    def descriptor(i, kind, vertices):
        pts = points[vertices]
        bounds = BBox(tuple(pts.min(axis=0)), tuple(pts.max(axis=0)))
        measure = np.linalg.norm(pts[1] - pts[0])
        if kind == "face":
            measure *= np.linalg.norm(pts[3] - pts[0])
        return EntityDescriptor(
            i,
            kind,
            "plane" if kind == "face" else "line",
            bounds,
            bounds.center,
            float(measure),
            signature=f"sig{i}",
        )

    return Tessellation(
        points,
        np.tile(np.array([0, 0, 1], np.float32), (8, 1)),
        quads[:, [0, 1, 2, 2, 3, 0]].reshape(-1, 3).astype(np.uint32),
        points[segments].reshape(-1, 3),
        np.array([[2 * i, 2] for i in range(6)], np.uint32),
        np.array([[i, 1] for i in range(12)], np.uint32),
        tuple(descriptor(i, "face", row) for i, row in enumerate(quads, 10)),
        tuple(descriptor(i, "edge", row) for i, row in enumerate(segments, 50)),
    )


def test_cache_and_models(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    key = compute_content_hash(
        "src", {"b": 1, "a": 2}, "kernel", {"z": b"z", "a": b"a"}
    )
    assert len(key) == 16 and int(key, 16) >= 0
    assert key == compute_content_hash(
        "src", {"a": 2, "b": 1}, "kernel", {"a": b"a", "z": b"z"}
    )
    assert key != compute_content_hash(
        "src", {"a": 2, "b": 1}, "kernel", {"a": b"a", "z": b"x"}
    )
    report = BuildReport(
        ok=True,
        stage_reached=3,
        kernel="kernel",
        model_path="model.py",
        content_hash=key,
        build_time_ms=12,
        params_values={"b": 1, "a": 2},
        params_schema={"type": "object"},
        bodies=[],
        interferences=[],
        assertions=[{"name": "mass", "passed": True, "message": "OK", "actual": 6}],
        sweep={
            "ran": True,
            "passed": True,
            "samples": [{"label": "mid", "params": {}, "ok": True, "valid": True}],
        },
        artifacts={"glb": "model.glb"},
    )
    cache = CacheManager()
    assert cache.load_report(key) is None
    path = cache.save_report(key, report)
    assert path == tmp_path / ".cad-cache" / key / "build_report.json"
    assert cache.load_report(key) == report
    assert not cache.has_valid_build(key)
    write_glb([("part", box(), None)], cache.entry_dir(key) / "model.glb")
    assert cache.has_valid_build(key)
    selection = SelectionContext(
        body="part",
        kind="face",
        entity_id=10,
        face_signature="sig10",
        geom_type="plane",
        hit_point=(1, 0, 0.5),
        provenance="model.py:42",
    )
    for model in (selection, report):
        assert (
            type(model).model_validate(json.loads(json.dumps(model.model_dump())))
            == model
        )
    with pytest.raises(ValidationError):
        BuildReport.model_validate(report.model_dump() | {"stage_reached": 4})
    with pytest.raises(ValidationError):
        SelectionContext.model_validate(selection.model_dump() | {"kind": "vertex"})


def test_order_and_pick_map(tmp_path):
    bodies = [("zinc", box(), (0.3, 0.5, 0.6)), ("alloy", box(5), None)]
    glb = write_glb(bodies, tmp_path / "model.glb")
    data = glb.read_bytes()
    magic, version, length, size, chunk = struct.unpack_from("<4sIII4s", data)
    assert (magic, version, length, chunk) == (b"glTF", 2, len(data), b"JSON")
    meta = json.loads(data[20 : 20 + size])
    assert meta["asset"]["version"] == "2.0"
    assert [node["name"] for node in meta["nodes"]] == ["zinc", "alloy"]
    assert meta["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] == [
        0.3,
        0.5,
        0.6,
        1,
    ]
    scene = trimesh.load(glb, process=False)
    path = tmp_path / "pick_map.json"
    pick = write_pick_map(
        [(name, m, {10: "model.py:42", 50: "model.py:43"}) for name, m, _ in bodies],
        "abc",
        path,
    )
    assert PickMap.model_validate(json.loads(path.read_bytes())) == pick
    assert list(scene.geometry) == ["zinc", "alloy"]
    for i, (name, m, _) in enumerate(bodies):
        mesh = scene.geometry[name]
        np.testing.assert_array_equal(mesh.vertices, m.positions)
        np.testing.assert_array_equal(mesh.faces, m.indices)
        body = pick.bodies[i]
        assert (body.mesh_index, body.name) == (i, name)
        assert body.faces[0].provenance == "model.py:42"
        assert body.faces[0].signature == "sig10"
        assert body.edges[0].provenance == "model.py:43"
        assert body.edge_positions == m.edge_positions.ravel().tolist()
        assert body.edge_seg_ranges == m.edge_seg_ranges.tolist()
        assert body.face_tri_ranges == m.face_tri_ranges.tolist()
        for start, count in body.face_tri_ranges:
            np.testing.assert_array_equal(
                mesh.triangles[start : start + count],
                m.positions[m.indices[start : start + count]],
            )


def test_glb_preserves_coincident_vertices_and_repeated_triangles(tmp_path):
    mesh = box()
    indices = mesh.indices[[5, 0, 5, 2]].copy()
    points = np.vstack([mesh.positions, mesh.positions[indices[3, 0]]])
    indices[3, 0] = len(points) - 1
    mesh = replace(
        mesh,
        positions=points,
        indices=indices,
        normals=np.vstack([mesh.normals, mesh.normals[0]]),
    )
    path = write_glb([("raw", mesh, None)], tmp_path / "raw.glb")
    loaded = trimesh.load(path, process=False).geometry["raw"]
    np.testing.assert_array_equal(loaded.vertices, points)
    np.testing.assert_array_equal(loaded.faces, indices)
