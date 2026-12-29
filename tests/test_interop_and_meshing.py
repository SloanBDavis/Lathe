"""Tests for T026: multi-format CAD interop, XCAF AP242 metadata, and adaptive meshing."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from OCP.IGESControl import IGESControl_Controller, IGESControl_Writer
from OCP.Interface import Interface_Static

from cad.dsl import (
    AL_6061,
    STEEL_304,
    Assembly,
    ImportedPartInfo,
    MeshOptions,
    Part,
    Plane,
    build_context,
    mat4_identity,
    mat4_translate,
)
from cad.kernel import get_kernel
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import KernelError
from cad.runtime import _worker
from cad.runtime.sandbox import BuildOptions, build_model, export_model

REPO_ROOT = Path(__file__).resolve().parents[1]

MULTI_FORMAT_MODEL = """\
from cad.dsl import AL_6061, STEEL_304, Assembly, Param, Params, Part


class PARAMS(Params):
    radius = Param(10.0, min=5.0, max=20.0, unit="mm")


def build(p: PARAMS) -> Assembly:
    housing = (
        Part.cylinder(p.radius, 12.0)
        .cut(Part.cylinder(p.radius * 0.4, 12.0))
        .with_material(AL_6061)
    )
    pin = (
        Part.cylinder(3.0, 16.0)
        .translate(p.radius + 8.0, 0.0, 0.0)
        .with_material(STEEL_304)
    )
    return (
        Assembly("gear_mount")
        .add("housing", housing, color=(0.75, 0.78, 0.82))
        .add("pin", pin, color=(0.45, 0.48, 0.52), group="hardware")
    )
"""


def _cad_command(*args: str) -> list[str]:
    cad_bin = Path(sys.executable).parent / "cad"
    if cad_bin.is_file():
        return [str(cad_bin), *args]
    return [sys.executable, "-m", "cad.cli", *args]


def _run_cad(*args: str, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _cad_command(*args),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _scene_triangle_count(loaded: trimesh.Trimesh | trimesh.Scene) -> int:
    if isinstance(loaded, trimesh.Trimesh):
        return len(loaded.faces)
    return sum(len(g.faces) for g in loaded.geometry.values())


@pytest.fixture
def k():
    kernel = OcctKernel()
    yield kernel
    kernel.close()


# ---------------------------------------------------------------------------
# 1. Protocol Dataclasses & Capabilities
# ---------------------------------------------------------------------------


def test_mesh_options_and_imported_part_info_frozen() -> None:
    opts = MeshOptions()
    assert opts.linear_deflection == 0.05
    assert opts.angular_deflection == 0.25
    assert opts.relative is False
    assert opts.in_parallel is True
    assert opts.min_size is None
    assert opts.interior_deflection is None
    assert opts.control_surface_deflection is True
    assert opts.force_face_deflection is False
    with pytest.raises(FrozenInstanceError):
        opts.linear_deflection = 0.1  # type: ignore[misc]

    info = ImportedPartInfo(name="body", shape_id=1)  # type: ignore[arg-type]
    assert info.color is None
    assert info.material_name is None
    assert info.density_g_cm3 is None
    assert info.group is None
    with pytest.raises(FrozenInstanceError):
        info.name = "other"  # type: ignore[misc]


def test_kernel_capabilities_interop_flags(k: OcctKernel) -> None:
    occt_caps = k.capabilities()
    assert occt_caps.step_assembly_io is True
    assert occt_caps.iges_io is True
    assert occt_caps.brep_io is True

    mf = ManifoldKernel()
    try:
        mf_caps = mf.capabilities()
        assert mf_caps.iges_io is False
        assert mf_caps.brep_io is False
    finally:
        mf.close()


# ---------------------------------------------------------------------------
# 2. XCAF STEP AP242 Schema, Materials & Metadata Round-Trip
# ---------------------------------------------------------------------------


def test_step_ap242_schema_materials_and_metadata_roundtrip(
    k: OcctKernel, tmp_path: Path
) -> None:
    with build_context(k):
        housing = Part.box(20.0, 15.0, 10.0).with_material(AL_6061)
        shaft = Part.cylinder(4.0, 25.0).with_material(STEEL_304)
        asm = (
            Assembly("drive")
            .add("housing", housing, color=(0.8, 0.2, 0.1))
            .add(
                "shaft",
                shaft,
                transform=mat4_translate(30.0, 0.0, 0.0),
                color=(0.1, 0.4, 0.9),
                group="sub/rotor",
            )
        )
        step_path = tmp_path / "drive_ap242.step"
        asm.export_step(step_path, schema="AP242DIS")

    raw_text = step_path.read_text(encoding="utf-8", errors="ignore")
    assert "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING" in raw_text

    imported = k.import_step_metadata(str(step_path))
    assert len(imported) == 2
    by_name = {item.name: item for item in imported}
    assert set(by_name) == {"housing", "shaft"}

    h_info = by_name["housing"]
    assert h_info.material_name == AL_6061.name
    assert h_info.density_g_cm3 == pytest.approx(AL_6061.density_g_cm3, rel=1e-4)
    assert h_info.color == pytest.approx((0.8, 0.2, 0.1), abs=1e-3)
    assert h_info.group is None
    assert k.validate(h_info.shape_id).valid
    assert k.mass_properties(h_info.shape_id).volume == pytest.approx(3000.0, rel=1e-4)

    s_info = by_name["shaft"]
    assert s_info.material_name == STEEL_304.name
    assert s_info.density_g_cm3 == pytest.approx(STEEL_304.density_g_cm3, rel=1e-4)
    assert s_info.color == pytest.approx((0.1, 0.4, 0.9), abs=1e-3)
    assert s_info.group == "sub/rotor"
    assert k.validate(s_info.shape_id).valid
    assert k.mass_properties(s_info.shape_id).volume == pytest.approx(
        math.pi * 16.0 * 25.0, rel=1e-4
    )
    assert k.mass_properties(s_info.shape_id).center_of_mass == pytest.approx(
        (30.0, 0.0, 12.5), abs=1e-4
    )


def test_step_shared_prototype_distinct_materials(
    k: OcctKernel, tmp_path: Path
) -> None:
    box = k.make_box(8.0, 8.0, 8.0, Plane.xy())
    step_path = tmp_path / "shared_diff_mat.step"
    k.export_step(
        {
            "al_block": (box, mat4_identity()),
            "steel_block": (box, mat4_translate(20.0, 0.0, 0.0)),
        },
        str(step_path),
        materials={
            "al_block": ("Aluminum 6061-T6", 2.7),
            "steel_block": ("Stainless Steel 304", 8.0),
        },
        schema="AP242DIS",
    )
    by_name = {item.name: item for item in k.import_step_metadata(str(step_path))}
    assert by_name["al_block"].material_name == "Aluminum 6061-T6"
    assert by_name["al_block"].density_g_cm3 == pytest.approx(2.7, rel=1e-4)
    assert by_name["steel_block"].material_name == "Stainless Steel 304"
    assert by_name["steel_block"].density_g_cm3 == pytest.approx(8.0, rel=1e-4)


def test_step_schemas_and_validation(k: OcctKernel, tmp_path: Path) -> None:
    with build_context(k):
        part = Part.box(10.0, 10.0, 10.0).named("cube").with_material(AL_6061)
        p214 = tmp_path / "ap214.step"
        p203 = tmp_path / "ap203.step"
        part.export_step(p214, schema="AP214CD")
        part.export_step(p203, schema="AP203")

    assert "AUTOMOTIVE_DESIGN" in p214.read_text(encoding="utf-8", errors="ignore")
    assert "CONFIG_CONTROL_DESIGN" in p203.read_text(encoding="utf-8", errors="ignore")

    # Single-part material round-trip
    meta = k.import_step_metadata(str(p214))
    assert len(meta) == 1
    assert meta[0].name == "cube"
    assert meta[0].material_name == AL_6061.name
    assert meta[0].density_g_cm3 == pytest.approx(AL_6061.density_g_cm3, rel=1e-4)

    box = k.make_box(5.0, 5.0, 5.0, Plane.xy())
    with pytest.raises(KernelError) as exc:
        k.export_step(
            {"b": (box, mat4_identity())},
            str(tmp_path / "bad_schema.step"),
            schema="AP999",  # type: ignore[arg-type]
        )
    assert exc.value.code == "IO_ERROR"

    for bad_mat in (("", 2.7), ("Steel", 0.0), ("Steel", -1.0), ("Steel", math.nan)):
        with pytest.raises(KernelError) as exc:
            k.export_step(
                {"b": (box, mat4_identity())},
                str(tmp_path / "bad_mat.step"),
                materials={"b": bad_mat},
            )
        assert exc.value.code == "IO_ERROR"


# ---------------------------------------------------------------------------
# 3. IGES Round-Trip (Exact B-Rep & Trimmed-Surface Sewing Fallback)
# ---------------------------------------------------------------------------


def test_iges_roundtrip_filleted_cylinder_with_hole(
    k: OcctKernel, tmp_path: Path
) -> None:
    with build_context(k):
        outer = Part.cylinder(10.0, 20.0)
        bore = Part.cylinder(4.0, 20.0)
        bushing = outer.cut(bore)
        bushing = bushing.fillet(bushing.edges(), 1.0).named("bushing")
        expected_vol = bushing.mass_properties().volume

        iges_path = tmp_path / "bushing.iges"
        bushing.export_iges(iges_path)
        assert iges_path.is_file() and iges_path.stat().st_size > 0

        loaded = Part.import_iges(iges_path)
        assert "bushing" in loaded
        reimported = loaded["bushing"]
        check = reimported.validate()
        assert check.valid and check.is_closed_manifold
        drift = abs(reimported.mass_properties().volume - expected_vol) / expected_vol
        assert drift < 1e-3


def test_iges_surface_mode_sews_into_closed_solid(
    k: OcctKernel, tmp_path: Path
) -> None:
    box = k.make_box(12.0, 10.0, 8.0, Plane.xy())
    IGESControl_Controller.Init_s()
    Interface_Static.SetCVal_s("write.iges.unit", "MM")
    writer = IGESControl_Writer("MM", 0)  # Surface mode (no MSBO solids)
    assert writer.AddShape(k._shapes[box])
    writer.ComputeModel()
    surf_iges = tmp_path / "surface_only.iges"
    assert writer.Write(str(surf_iges))

    loaded = k.import_iges(str(surf_iges))
    assert len(loaded) == 1
    sid = next(iter(loaded.values()))
    check = k.validate(sid)
    assert check.valid and check.is_closed_manifold
    assert k.mass_properties(sid).volume == pytest.approx(960.0, rel=1e-3)


def test_iges_assembly_and_errors(k: OcctKernel, tmp_path: Path) -> None:
    with build_context(k):
        a = Part.box(10.0, 10.0, 5.0)
        b = Part.cylinder(4.0, 12.0)
        asm = Assembly("pair").add("plate", a).add(
            "pin", b, transform=mat4_translate(25.0, 0.0, 0.0)
        )
        iges_path = tmp_path / "pair.iges"
        asm.export_iges(iges_path)
        imported = Part.import_iges(iges_path)
        assert set(imported) == {"plate", "pin"}
        assert imported["plate"].mass_properties().volume == pytest.approx(500.0, rel=1e-3)
        assert imported["pin"].mass_properties().volume == pytest.approx(
            math.pi * 16.0 * 12.0, rel=1e-3
        )

    with pytest.raises(KernelError) as exc:
        k.import_iges(str(tmp_path / "missing.iges"))
    assert exc.value.code == "IO_ERROR"


# ---------------------------------------------------------------------------
# 4. Native OCCT BREP Lossless Round-Trip
# ---------------------------------------------------------------------------


def test_brep_lossless_roundtrip_shelled_filleted(
    k: OcctKernel, tmp_path: Path
) -> None:
    with build_context(k):
        box = Part.box(30.0, 24.0, 16.0)
        shelled = box.shell(box.faces().top(), 2.5)
        top_edges = shelled.edges().filter(lambda e: abs(e.centroid[2] - 16.0) < 1e-4)
        outer_top = sorted(top_edges, key=lambda e: e.area_or_length)[-4:]
        part = shelled.fillet(outer_top, 0.8)

        orig_faces = len(part.faces())
        orig_edges = len(part.edges())
        orig_vol = part.mass_properties().volume

        brep_path = tmp_path / "enclosure.brep"
        part.export_brep(brep_path)
        assert brep_path.is_file() and brep_path.stat().st_size > 0

        reloaded = Part.import_brep(brep_path)
        check = reloaded.validate()
        assert check.valid and check.is_closed_manifold
        assert len(reloaded.faces()) == orig_faces
        assert len(reloaded.edges()) == orig_edges
        drift = abs(reloaded.mass_properties().volume - orig_vol) / orig_vol
        assert drift < 1e-6

    with pytest.raises(KernelError) as exc:
        k.import_brep(str(tmp_path / "missing.brep"))
    assert exc.value.code == "IO_ERROR"


# ---------------------------------------------------------------------------
# 5. STL Binary & ASCII Export + Import
# ---------------------------------------------------------------------------


def test_stl_binary_and_ascii_coarse_vs_fine(
    k: OcctKernel, tmp_path: Path
) -> None:
    radius = 10.0
    exact_vol = (4.0 / 3.0) * math.pi * (radius**3)
    with build_context(k):
        sphere = Part.sphere(radius)
        coarse_stl = tmp_path / "sphere_coarse.stl"
        fine_stl = tmp_path / "sphere_fine.stl"
        ascii_stl = tmp_path / "sphere_ascii.stl"

        sphere.export_stl(
            coarse_stl,
            ascii_mode=False,
            mesh_options=MeshOptions(linear_deflection=0.5),
        )
        sphere.export_stl(
            fine_stl,
            ascii_mode=False,
            mesh_options=MeshOptions(linear_deflection=0.02),
        )
        sphere.export_stl(
            ascii_stl,
            ascii_mode=True,
            mesh_options=MeshOptions(linear_deflection=0.2, angular_deflection=0.3),
        )

    m_coarse = trimesh.load(str(coarse_stl), force="mesh")
    m_fine = trimesh.load(str(fine_stl), force="mesh")
    m_ascii = trimesh.load(str(ascii_stl), force="mesh")

    assert isinstance(m_coarse, trimesh.Trimesh)
    assert isinstance(m_fine, trimesh.Trimesh)
    assert isinstance(m_ascii, trimesh.Trimesh)
    for m_sphere in (m_coarse, m_fine, m_ascii):
        assert m_sphere.nondegenerate_faces().all()
        assert m_sphere.is_watertight
    assert len(m_fine.faces) > len(m_coarse.faces) * 4
    for mesh in (m_coarse, m_fine):
        assert abs(mesh.volume / exact_vol - 1) < 1e-3
    assert ascii_stl.read_text(encoding="utf-8", errors="ignore").lstrip().startswith(
        "solid"
    )

    # Cylinder STL is directly watertight and imports back into OCCT as a valid solid.
    with build_context(k):
        cyl = Part.cylinder(8.0, 15.0)
        cyl_stl = tmp_path / "cyl.stl"
        cyl.export_stl(cyl_stl, mesh_options=MeshOptions(linear_deflection=0.02))
        m_cyl = trimesh.load(str(cyl_stl), force="mesh")
        assert isinstance(m_cyl, trimesh.Trimesh) and m_cyl.is_watertight

        box = Part.box(10.0, 8.0, 6.0)
        box_stl = tmp_path / "box.stl"
        box.export_stl(box_stl)
        reimported = Part.import_stl(box_stl)
        assert reimported.validate().valid
        assert reimported.mass_properties().volume == pytest.approx(480.0, rel=1e-3)


# ---------------------------------------------------------------------------
# 6. Native XCAF glTF / GLB Export
# ---------------------------------------------------------------------------


def test_gltf_and_glb_native_xcaf_export(k: OcctKernel, tmp_path: Path) -> None:
    with build_context(k):
        a = Part.box(10.0, 10.0, 10.0)
        b = Part.cylinder(4.0, 12.0)
        asm = (
            Assembly("scene")
            .add("base", a, color=(0.8, 0.2, 0.2))
            .add(
                "post",
                b,
                transform=mat4_translate(20.0, 0.0, 0.0),
                color=(0.2, 0.5, 0.8),
                group="sub",
            )
        )
        expected_bbox = asm.bbox()
        glb_path = tmp_path / "scene.glb"
        gltf_path = tmp_path / "scene.gltf"
        asm.export_gltf(glb_path, binary=True)
        asm.export_gltf(gltf_path, binary=False)

    assert glb_path.read_bytes().startswith(b"glTF")
    assert gltf_path.is_file()
    assert (tmp_path / "scene.bin").is_file()

    for p in (glb_path, gltf_path):
        loaded = trimesh.load(str(p))
        assert _scene_triangle_count(loaded) > 0
        # OCCT RWGltf writes coordinates in Y-up meters (or converts units/axes);
        # verify non-degenerate bounds and proportional extents!
        extents = np.sort(loaded.extents)
        expected_extents = np.sort(expected_bbox.size)
        # Check either mm scale (1.0) or meters scale (0.001) depending on OCCT default unit.
        scale = extents[-1] / expected_extents[-1]
        assert scale == pytest.approx(1.0, rel=0.05) or scale == pytest.approx(
            0.001, rel=0.05
        )
        assert extents / scale == pytest.approx(expected_extents, rel=0.05)


# ---------------------------------------------------------------------------
# 7. Adaptive Meshing (IMeshTools_Parameters) & Per-Part Mesh Quality
# ---------------------------------------------------------------------------


def test_adaptive_mesh_options_and_remesh_directions(k: OcctKernel) -> None:
    sphere = k.make_sphere(10.0, (0.0, 0.0, 0.0))

    fine_opts = MeshOptions(
        linear_deflection=0.01,
        angular_deflection=0.1,
        in_parallel=True,
        min_size=0.05,
        interior_deflection=0.02,
        control_surface_deflection=True,
        force_face_deflection=True,
    )
    coarse_opts = MeshOptions(
        linear_deflection=0.5,
        angular_deflection=0.5,
        in_parallel=False,
    )
    rel_opts = MeshOptions(
        linear_deflection=0.02,
        angular_deflection=0.2,
        relative=True,
        in_parallel=True,
    )

    # Tessellate fine FIRST, then coarse on the same ShapeId (tests Clean_s!)
    mesh_fine = k.tessellate(sphere, options=fine_opts)
    mesh_coarse = k.tessellate(sphere, options=coarse_opts)
    mesh_rel = k.tessellate(sphere, options=rel_opts)

    assert len(mesh_fine.indices) > len(mesh_coarse.indices) * 4
    assert len(mesh_rel.indices) > 0
    assert mesh_rel.positions.shape[1] == 3
    assert mesh_rel.normals.shape == mesh_rel.positions.shape

    for bad_opts in (
        MeshOptions(linear_deflection=0.0),
        MeshOptions(linear_deflection=-0.1),
        MeshOptions(angular_deflection=math.nan),
        MeshOptions(min_size=0.0),
        MeshOptions(interior_deflection=-1.0),
    ):
        with pytest.raises(KernelError) as exc:
            k.tessellate(sphere, options=bad_opts)
        assert exc.value.code == "INVALID_INPUT"


def test_per_part_mesh_quality_in_worker_and_build(
    k: OcctKernel, tmp_path: Path
) -> None:
    with build_context(k):
        fine_cyl = Part.cylinder(10.0, 20.0).with_mesh_quality(
            linear_deflection=0.01, angular_deflection=0.1
        )
        coarse_cyl = Part.cylinder(10.0, 20.0).with_mesh_quality(
            linear_deflection=0.5, angular_deflection=0.5
        )
        asm = (
            Assembly("compare")
            .add("fine", fine_cyl)
            .add("coarse", coarse_cyl, transform=mat4_translate(30.0, 0.0, 0.0))
        )
        parts = {name: node.placed for name, node in asm.nodes.items()}
        meshes = {
            name: mesh
            for name, mesh, _ in _worker._meshes(
                k, parts, {"linear": 0.05, "angular": 0.25}
            )
        }
        assert len(meshes["fine"].indices) > len(meshes["coarse"].indices) * 3

        with pytest.raises(ValueError):
            Part.box(5, 5, 5).with_mesh_quality(linear_deflection=-0.1)

    # Also verify end-to-end through build_model PickMap!
    model_file = tmp_path / "per_part_mesh.py"
    model_file.write_text(
        """\
from cad.dsl import Assembly, Part, mat4_translate

def build():
    fine = Part.cylinder(10.0, 20.0).with_mesh_quality(
        linear_deflection=0.01, angular_deflection=0.1
    )
    coarse = Part.cylinder(10.0, 20.0).with_mesh_quality(
        linear_deflection=0.5, angular_deflection=0.5
    )
    return (
        Assembly()
        .add("fine", fine)
        .add("coarse", coarse, transform=mat4_translate(30.0, 0.0, 0.0))
    )
""",
        encoding="utf-8",
    )
    report = build_model(
        model_file,
        BuildOptions(kernel="occt", render_views=False, use_cache=False),
    )
    assert report.ok
    pick_map = json.loads(Path(report.artifacts["pick_map"]).read_text("utf-8"))
    tri_counts = {
        b["name"]: sum(r[1] for r in b["face_tri_ranges"]) for b in pick_map["bodies"]
    }
    assert tri_counts["fine"] > tri_counts["coarse"] * 3


# ---------------------------------------------------------------------------
# 8. ManifoldKernel & Native Adapter Protocol Compliance
# ---------------------------------------------------------------------------


def test_manifold_kernel_interop_and_unsupported_ops(tmp_path: Path) -> None:
    mf = ManifoldKernel()
    try:
        box = mf.make_box(10.0, 8.0, 6.0, Plane.xy())

        # tessellate accepts MeshOptions and validates
        tess = mf.tessellate(box, options=MeshOptions(linear_deflection=0.02))
        assert len(tess.indices) > 0
        with pytest.raises(KernelError) as exc:
            mf.tessellate(box, options=MeshOptions(linear_deflection=-1.0))
        assert exc.value.code == "INVALID_INPUT"

        # Default Manifold export preserves its legacy AP214 workflow.
        step_p = tmp_path / "mf.step"
        mf.export_step(
            {"box": (box, mat4_identity())},
            str(step_p),
            materials={"box": ("AL_6061", 2.7)},
        )
        assert "AUTOMOTIVE_DESIGN" in step_p.read_text()

        # export_stl (binary & ASCII) + import_stl via trimesh
        stl_bin = tmp_path / "mf_bin.stl"
        stl_asc = tmp_path / "mf_asc.stl"
        mf.export_stl({"box": (box, mat4_identity())}, str(stl_bin), ascii_mode=False)
        mf.export_stl({"box": (box, mat4_identity())}, str(stl_asc), ascii_mode=True)
        assert stl_asc.read_text(encoding="utf-8").lstrip().startswith("solid")
        loaded = trimesh.load(str(stl_bin), force="mesh")
        assert loaded.volume == pytest.approx(480.0, rel=1e-4)

        reimported = mf.import_stl(str(stl_bin))
        assert mf.mass_properties(reimported).volume == pytest.approx(480.0, rel=1e-4)

        # Unsupported OCCT-only interop operations raise UNSUPPORTED_OP
        for fn in (
            lambda: mf.import_step_metadata(str(step_p)),
            lambda: mf.export_iges({"b": (box, mat4_identity())}, str(tmp_path / "a.iges")),
            lambda: mf.import_iges(str(tmp_path / "a.iges")),
            lambda: mf.export_brep(box, str(tmp_path / "a.brep")),
            lambda: mf.import_brep(str(tmp_path / "a.brep")),
            lambda: mf.export_gltf({"b": (box, mat4_identity())}, str(tmp_path / "a.glb")),
        ):
            with pytest.raises(KernelError) as exc:
                fn()
            assert exc.value.code == "UNSUPPORTED_OP"
    finally:
        mf.close()


def test_native_adapter_forwards_new_interop_and_meshing(monkeypatch) -> None:
    calls: list[tuple[str, tuple, dict]] = []

    def make_recorder(name: str):
        def _fn(*args, **kwargs):
            calls.append((name, args, kwargs))
            return name

        return _fn

    bridge_methods = {
        "make_box": lambda *a: 1,
        "tessellate": make_recorder("tessellate"),
        "export_step": make_recorder("export_step"),
        "import_step_metadata": make_recorder("import_step_metadata"),
        "export_iges": make_recorder("export_iges"),
        "import_iges": make_recorder("import_iges"),
        "export_brep": make_recorder("export_brep"),
        "import_brep": make_recorder("import_brep"),
        "export_stl": make_recorder("export_stl"),
        "import_stl": make_recorder("import_stl"),
        "export_gltf": make_recorder("export_gltf"),
    }
    monkeypatch.setitem(
        sys.modules,
        "brep_kernel",
        SimpleNamespace(__version__="2.0.0", Kernel=lambda: SimpleNamespace(**bridge_methods)),
    )
    adapter = get_kernel("rust_brep")

    opts = MeshOptions(linear_deflection=0.01, relative=True)
    adapter.tessellate(1)  # type: ignore[arg-type]
    adapter.tessellate(1, options=opts)  # type: ignore[arg-type]
    adapter.export_step(
        {"p": (1, mat4_identity())},  # type: ignore[dict-item]
        "out.step",
        materials={"p": ("AL_6061", 2.7)},
        schema="AP214CD",
    )
    adapter.import_step_metadata("out.step")
    adapter.export_iges({"p": (1, mat4_identity())}, "out.iges")  # type: ignore[dict-item]
    adapter.import_iges("out.iges")
    adapter.export_brep(1, "out.brep")  # type: ignore[arg-type]
    adapter.import_brep("out.brep")
    adapter.export_stl({"p": (1, mat4_identity())}, "out.stl", ascii_mode=True, mesh_options=opts)  # type: ignore[dict-item]
    adapter.import_stl("out.stl")
    adapter.export_gltf({"p": (1, mat4_identity())}, "out.glb", binary=False, mesh_options=opts)  # type: ignore[dict-item]

    assert calls[0] == ("tessellate", (1, 0.05, 0.25), {})
    assert calls[1] == ("tessellate", (1, 0.05, 0.25), {"options": opts})
    assert calls[2][0] == "export_step"
    assert calls[2][2] == {"materials": {"p": ("AL_6061", 2.7)}, "schema": "AP214CD"}
    assert [c[0] for c in calls[3:]] == [
        "import_step_metadata",
        "export_iges",
        "import_iges",
        "export_brep",
        "import_brep",
        "export_stl",
        "import_stl",
        "export_gltf",
    ]


# ---------------------------------------------------------------------------
# 9. Unified Multi-Format CLI (`cad export`) End-to-End
# ---------------------------------------------------------------------------


def test_cli_export_all_formats_e2e(tmp_path: Path) -> None:
    model_path = tmp_path / "model.py"
    model_path.write_text(MULTI_FORMAT_MODEL, encoding="utf-8")

    # 1. STEP AP242DIS
    step_out = tmp_path / "out.step"
    proc = _run_cad("export", str(model_path), "--output", str(step_out), "--schema", "AP242DIS")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True and payload["format"] == "step" and payload["body_count"] == 2
    assert "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING" in step_out.read_text("utf-8", errors="ignore")
    k = OcctKernel()
    try:
        meta = {m.name: m for m in k.import_step_metadata(str(step_out))}
        assert meta["housing"].material_name == AL_6061.name
        assert meta["pin"].material_name == STEEL_304.name
        assert meta["pin"].group == "hardware"
    finally:
        k.close()

    # 2. IGES
    iges_out = tmp_path / "out.iges"
    proc = _run_cad("export", str(model_path), "--output", str(iges_out))
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["format"] == "iges"
    assert iges_out.is_file() and iges_out.stat().st_size > 0

    # 3. BREP
    brep_out = tmp_path / "out.brep"
    proc = _run_cad("export", str(model_path), "--output", str(brep_out))
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["format"] == "brep"
    assert brep_out.is_file() and brep_out.stat().st_size > 0

    # 4. STL (binary & ASCII with deflection flags)
    stl_bin = tmp_path / "out.stl"
    proc = _run_cad(
        "export",
        str(model_path),
        "--output",
        str(stl_bin),
        "--linear-deflection",
        "0.03",
        "--angular-deflection",
        "0.2",
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["format"] == "stl"
    stl_mesh = trimesh.load(str(stl_bin), force="mesh")
    assert len(stl_mesh.faces) > 0

    stl_asc = tmp_path / "out_ascii.stl"
    proc = _run_cad("export", str(model_path), "--output", str(stl_asc), "--ascii")
    assert proc.returncode == 0, proc.stderr
    assert stl_asc.read_text("utf-8", errors="ignore").lstrip().startswith("solid")

    # 5. OBJ (via trimesh)
    obj_out = tmp_path / "out.obj"
    proc = _run_cad("export", str(model_path), "--output", str(obj_out), "--relative")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["format"] == "obj"
    obj_loaded = trimesh.load(str(obj_out))
    assert _scene_triangle_count(obj_loaded) > 0

    # 6. GLB & glTF
    glb_out = tmp_path / "out.glb"
    proc = _run_cad("export", str(model_path), "--output", str(glb_out))
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["format"] == "glb"
    assert glb_out.read_bytes().startswith(b"glTF")
    assert _scene_triangle_count(trimesh.load(str(glb_out))) > 0

    gltf_out = tmp_path / "out.gltf"
    proc = _run_cad("export", str(model_path), "--output", str(gltf_out))
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["format"] == "gltf"
    assert _scene_triangle_count(trimesh.load(str(gltf_out))) > 0

    # 7. --param override works with cad export
    param_stl = tmp_path / "bigger.stl"
    proc = _run_cad(
        "export", str(model_path), "--output", str(param_stl), "--param", "radius=15"
    )
    assert proc.returncode == 0, proc.stderr
    bigger_mesh = trimesh.load(str(param_stl), force="mesh")
    assert bigger_mesh.extents[0] > stl_mesh.extents[0]


@pytest.mark.parametrize("kind", ["direct", "symlink", "hardlink"])
def test_cli_export_rejects_source_collision(tmp_path: Path, kind: str) -> None:
    model_path = tmp_path / "model.py"
    model_path.write_text(MULTI_FORMAT_MODEL, encoding="utf-8")
    original = model_path.read_bytes()

    if kind == "direct":
        target = model_path
    elif kind == "symlink":
        target = tmp_path / "link.stl"
        target.symlink_to(model_path)
    else:
        target = tmp_path / "hard.stl"
        os.link(model_path, target)

    proc = _run_cad(
        "export", str(model_path), "--output", str(target), "--format", "stl"
    )
    assert proc.returncode == 1
    assert "collides" in proc.stderr.lower()
    assert model_path.read_bytes() == original


def test_export_model_rejects_source_and_sidecar_aliases(tmp_path: Path) -> None:
    source = tmp_path / "source.py"
    original = "from cad.dsl import Part\nRESULT=Part.box(1,2,3)"
    source.write_text(original)
    alias = tmp_path / "alias.bin"
    alias.hardlink_to(source)
    for output, fmt in (
        (source, "stl"),
        (alias, "stl"),
        (tmp_path / "alias.gltf", "auto"),
    ):
        with pytest.raises(ValueError, match="collides"):
            export_model(source, output, fmt=fmt)
    assert source.read_text() == original
    assert not (tmp_path / "alias.gltf").exists()


def test_gltf_rejects_aliased_buffers_before_writing(
    k: OcctKernel, tmp_path: Path
) -> None:
    dest = tmp_path / "scene.gltf"
    dest.write_text("original")
    dest.with_suffix(".bin").hardlink_to(dest)
    with pytest.raises(KernelError, match="collides"):
        k.export_gltf(
            {"box": (k.make_box(1, 2, 3, Plane.xy()), mat4_identity())},
            str(dest),
            binary=False,
        )
    assert dest.read_text() == "original"


def test_brep_touching_assembly_keeps_both_solids(
    k: OcctKernel, tmp_path: Path
) -> None:
    source = tmp_path / "pair.py"
    source.write_text("""
from cad.dsl import *
p = Part.box(10,10,10)
RESULT = (Assembly().add("a", p)
          .add("b", p, mat4_translate(10,0,0)))
""")
    dest = tmp_path / "pair.brep"
    assert export_model(source, dest)["body_count"] == 2
    shape = k.import_brep(str(dest))
    assert k.validate(shape).solid_count == 2
    assert len(k._items(shape, "face")) == 12
    assert k.bounding_box(shape).max_pt[0] == pytest.approx(20)


@pytest.mark.parametrize("ext", ["stl", "igs"])
def test_nested_shells_preserve_cavity(k: OcctKernel, tmp_path: Path, ext: str) -> None:
    path = tmp_path / f"void.{ext}"
    with build_context(k):
        p = Part.box(10, 10, 10).cut(Part.box(6, 6, 6).translate(2, 2, 2))
        assert p.mass_properties().volume == pytest.approx(784)
        if ext == "stl":
            p.export_stl(path)
            q = Part.import_stl(path)
        else:
            writer = IGESControl_Writer("MM", 0)
            assert writer.AddShape(k._shapes[p.shape_id])
            writer.ComputeModel()
            assert writer.Write(str(path))
            (q,) = Part.import_iges(path).values()
        assert q.validate().valid
        assert q.validate().solid_count == 1
        assert q.mass_properties().volume == pytest.approx(784)


def test_stl_island_in_void_and_disconnected_solid(
    k: OcctKernel, tmp_path: Path
) -> None:
    boxes = [trimesh.creation.box(extents=[size] * 3) for size in (10, 6, 2, 1)]
    boxes[-1].apply_translation([20, 0, 0])
    path = tmp_path / "islands.stl"
    trimesh.util.concatenate(boxes).export(path)
    result = k.import_stl(str(path))
    assert k.validate(result, allow_multi_solid=True).solid_count == 3
    assert k.mass_properties(result).volume == pytest.approx(793)


def test_step_rejects_material_density_conflict(k: OcctKernel, tmp_path: Path) -> None:
    box = k.make_box(10, 10, 10, Plane.xy())
    parts = {"a": (box, mat4_identity()), "b": (box, mat4_translate(30, 0, 0))}
    path = tmp_path / "density.step"
    with pytest.raises(KernelError, match="Conflicting densities.*steel"):
        k.export_step(
            parts, str(path), materials={"a": ("steel", 7.8), "b": ("steel", 8.0)}
        )
    assert not path.exists()


def test_iges_sews_separate_face_roots(k: OcctKernel, tmp_path: Path) -> None:
    box = k.make_box(10, 10, 10, Plane.xy())
    writer = IGESControl_Writer("MM", 0)
    for face in k._items(box, "face"):
        assert writer.AddShape(face)
    writer.ComputeModel()
    path = tmp_path / "faces.igs"
    assert writer.Write(str(path))
    (shape,) = k.import_iges(str(path)).values()
    assert k.validate(shape).valid and k.validate(shape).solid_count == 1
    assert k.mass_properties(shape).volume == pytest.approx(1000)


@pytest.mark.parametrize("ext", ["stl", "glb", "gltf", "obj"])
def test_export_component_quality_and_defaults(tmp_path: Path, ext: str) -> None:
    model = tmp_path / "quality.py"
    model.write_text("""
from cad.dsl import *
p = Part.cylinder(10,20)
RESULT = (Assembly()
    .add("fine", p.with_mesh_quality(linear_deflection=.001))
    .add("coarse", p.with_mesh_quality(linear_deflection=.5),
         mat4_translate(30,0,0)))
""")
    out = tmp_path / f"quality.{ext}"
    export_model(model, out)
    mesh = trimesh.load(out, force="mesh")
    x = mesh.triangles_center[:, 0]
    fine, coarse = sum(x < 15), sum(x > 15)
    assert fine > 4 * coarse > 0
    export_model(model, out, linear_deflection=0.5)
    assert len(trimesh.load(out, force="mesh").faces) == 2 * coarse
    model.write_text("from cad.dsl import Part\nRESULT=Part.cylinder(10,20)")
    export_model(model, out, options=BuildOptions(linear_deflection=0.001))
    assert len(trimesh.load(out, force="mesh").faces) == fine


def test_stl_rejects_mixed_open_and_closed(k: OcctKernel, tmp_path: Path) -> None:
    triangle = trimesh.Trimesh(
        vertices=[[5, 0, 0], [5, 0, 1], [5, 1, 1]], faces=[[0, 1, 2]]
    )
    path = tmp_path / "mixed.stl"
    trimesh.util.concatenate([trimesh.creation.box(), triangle]).export(path)
    with pytest.raises(KernelError, match="Mixed open and closed") as exc:
        k.import_stl(str(path))
    assert exc.value.code == "IO_ERROR"


@pytest.fixture
def manifold_box():
    kernel = ManifoldKernel()
    try:
        yield kernel, {"a": (kernel.make_box(1, 1, 1, Plane.xy()), mat4_identity())}
    finally:
        kernel.close()


@pytest.mark.parametrize("schema", ["AP242DIS", "AP203"])
def test_manifold_rejects_unsupported_schema(
    manifold_box, tmp_path: Path, schema: str
) -> None:
    kernel, parts = manifold_box
    path = tmp_path / "mf.step"
    with pytest.raises(KernelError, match=schema) as exc:
        kernel.export_step(parts, str(path), schema=schema)
    assert exc.value.code == "UNSUPPORTED_OP"
    assert not path.exists()


def test_manifold_stl_parser_ignores_extension(manifold_box, tmp_path: Path) -> None:
    kernel, parts = manifold_box
    path = tmp_path / "mesh.dat"
    kernel.export_stl(parts, str(path))
    assert kernel.mass_properties(kernel.import_stl(str(path))).volume == pytest.approx(
        1
    )
    obj = tmp_path / "box.obj"
    trimesh.creation.box().export(obj)
    with pytest.raises(KernelError):
        kernel.import_stl(str(obj))


def test_manifold_stl_rejects_invalid_quality(manifold_box, tmp_path: Path) -> None:
    kernel, parts = manifold_box
    path = tmp_path / "invalid.stl"
    with pytest.raises(KernelError, match="linear_deflection"):
        kernel.export_stl(
            parts, str(path), mesh_options=MeshOptions(linear_deflection=-1)
        )
    assert not path.exists()


def test_failed_gltf_writer_leaves_existing_pair_intact(
    k: OcctKernel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cad.kernel import _occt_interop

    class FailedWriter:
        def __init__(self, filename, binary):
            self.path = Path(filename.ToCString())

        def Perform(self, *args):
            self.path.write_text("partial")
            self.path.with_suffix(".bin").write_bytes(b"partial")
            return False

    monkeypatch.setattr(_occt_interop, "RWGltf_CafWriter", FailedWriter)
    path = tmp_path / "scene.gltf"
    path.write_text("original")
    path.with_suffix(".bin").write_bytes(b"original")
    box = k.make_box(1, 2, 3, Plane.xy())
    with pytest.raises(KernelError, match="glTF write failed"):
        k.export_gltf({"box": (box, mat4_identity())}, str(path), binary=False)
    assert path.read_text() == "original"
    assert path.with_suffix(".bin").read_bytes() == b"original"
    assert len(list(tmp_path.iterdir())) == 2
