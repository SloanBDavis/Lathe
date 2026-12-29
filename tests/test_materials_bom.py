import csv
import io
import json
import math
import runpy
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from OCP.collections import Sequence_TDF_Label
from OCP.TDF import TDF_Label
from OCP.XCAFDoc import XCAFDoc_ShapeTool

from cad import dsl
from cad.cli import main
from cad.dsl import (
    AL_6061,
    MATERIALS,
    STEEL_304,
    Assembly,
    AssemblyMassProperties,
    BillOfMaterials,
    BodyMassSummary,
    BomItem,
    Material,
    Part,
    build_context,
)
from cad.kernel.occt import OcctKernel
from tests.test_step_xcaf import _components, _label_name, _label_srgb, _read_xcaf_doc


@pytest.fixture
def kernel():
    backend = OcctKernel()
    try:
        with build_context(backend):
            yield backend
    finally:
        backend.close()


@pytest.fixture
def cube(kernel):
    return Part.box(10, 10, 10, centered=(True, True, True))


@pytest.mark.parametrize(
    "key,density",
    [
        ("AL_6061", 2.70),
        ("AL_7075", 2.81),
        ("STEEL_304", 8.00),
        ("STEEL_4140", 7.85),
        ("TI_6AL4V", 4.43),
        ("BRASS_C360", 8.50),
        ("COPPER_C110", 8.96),
        ("DELRIN_POM", 1.41),
        ("NYLON_PA12", 1.01),
        ("ABS", 1.04),
        ("PLA", 1.24),
        ("PETG", 1.27),
        ("TPU_95A", 1.21),
        ("CARBON_CF", 1.55),
    ],
)
def test_presets(key, density):
    material = getattr(dsl, key)
    assert isinstance(material, Material)
    assert (
        MATERIALS[key] is MATERIALS[key.lower()] is MATERIALS[material.name] is material
    )
    assert material.density_g_cm3 == density
    assert material.density_g_mm3 == pytest.approx(density / 1000)


@pytest.mark.parametrize("density", [0, -1, math.inf, -math.inf, math.nan])
def test_invalid_density(density):
    with pytest.raises(ValueError, match="density"):
        Material("invalid", density)


def test_custom_material_and_part_mass(cube):
    foam = Material("Foam", 0.25, (0.2, 0.4, 0.6), "Closed cell")
    assert foam.description == "Closed cell"
    with pytest.raises(FrozenInstanceError):
        foam.name = "changed"
    aluminum = cube.with_material(AL_6061)
    assert cube.material is cube.color is None
    assert cube.mass_g() == pytest.approx(1)
    assert cube.mass_g(3.5) == pytest.approx(3.5)
    assert aluminum.material is AL_6061
    assert aluminum.color == AL_6061.color
    assert aluminum.mass_g() == pytest.approx(2.70)
    painted = cube.named("pad", (1, 0, 0)).with_material(foam).translate(2, 3, 4)
    assert painted.color == (1, 0, 0)
    assert painted.mass_g(9) == pytest.approx(0.25)


def test_parallel_axis_tensor(cube):
    model = Assembly().add_instance("a", cube.with_material(AL_6061), (2, 3, 4))
    model.add_instance("b", cube.with_material(STEEL_304), (22, -7, 9))
    props = model.mass_properties()
    assert isinstance(props, AssemblyMassProperties)
    assert props.total_volume_mm3 == pytest.approx(2000)
    assert props.total_mass_g == pytest.approx(10.7)
    assert props.center_of_mass == pytest.approx(
        (181.4 / 10.7, -47.9 / 10.7, 82.8 / 10.7)
    )
    a, b = props.bodies
    assert isinstance(a, BodyMassSummary)
    assert (a.name, b.name) == ("a", "b")
    assert (a.material, b.material) == (AL_6061.name, STEEL_304.name)
    assert (a.mass_g, b.mass_g) == pytest.approx((2.7, 8))
    assert a.center_of_mass == pytest.approx((2, 3, 4))
    assert b.center_of_mass == pytest.approx((22, -7, 9))

    # Two cubes contribute M * side²/6 per axis, plus the reduced mass
    # times the point-mass tensor for their separation (20, -10, 5).
    expected = 10.7 * 100 / 6 * np.eye(3) + 2.7 * 8 / 10.7 * np.array(
        [[125, 200, -100], [200, 425, 50], [-100, 50, 500]]
    )
    np.testing.assert_allclose(props.inertia_tensor_g_mm2, expected, rtol=1e-12)


def test_rotated_inertia_and_prototype_dimensions(kernel):
    block = Part.box(10, 20, 30)
    model = Assembly().add_instance("block", block, rotate=((0, 0, 1), 90))
    props = model.mass_properties()
    assert props.center_of_mass == pytest.approx((-10, 5, 15))
    np.testing.assert_allclose(
        props.inertia_tensor_g_mm2, np.diag([500, 650, 250]), atol=1e-9
    )
    assert model.bom().items[0].bbox_size_mm == pytest.approx((10, 20, 30))


def test_bom_deduplication_and_serialization(kernel):
    screw = Part.cylinder(2, 10).named("screw").with_material(STEEL_304)
    model = Assembly("fixture")
    names = tuple(f"screw, {i}" for i in range(4))
    for i, name in enumerate(names):
        model.add_instance(name, screw, (10 * i, 0, 0), color=(i / 4, 0, 0))
    bom = model.bom()
    assert isinstance(bom, BillOfMaterials)
    assert (bom.assembly_name, bom.total_parts, bom.unique_parts) == ("fixture", 4, 1)
    (item,) = bom.items
    assert isinstance(item, BomItem)
    assert item.part_name == "screw"
    assert item.quantity == 4
    assert item.instance_names == names
    assert item.material == STEEL_304.name
    assert item.unit_volume_mm3 == pytest.approx(40 * math.pi)
    assert item.unit_mass_g == pytest.approx(0.32 * math.pi)
    assert item.total_mass_g == bom.total_mass_g == pytest.approx(1.28 * math.pi)
    assert item.bbox_size_mm == pytest.approx((4, 4, 10))
    assert bom.to_dict()["items"][0]["part_key"] == item.part_key
    data = json.loads(bom.to_json(indent=4))
    assert data["total_parts"] == 4
    (record,) = data["items"]
    assert record["instance_names"] == list(names)
    assert record["total_mass_g"] == pytest.approx(1.28 * math.pi)
    (row,) = csv.DictReader(io.StringIO(bom.to_csv()))
    assert row["part_key"] == item.part_key
    assert row["quantity"] == "4"
    assert json.loads(row["instance_names"]) == list(names)
    assert json.loads(row["bbox_size_mm"]) == record["bbox_size_mm"]
    assert float(row["unit_mass_g"]) == pytest.approx(0.32 * math.pi)


def test_bom_distinguishes_same_name_different_densities(cube):
    model = Assembly()
    model.add("light", cube.with_material(Material("X", 1)))
    model.add("heavy", cube.with_material(Material("X", 2)))
    bom = model.bom()
    assert len({item.part_key for item in bom.items}) == 2
    assert bom.total_mass_g == pytest.approx(3.0)
    assert bom.total_mass_g == pytest.approx(model.mass_properties().total_mass_g)


def test_bom_keys_and_default_material(cube):
    model = Assembly().add("plain", cube).add("metal", cube.with_material(AL_6061))
    model.add("multi", cube, allow_multi_solid=True)
    model.add("other", Part.box(10, 10, 10))
    bom = model.bom()
    assert len({item.part_key for item in bom.items}) == 4
    assert bom.total_mass_g == pytest.approx(5.7)
    assert model.mass_properties().total_mass_g == pytest.approx(5.7)
    defaulted = model.bom(AL_6061)
    assert defaulted.unique_parts == 3
    assert defaulted.items[0].instance_names == ("plain", "metal")
    assert defaulted.items[0].part_name == "plain"
    assert model.bom(STEEL_304).total_mass_g == pytest.approx(26.7)
    assert model.mass_properties(STEEL_304).total_mass_g == pytest.approx(26.7)


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "model.py"
    path.write_text("""from cad.dsl import AL_6061, Assembly, Param, Params, Part

class PARAMS(Params):
    length = Param(10.0, min=1.0, max=20.0)

def build(p):
    block = Part.box(10, 10, p.length).named("block").with_material(AL_6061)
    return Assembly("pair").add("left", block).add_instance("right", block, (20, 0, 0))
""")
    return str(path)


def test_cli_json_and_params(model, capsys):
    assert (
        main(
            [
                "bom",
                model,
                "--format",
                "json",
                "--param",
                "length=5",
                "--timeout",
                "60",
                "--kernel",
                "occt",
            ]
        )
        == 0
    )
    data = json.loads(capsys.readouterr().out)
    assert data["assembly_name"] == "pair"
    assert data["total_mass_g"] == pytest.approx(2.7)
    (item,) = data["items"]
    assert item["quantity"] == 2
    assert item["unit_volume_mm3"] == pytest.approx(500)
    assert item["material"] == AL_6061.name
    assert data["mass_properties"]["center_of_mass"] == pytest.approx([15, 5, 2.5])


def test_cli_csv_and_output(model, tmp_path, capsys):
    assert main(["bom", model, "--format", "csv"]) == 0
    (row,) = csv.DictReader(io.StringIO(capsys.readouterr().out))
    assert (row["part_name"], row["quantity"]) == ("block", "2")
    assert float(row["total_mass_g"]) == pytest.approx(5.4)
    output = tmp_path / "reports" / "bom.txt"
    assert main(["bom", model, "--output", str(output)]) == 0
    assert capsys.readouterr().out == ""
    table = output.read_text()
    assert "block" in table and AL_6061.name in table and "5.4 g total" in table


def test_cli_single_part_and_source_collision(tmp_path, capsys):
    path = tmp_path / "single.py"
    source = "from cad.dsl import Part, STEEL_304\nRESULT = Part.box(10,10,10).with_material(STEEL_304)"
    path.write_text(source)
    assert main(["bom", str(path), "--output", str(path)]) != 0
    assert "collides" in capsys.readouterr().err
    assert path.read_text() == source
    assert main(["bom", str(path), "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["total_parts"] == data["unique_parts"] == 1
    assert data["total_mass_g"] == pytest.approx(8)


def _referred(label):
    target = TDF_Label()
    assert XCAFDoc_ShapeTool.GetReferredShape_s(label, target)
    return target


@pytest.mark.parametrize("via_cli", [False, True])
def test_xcaf_export_with_articulated_instances(kernel, tmp_path, via_cli):
    source = """from cad.dsl import Assembly, Part, AL_6061

def build():
    block = Part.box(10, 10, 10).with_material(AL_6061)
    arm = Assembly().add_instance("base", block, (10, 0, 0))
    arm.add("slide", block, color=(1, 0, 0))
    arm.add_prismatic_joint("travel", "base", "slide", axis=(1, 0, 0))
    arm.add_instance("tip", block, (0, 20, 0), parent="slide")
    return Assembly().add_subassembly("arm", arm.solve_pose({"travel": 30}))
"""
    path = str(tmp_path / "arm.step")
    model_path = tmp_path / "arm.py"
    model_path.write_text(source)
    if via_cli:
        assert main(["export-step", str(model_path), "--output", path]) == 0
    else:
        runpy.run_path(str(model_path))["build"]().export_step(path)

    _doc, shapes, colors = _read_xcaf_doc(path)
    roots = Sequence_TDF_Label()
    shapes.GetFreeShapes(roots)
    assert roots.Length() == 1
    (group,) = _components(roots.Value(1))
    assert _label_name(group) == "arm"
    children = {_label_name(c): c for c in _components(_referred(group))}
    assert set(children) == {"arm/base", "arm/slide", "arm/tip"}
    prototype = _referred(children["arm/base"])
    assert XCAFDoc_ShapeTool.IsSimpleShape_s(prototype)
    for name, child in children.items():
        assert _referred(child).IsEqual(prototype)
        expected = (1, 0, 0) if name == "arm/slide" else AL_6061.color
        assert _label_srgb(colors, child) == pytest.approx(expected, abs=1e-3)

    loaded = kernel.import_step(path)
    for name, center in {
        "arm/base": (15, 5, 5),
        "arm/slide": (45, 5, 5),
        "arm/tip": (45, 25, 5),
    }.items():
        assert kernel.mass_properties(loaded[name]).center_of_mass == pytest.approx(
            center
        )
