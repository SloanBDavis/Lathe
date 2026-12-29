from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import pytest
from OCP.collections import Sequence_TDF_Label
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import (
    XCAFDoc_ColorCurv,
    XCAFDoc_ColorGen,
    XCAFDoc_ColorSurf,
    XCAFDoc_DocumentTool,
    XCAFDoc_ShapeTool,
)

from cad.kernel import get_kernel
from cad.kernel.manifold import ManifoldKernel
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import (
    KernelError,
    Plane,
    mat4_apply_point,
    mat4_identity,
    mat4_multiply,
    mat4_rotate_axis,
    mat4_translate,
)


def _label_name(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return ""


def _read_xcaf_doc(path: str):
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    assert reader.ReadFile(path) == IFSelect_RetDone
    assert reader.Transfer(doc)
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    return doc, shape_tool, color_tool


def _label_srgb(color_tool, label: TDF_Label) -> tuple[float, float, float] | None:
    for color_type in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen, XCAFDoc_ColorCurv):
        color = Quantity_Color()
        if color_tool.GetColor_s(label, color_type, color):
            return (
                Quantity_Color.Convert_LinearRGB_To_sRGB_s(color.Red()),
                Quantity_Color.Convert_LinearRGB_To_sRGB_s(color.Green()),
                Quantity_Color.Convert_LinearRGB_To_sRGB_s(color.Blue()),
            )
    return None


def _components(label: TDF_Label) -> list[TDF_Label]:
    seq = Sequence_TDF_Label()
    XCAFDoc_ShapeTool.GetComponents_s(label, seq)
    return [seq.Value(i) for i in range(1, seq.Length() + 1)]


@pytest.fixture
def k():
    kernel = OcctKernel()
    yield kernel
    kernel.close()


def test_xcaf_prototype_instancing(k: OcctKernel, tmp_path):
    shaft = k.make_cylinder(3.0, 12.0, Plane.xy())
    head = k.make_cylinder(5.0, 3.0, Plane.xy(12.0))
    bolt = k.boolean("union", shaft, [head])
    circle_edges = [e.id for e in k.entities(bolt, "edge") if e.geom_type == "circle"]
    bolt = k.fillet(bolt, [circle_edges[0]], 0.5)

    proto_mass = k.mass_properties(bolt)
    local_com = proto_mass.center_of_mass

    transforms = {
        f"bolt_{i}": (
            mat4_identity()
            if i == 0
            else mat4_multiply(
                mat4_translate(i * 18.0, (i % 3) * 12.0, i * 2.5),
                mat4_rotate_axis((0.0, 1.0, 1.0), i * math.pi / 7.0),
            )
        )
        for i in range(10)
    }

    instanced_path = tmp_path / "bolts_instanced.step"
    k.export_step(
        {name: (bolt, mat) for name, mat in transforms.items()},
        str(instanced_path),
    )

    # Compare file size against 10 distinct duplicated B-Rep solids.
    duplicated_parts = {
        name: (k.transform(bolt, mat), mat4_identity())
        for name, mat in transforms.items()
    }
    duplicated_path = tmp_path / "bolts_duplicated.step"
    k.export_step(duplicated_parts, str(duplicated_path))
    assert instanced_path.stat().st_size < duplicated_path.stat().st_size * 0.4

    # Inspect XCAF document structure directly.
    _doc, shape_tool, _color_tool = _read_xcaf_doc(str(instanced_path))
    all_shapes = Sequence_TDF_Label()
    shape_tool.GetShapes(all_shapes)
    simple_labels = [
        all_shapes.Value(i)
        for i in range(1, all_shapes.Length() + 1)
        if XCAFDoc_ShapeTool.IsSimpleShape_s(all_shapes.Value(i))
    ]
    assert len(simple_labels) == 1
    proto_tag = simple_labels[0].Tag()

    roots = Sequence_TDF_Label()
    shape_tool.GetFreeShapes(roots)
    assert roots.Length() == 1
    root = roots.Value(1)
    assert XCAFDoc_ShapeTool.IsAssembly_s(root)
    assert _label_name(root) == "assembly"

    comps = _components(root)
    assert len(comps) == 10
    seen_names: list[str] = []
    for comp in comps:
        assert XCAFDoc_ShapeTool.IsReference_s(comp)
        referred = TDF_Label()
        assert XCAFDoc_ShapeTool.GetReferredShape_s(comp, referred)
        assert referred.Tag() == proto_tag
        seen_names.append(_label_name(comp))
    assert seen_names == [f"bolt_{i}" for i in range(10)]

    # Verify full round-trip through import_step.
    loaded = k.import_step(str(instanced_path))
    assert set(loaded) == set(transforms)
    for name, mat in transforms.items():
        shape = loaded[name]
        assert k.validate(shape).valid
        mass = k.mass_properties(shape)
        assert abs(mass.volume - proto_mass.volume) < 1e-5
        expected_com = mat4_apply_point(mat, local_com)
        assert mass.center_of_mass == pytest.approx(expected_com, abs=1e-5)


def test_xcaf_subassembly_hierarchy(k: OcctKernel, tmp_path):
    phalanx = k.make_box(8.0, 6.0, 14.0, Plane.xy())
    joint = k.make_cylinder(2.5, 6.0, Plane.xz())
    chassis_shape = k.make_box(40.0, 30.0, 10.0, Plane.xy())

    parts = {
        "chassis": (chassis_shape, mat4_identity()),
        "index_proximal": (phalanx, mat4_translate(5.0, 0.0, 12.0)),
        "index_middle": (phalanx, mat4_translate(5.0, 0.0, 28.0)),
        "index_distal": (phalanx, mat4_translate(5.0, 0.0, 44.0)),
        "thumb/cmc": (joint, mat4_translate(-10.0, 5.0, 8.0)),
        "thumb_proximal": (phalanx, mat4_translate(-12.0, 10.0, 14.0)),
        "thumb_distal": (phalanx, mat4_translate(-12.0, 10.0, 30.0)),
    }
    groups = {
        "index_proximal": "index",
        "index_middle": "index",
        "index_distal": "index",
        "thumb/cmc": "thumb",
        "thumb_proximal": "thumb",
        "thumb_distal": "thumb",
    }

    path = tmp_path / "hand_hierarchy.step"
    k.export_step(parts, str(path), groups=groups)

    _doc, shape_tool, _color_tool = _read_xcaf_doc(str(path))
    roots = Sequence_TDF_Label()
    shape_tool.GetFreeShapes(roots)
    assert roots.Length() == 1
    root = roots.Value(1)
    assert XCAFDoc_ShapeTool.IsAssembly_s(root)
    assert _label_name(root) == "assembly"

    root_comps = _components(root)
    root_child_names = {_label_name(c) for c in root_comps}
    assert root_child_names == {"chassis", "index", "thumb"}

    subasm_children: dict[str, set[str]] = {}
    for comp in root_comps:
        assert XCAFDoc_ShapeTool.IsReference_s(comp)
        ref = TDF_Label()
        assert XCAFDoc_ShapeTool.GetReferredShape_s(comp, ref)
        name = _label_name(comp)
        if name in {"index", "thumb"}:
            assert XCAFDoc_ShapeTool.IsAssembly_s(ref)
            assert _label_name(ref) == name
            children = _components(ref)
            assert all(XCAFDoc_ShapeTool.IsReference_s(c) for c in children)
            subasm_children[name] = {_label_name(c) for c in children}
        else:
            assert XCAFDoc_ShapeTool.IsSimpleShape_s(ref)

    assert subasm_children == {
        "index": {"index_proximal", "index_middle", "index_distal"},
        "thumb": {"thumb/cmc", "thumb_proximal", "thumb_distal"},
    }

    loaded = k.import_step(str(path))
    assert set(loaded) == set(parts)
    for name, (orig_shape, mat) in parts.items():
        orig_mass = k.mass_properties(orig_shape)
        got_mass = k.mass_properties(loaded[name])
        assert k.validate(loaded[name]).valid
        assert abs(got_mass.volume - orig_mass.volume) < 1e-5
        expected_com = mat4_apply_point(mat, orig_mass.center_of_mass)
        assert got_mass.center_of_mass == pytest.approx(expected_com, abs=1e-5)


def test_xcaf_nested_multi_level_groups(k: OcctKernel, tmp_path):
    link = k.make_box(6.0, 6.0, 10.0, Plane.xy())
    parts = {
        "base": (link, mat4_identity()),
        "l_idx": (link, mat4_translate(10.0, 0.0, 0.0)),
        "r_idx": (link, mat4_translate(20.0, 0.0, 0.0)),
        "thumb_tip": (link, mat4_translate(30.0, 5.0, 2.0)),
    }
    groups = {
        "l_idx": "left/index",
        "r_idx": "right/index",
        "thumb_tip": "/hand/thumb/cmc/",
    }
    path = tmp_path / "nested_groups.step"
    k.export_step(parts, str(path), groups=groups)

    _doc, shape_tool, _color_tool = _read_xcaf_doc(str(path))

    def tree(label: TDF_Label) -> dict:
        out: dict = {}
        for comp in _components(label):
            name = _label_name(comp)
            ref = TDF_Label()
            assert XCAFDoc_ShapeTool.GetReferredShape_s(comp, ref)
            if XCAFDoc_ShapeTool.IsAssembly_s(ref):
                out[name] = tree(ref)
            else:
                out[name] = "leaf"
        return out

    roots = Sequence_TDF_Label()
    shape_tool.GetFreeShapes(roots)
    assert roots.Length() == 1
    assert tree(roots.Value(1)) == {
        "base": "leaf",
        "left": {"index": {"l_idx": "leaf"}},
        "right": {"index": {"r_idx": "leaf"}},
        "hand": {"thumb": {"cmc": {"thumb_tip": "leaf"}}},
    }

    loaded = k.import_step(str(path))
    assert set(loaded) == set(parts)
    orig_com = k.mass_properties(link).center_of_mass
    for name, (_, mat) in parts.items():
        assert k.mass_properties(loaded[name]).center_of_mass == pytest.approx(
            mat4_apply_point(mat, orig_com), abs=1e-5
        )


def test_xcaf_colors_distinct_shared_and_single_part(k: OcctKernel, tmp_path):
    shared_box = k.make_box(10.0, 10.0, 10.0, Plane.xy())
    uniform_cyl = k.make_cylinder(3.0, 8.0, Plane.xy())
    plain_box = k.make_box(5.0, 5.0, 5.0, Plane.xy())

    parts = {
        "red_box": (shared_box, mat4_identity()),
        "blue_box": (shared_box, mat4_translate(20.0, 0.0, 0.0)),
        "green_pin_a": (uniform_cyl, mat4_translate(40.0, 0.0, 0.0)),
        "green_pin_b": (uniform_cyl, mat4_translate(55.0, 0.0, 0.0)),
        "uncolored": (plain_box, mat4_translate(70.0, 0.0, 0.0)),
    }
    colors = {
        "red_box": (1.0, 0.0, 0.0),
        "blue_box": (0.0, 0.5, 1.0),
        "green_pin_a": (0.2, 0.8, 0.4),
        "green_pin_b": (0.2, 0.8, 0.4),
    }

    asm_path = tmp_path / "colored_assembly.step"
    k.export_step(parts, str(asm_path), colors=colors)

    _doc, shape_tool, color_tool = _read_xcaf_doc(str(asm_path))
    roots = Sequence_TDF_Label()
    shape_tool.GetFreeShapes(roots)
    assert roots.Length() == 1
    root = roots.Value(1)

    comp_colors: dict[str, tuple[float, float, float] | None] = {}
    proto_colors: dict[str, tuple[float, float, float] | None] = {}
    for comp in _components(root):
        name = _label_name(comp)
        comp_colors[name] = _label_srgb(color_tool, comp)
        ref = TDF_Label()
        assert XCAFDoc_ShapeTool.GetReferredShape_s(comp, ref)
        proto_colors[name] = _label_srgb(color_tool, ref)

    assert comp_colors["red_box"] == pytest.approx((1.0, 0.0, 0.0), abs=1e-3)
    assert comp_colors["blue_box"] == pytest.approx((0.0, 0.5, 1.0), abs=1e-3)
    assert comp_colors["green_pin_a"] == pytest.approx((0.2, 0.8, 0.4), abs=1e-3)
    assert comp_colors["green_pin_b"] == pytest.approx((0.2, 0.8, 0.4), abs=1e-3)
    assert comp_colors["uncolored"] is None

    # Shared prototype with distinct per-instance colors stays uncolored on the prototype,
    # while a prototype whose instances all share one color carries it on the prototype too.
    assert proto_colors["red_box"] is None
    assert proto_colors["blue_box"] is None
    assert proto_colors["green_pin_a"] == pytest.approx((0.2, 0.8, 0.4), abs=1e-3)
    assert proto_colors["green_pin_b"] == pytest.approx((0.2, 0.8, 0.4), abs=1e-3)
    assert proto_colors["uncolored"] is None

    # Single-part export with color stays a clean named simple shape.
    single_path = tmp_path / "single_colored.step"
    k.export_step(
        {"housing": (shared_box, mat4_translate(3.0, 4.0, 5.0))},
        str(single_path),
        colors={"housing": (0.0, 0.5, 1.0)},
    )
    _doc2, shape_tool2, color_tool2 = _read_xcaf_doc(str(single_path))
    roots2 = Sequence_TDF_Label()
    shape_tool2.GetFreeShapes(roots2)
    assert roots2.Length() == 1
    single_root = roots2.Value(1)
    assert XCAFDoc_ShapeTool.IsSimpleShape_s(single_root)
    assert _label_name(single_root) == "housing"
    assert _label_srgb(color_tool2, single_root) == pytest.approx(
        (0.0, 0.5, 1.0), abs=1e-3
    )
    loaded_single = k.import_step(str(single_path))
    assert list(loaded_single) == ["housing"]
    assert k.mass_properties(loaded_single["housing"]).center_of_mass == pytest.approx(
        (8.0, 9.0, 10.0), abs=1e-5
    )

    # Invalid RGB channels raise KernelError(IO_ERROR, "export_step", ...).
    for bad_rgb in (
        (1.1, 0.0, 0.0),
        (-0.1, 0.5, 0.5),
        (math.nan, 0.0, 0.0),
        (1.0, 0.0),
        (True, 0.0, 0.0),
    ):
        with pytest.raises(KernelError) as exc:
            k.export_step(
                {"housing": (shared_box, mat4_identity())},
                str(tmp_path / "bad_color.step"),
                colors={"housing": bad_rgb},  # type: ignore[dict-item]
            )
        assert exc.value.code == "IO_ERROR"
        assert exc.value.op == "export_step"


def test_xcaf_reexport_imported_located_shape_preserves_instancing(
    k: OcctKernel, tmp_path
):
    box = k.make_box(4.0, 6.0, 8.0, Plane.xy())
    first_path = tmp_path / "first.step"
    k.export_step(
        {
            "a": (box, mat4_translate(10.0, 0.0, 0.0)),
            "b": (box, mat4_translate(30.0, 0.0, 0.0)),
        },
        str(first_path),
    )
    imported = k.import_step(str(first_path))
    imported_a = imported["a"]  # Center at (12, 3, 4), carries TopLoc_Location

    second_path = tmp_path / "second.step"
    k.export_step(
        {
            "copy_1": (imported_a, mat4_identity()),
            "copy_2": (imported_a, mat4_translate(0.0, 20.0, 0.0)),
        },
        str(second_path),
    )
    _doc, shape_tool, _color_tool = _read_xcaf_doc(str(second_path))
    all_shapes = Sequence_TDF_Label()
    shape_tool.GetShapes(all_shapes)
    simple_labels = [
        all_shapes.Value(i)
        for i in range(1, all_shapes.Length() + 1)
        if XCAFDoc_ShapeTool.IsSimpleShape_s(all_shapes.Value(i))
    ]
    assert len(simple_labels) == 1

    reloaded = k.import_step(str(second_path))
    assert set(reloaded) == {"copy_1", "copy_2"}
    assert k.mass_properties(reloaded["copy_1"]).center_of_mass == pytest.approx(
        (12.0, 3.0, 4.0), abs=1e-5
    )
    assert k.mass_properties(reloaded["copy_2"]).center_of_mass == pytest.approx(
        (12.0, 23.0, 4.0), abs=1e-5
    )


def test_export_step_backward_compatibility_and_adapters(tmp_path, monkeypatch):
    # 2-arg export_step on OcctKernel (single & multi-part).
    occt = OcctKernel()
    try:
        box = occt.make_box(10.0, 8.0, 4.0, Plane.xy())
        p_single = tmp_path / "occt_single.step"
        occt.export_step({"plate": (box, mat4_identity())}, str(p_single))
        assert set(occt.import_step(str(p_single))) == {"plate"}

        p_multi = tmp_path / "occt_multi.step"
        occt.export_step(
            {
                "plate_a": (box, mat4_identity()),
                "plate_b": (box, mat4_translate(20.0, 0.0, 0.0)),
            },
            str(p_multi),
        )
        loaded_occt = occt.import_step(str(p_multi))
        assert set(loaded_occt) == {"plate_a", "plate_b"}
        assert occt.mass_properties(
            loaded_occt["plate_b"]
        ).center_of_mass == pytest.approx((25.0, 4.0, 2.0), abs=1e-5)
    finally:
        occt.close()

    # 2-arg and kwarg export_step on ManifoldKernel.
    mf = ManifoldKernel()
    try:
        mbox = mf.make_box(10.0, 8.0, 4.0, Plane.xy())
        mp_2arg = tmp_path / "mf_2arg.step"
        mf.export_step({"plate": (mbox, mat4_identity())}, str(mp_2arg))
        assert set(mf.import_step(str(mp_2arg))) == {"plate"}

        mp_kw = tmp_path / "mf_kw.step"
        mf.export_step(
            {
                "plate": (mbox, mat4_identity()),
                "plate_2": (mbox, mat4_translate(15.0, 0.0, 0.0)),
            },
            str(mp_kw),
            colors={"plate": (1.0, 0.0, 0.0)},
            groups={"plate": "sub", "plate_2": "sub"},
        )
        loaded_mf = mf.import_step(str(mp_kw))
        assert set(loaded_mf) == {"plate", "plate_2"}
        assert mf.bounding_box(loaded_mf["plate_2"]).center == pytest.approx(
            (20.0, 4.0, 2.0)
        )
    finally:
        mf.close()

    # Native adapter preserves 2-arg compatibility and forwards kwargs when given.
    calls: list[tuple[tuple, dict]] = []

    def bridge_export_2arg(parts, path):
        calls.append(((parts, path), {}))

    binding_2arg = SimpleNamespace(
        __version__="1.0.0",
        Kernel=lambda: SimpleNamespace(
            make_box=lambda *a: 1, export_step=bridge_export_2arg
        ),
    )
    monkeypatch.setitem(sys.modules, "brep_kernel", binding_2arg)
    adapter = get_kernel("rust_brep")
    adapter.export_step({"p": (1, mat4_identity())}, "out.step")
    assert len(calls) == 1 and calls[0][1] == {}

    kw_calls: list[tuple[tuple, dict]] = []

    def bridge_export_kw(parts, path, **kwargs):
        kw_calls.append(((parts, path), kwargs))

    binding_kw = SimpleNamespace(
        __version__="1.0.0",
        Kernel=lambda: SimpleNamespace(
            make_box=lambda *a: 1, export_step=bridge_export_kw
        ),
    )
    monkeypatch.setitem(sys.modules, "brep_kernel", binding_kw)
    adapter2 = get_kernel("rust_brep")
    adapter2.export_step(
        {"p": (1, mat4_identity())},
        "out.step",
        colors={"p": (0.1, 0.2, 0.3)},
        groups={"p": "grp"},
    )
    assert kw_calls[0][1] == {
        "colors": {"p": (0.1, 0.2, 0.3)},
        "groups": {"p": "grp"},
    }
