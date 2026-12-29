import numpy as np
import pytest
from PIL import Image

from cad.runtime import renderer
from cad.runtime.models import CameraSpec, SectionPlaneSpec
from tests.test_runtime_artifacts import box


def read_png(path, size):
    with Image.open(path) as image:
        assert image.format == "PNG" and image.size == size
        pixels = np.array(image.convert("RGB"))
    assert np.any(pixels != pixels[0, 0], axis=2).mean() > 0.02
    return pixels


@pytest.fixture(params=["auto", "software"])
def headless(request, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    if request.param == "software":
        monkeypatch.setattr(renderer, "_vtk_available", lambda: False)


def test_sheet(headless, tmp_path):
    bodies = [("part", box(), None)]

    def sheet(name):
        return read_png(
            renderer.render_contact_sheet(
                bodies, tmp_path / name, width=900, height=600
            ),
            (900, 600),
        )

    pixels = sheet("sheet.png")
    np.testing.assert_array_equal(pixels, sheet("repeat.png"))
    for row in np.vsplit(pixels, 2):
        for tile in np.hsplit(row, 3):
            center = tile[45:-45, 20:-20]
            assert np.any(center != pixels[0, 0], axis=2).mean() > 0.02
    assert not np.array_equal(pixels[45:255, 20:280], pixels[345:555, 620:880])
    bodies.append(("second", box(4), (0.6, 0.5, 0.3)))
    read_png(
        renderer.render_contact_sheet(
            bodies, tmp_path / "assembly.png", "Assembly", 901, 601
        ),
        (901, 601),
    )


def test_custom(headless, tmp_path):
    bodies = [("part", box(), None)]

    def view(name, plane=None, ids=()):
        path = renderer.render_custom_view(
            bodies,
            tmp_path / name,
            CameraSpec(preset="front"),
            plane,
            [("part", i) for i in ids],
            480,
            320,
        )
        return read_png(path, (480, 320))

    normal = view("normal.png")
    plane = SectionPlaneSpec(origin=(1.5, 0, 0), normal=(1, 0, 0))
    cut = view("section.png", plane, [10])
    assert np.array_equal(cut[160, 140], cut[0, 0])
    assert not np.array_equal(normal[160, 140], normal[0, 0])
    assert cut[160, 340, 0] > 200 and cut[160, 340, 2] < 60
    assert normal[160, 340, 0] < 200
    edge = view("edge.png", ids=[50])
    assert ((edge[:, :, 0] > 200) & (edge[:, :, 2] < 60)).sum() > 100
    np.testing.assert_array_equal(normal, view("hidden.png", ids=[13]))


def test_grouped_explosion(tmp_path, monkeypatch):
    monkeypatch.setattr(renderer, "_vtk_available", lambda: False)
    bodies = [("link", box(), None), ("pin", box(4), None), ("other", box(10), None)]
    groups = {"link": "arm", "pin": "arm"}
    center = np.array([6.5, 1, 0.5])

    def centers(explode):
        # The height limits projection scale, so horizontal motion stays measurable.
        faces, _, edges, _ = renderer._geometry(
            bodies,
            np.eye(3),
            center,
            center,
            None,
            explode,
            set(),
            1200,
            100,
            1,
            body_groups=groups,
        )
        for cells in (faces, edges):
            yield cells.reshape(3, -1, 3).mean(axis=1)[:, 0]

    for before, after in zip(centers(False), centers(True)):
        assert after[1] - after[0] == pytest.approx(before[1] - before[0])
        assert after[2] - after[1] > before[2] - before[1]
        np.testing.assert_allclose(after - before, np.array([-3, -3, 5]) * 0.35 * 36)

    def sheet(name, mapping):
        return read_png(
            renderer.render_contact_sheet(
                bodies, tmp_path / name, width=900, height=600, body_groups=mapping
            ),
            (900, 600),
        )

    plain = sheet("plain.png", None)
    grouped = sheet("grouped.png", groups)
    assert np.array_equal(plain[:300], grouped[:300])
    assert not np.array_equal(plain[300:, 600:], grouped[300:, 600:])
