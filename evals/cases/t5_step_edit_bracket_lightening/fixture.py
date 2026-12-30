from contextlib import closing
from pathlib import Path

from cad.dsl import Part, build_context
from cad.kernel.occt import OcctKernel


def ensure_fixture_step(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with closing(OcctKernel()) as kernel, build_context(kernel):
        stock = Part.box(120, 80, 24).cut(Part.cylinder(6, 26).translate(60, 40, -1))
        stock.named("stock").export_step(dest)
    return dest
