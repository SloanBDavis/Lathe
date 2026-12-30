from contextlib import closing
from pathlib import Path

from cad.dsl import Part, Z, build_context
from cad.kernel.occt import OcctKernel


def ensure_fixture_step(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with closing(OcctKernel()) as kernel, build_context(kernel):
        stock = Part.box(100, 60, 50)
        stock = stock.fillet(stock.edges().parallel_to(Z), 4)
        stock = stock.cut(Part.cylinder(10, 52).translate(50, 30, -1))
        stock.named("stock").export_step(dest)
    return dest
