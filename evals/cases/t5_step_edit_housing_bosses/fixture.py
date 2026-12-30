from contextlib import closing
from pathlib import Path

from cad.dsl import Part, Z, build_context
from cad.kernel.occt import OcctKernel


def ensure_fixture_step(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with closing(OcctKernel()) as kernel, build_context(kernel):
        stock = Part.box(100, 70, 50)
        stock = stock.fillet(stock.edges().parallel_to(Z), 5)
        stock = stock.cut(Part.box(80, 50, 42).translate(10, 10, 10))
        stock.named("stock").export_step(dest)
    return dest
