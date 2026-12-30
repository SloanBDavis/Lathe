from contextlib import closing
from pathlib import Path

from cad.dsl import Part, Z, build_context
from cad.kernel.occt import OcctKernel


def ensure_fixture_step(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with closing(OcctKernel()) as kernel, build_context(kernel):
        stock = Part.cylinder(60, 12).union(Part.cylinder(25, 42).translate(0, 0, 12))
        stock = stock.cut(Part.cylinder(15, 56).translate(0, 0, -1))
        for i in range(4):
            stock = stock.cut(
                Part.cylinder(5, 14).translate(48, 0, -1).rotate(Z, 45 + 90 * i)
            )
        stock.named("stock").export_step(dest)
    return dest
