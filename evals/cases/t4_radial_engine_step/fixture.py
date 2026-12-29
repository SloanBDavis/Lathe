import os
import re
import shutil
from math import cos, sin, tau
from pathlib import Path

from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import Plane, mat4_identity


def ensure_fixture_step(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    source = os.getenv("CAD_RADIAL_ENGINE_STEP")
    if source and Path(source).is_file():
        if Path(source).resolve() != path.resolve():
            shutil.copyfile(source, path)
    elif not path.exists():
        kernel = OcctKernel()
        try:
            kernel.export_step(engine(kernel), str(path))
            # OCCT embeds the wall clock in the STEP header.
            data = path.read_bytes()
            path.write_bytes(
                re.sub(
                    rb"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}",
                    b"2000-01-01T00:00:00",
                    data,
                    count=1,
                )
            )
        finally:
            kernel.close()
    return path


def engine(kernel):
    parts = {}

    def add(name, shape):
        parts[name] = (shape, mat4_identity())

    def tube(outer, inner, length, plane):
        return kernel.boolean(
            "cut",
            kernel.make_cylinder(outer, length, plane),
            [kernel.make_cylinder(inner, length, plane)],
        )

    add("prop_shaft", kernel.make_cylinder(7, 82, Plane.xy(-28)))
    for name, z in (("front", 13), ("rear", -22)):
        add("crankcase_" + name, tube(38, 7.2, 9, Plane.xy(z)))
    for i in range(7):
        angle = tau * i / 7
        c, s = cos(angle), sin(angle)

        def radial(r, c=c, s=s):
            return Plane((r * c, r * s, 0), (c, s, 0), (0, 0, 1))

        add(f"cylinder_{i}", tube(12, 9, 44, radial(35)))
        add(f"piston_{i}", kernel.make_cylinder(8.8, 14, radial(52)))
        name = f"articulated_rod_{i}" if i else "master_rod"
        add(name, kernel.make_cylinder(3 if i else 4, 45, radial(7)))
    return parts
