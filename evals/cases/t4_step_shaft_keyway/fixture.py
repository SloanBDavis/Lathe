import re
from pathlib import Path

from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import Plane, mat4_identity


def ensure_fixture_step(path: Path) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        kernel = OcctKernel()
        try:
            journal = kernel.make_cylinder(15, 80, Plane.xy())
            end = kernel.make_cylinder(10, 30, Plane.xy(80))
            shaft = kernel.boolean("union", journal, [end])
            kernel.export_step({"shaft": (shaft, mat4_identity())}, str(path))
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
