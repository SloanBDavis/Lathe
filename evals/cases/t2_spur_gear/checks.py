from math import atan, cos, pi, radians, sqrt, tan
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t1_t2 import Faces, verify


def specification(f: Faces, z=20, module=2, face_width=10, bore_diameter=12):
    pitch = module * z / 2
    tip, root = pitch + module, pitch - 1.25 * module
    pressure = radians(20)
    base = pitch * cos(pressure)
    # Integrate the angular tooth width in concentric strips above the root.
    dr = (tip - root) / 500
    area = pi * (root**2 - (bore_diameter / 2) ** 2)
    for i in range(500):
        r = root + (i + 0.5) * dr
        t = sqrt(max(0, (r / base) ** 2 - 1))
        area += z * r * dr * (pi / z + 2 * (tan(pressure) - pressure - t + atan(t)))
    return (
        (-tip, -tip, 0),
        (tip, tip, face_width),
        area * face_width,
        {
            "bore": f.cylinders(
                bore_diameter / 2, face_width, [(0, 0, face_width / 2)]
            ),
            "tip_lands": len(f.of_type("cylinder", tip)) == z,
            "root_spaces": len(f.of_type("cylinder", root)) == z,
            "curved_flanks": len(f.of_type("nurbs")) == 2 * z,
        },
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    return verify(__file__, model_path, report, kernel_name, specification)
