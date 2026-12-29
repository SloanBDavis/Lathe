from math import pi, sin
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t1_t2 import Faces, verify


def specification(f: Faces, length=90, outlet_diameter=60):
    r = outlet_diameter / 2

    def loft_volume(side, radius):
        # Each straight side maps linearly to a quarter arc. Integrating
        # section area along Z gives a mixed term using the mean arc offset.
        mean_offset = radius * sin(pi / 4) / (pi / 4)
        return length / 3 * (side**2 + 2 * side * mean_offset + pi * radius**2)

    flanges = 5 * (104**2 - 80**2 + pi * ((r + 12) ** 2 - r**2))
    volume = loft_volume(84, r + 2) - loft_volume(80, r) + flanges
    return (
        (-52, -52, -5),
        (52, 52, length + 5),
        volume,
        {
            "inlet": f.plane((0, 0, -5), 104**2 - 80**2),
            "outlet": f.plane((0, 0, length + 5), pi * ((r + 12) ** 2 - r * r)),
            "passage": f.cylinders(r, 5, [(0, 0, length + 2.5)]),
            "skins": sum(
                w.bbox.max_pt[2] - w.bbox.min_pt[2] >= length - 0.05
                for w in f.of_type("nurbs")
            )
            >= 8,
        },
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    return verify(__file__, model_path, report, kernel_name, specification)
