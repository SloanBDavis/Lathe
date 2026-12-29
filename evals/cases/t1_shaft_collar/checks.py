from math import asin, pi, sqrt
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t1_t2 import Faces, verify


def specification(f: Faces, slot_width=2, bore_diameter=20):
    half = slot_width / 2
    xmax = sqrt(22**2 - half**2)
    xmin = sqrt((bore_diameter / 2) ** 2 - half**2)
    r = bore_diameter / 2
    # Integrate the Y span of the drill inside the split ring in vertical strips.
    dx = 5 / 500
    drilled = 0
    for i in range(500):
        x = 13.5 + (i + 0.5) * dx
        drilled += 4 * sqrt(2.5**2 - (x - 16) ** 2) * (sqrt(22**2 - x * x) - half) * dx
    slit = half * (xmax - xmin) + 22**2 * asin(half / 22) - r * r * asin(half / r)
    volume = 14 * (pi * (22**2 - r * r) - slit) - drilled

    # The cross drill removes an off-center circle from each flat jaw.
    jaw = (xmax - xmin) * 14
    hole = pi * 2.5**2
    center = (jaw * (xmin + xmax) / 2 - hole * 16) / (jaw - hole)
    cross = f.of_type("cylinder", 2.5)
    return (
        (-22, -22, 0),
        (xmax, 22, 14),
        volume,
        {
            "bore": len(f.of_type("cylinder", bore_diameter / 2)) == 1,
            "slit": all(f.plane((center, y, 7), jaw - hole) for y in (-half, half)),
            "bolt": len(cross) == 2
            and all(
                w.normal_or_axis
                and abs(w.normal_or_axis[1]) > 0.999
                and abs(w.centroid[2] - 7) < 0.05
                and abs(w.bbox.min_pt[0] - 13.5) < 0.05
                for w in cross
            ),
        },
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    return verify(__file__, model_path, report, kernel_name, specification)
