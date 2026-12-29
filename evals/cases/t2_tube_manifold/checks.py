from math import pi
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t1_t2 import Faces, verify


def specification(f: Faces, bend_radius=40, bore_diameter=20):
    r = bore_diameter / 2
    length = 65 + pi * bend_radius / 2
    volume = pi * ((169 - r * r) * length + 6 * (28**2 - r * r - 18))
    bores = f.of_type("cylinder", r)
    return (
        (-28, -28, -6),
        (bend_radius + 35, 28, bend_radius + 43),
        volume,
        {
            "bend": len(f.of_type("torus", bend_radius)) == 2,
            "passage": all(
                any(
                    w.normal_or_axis and abs(w.normal_or_axis[axis]) > 0.999
                    for w in bores
                )
                for axis in (0, 2)
            ),
            "bolts": f.cylinders(3, 6, [(-20, 0, -3), (20, 0, -3)]),
            "tube": len(f.of_type("cylinder", 13)) == 2,
        },
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    return verify(__file__, model_path, report, kernel_name, specification)
