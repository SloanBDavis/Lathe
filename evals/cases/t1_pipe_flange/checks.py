from math import cos, pi, sin, tau
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t1_t2 import Faces, verify


def specification(f: Faces, bore_diameter=16, bolt_count=6):
    r = bore_diameter / 2
    volume = pi * (40**2 * 8 + 18**2 * 6 - r * r * 14 - bolt_count * 9 * 8)
    angles = [tau * i / bolt_count for i in range(bolt_count)]
    return (
        (-40, -40, 0),
        (40, 40, 14),
        volume,
        {
            "register": f.cylinders(18, 6, [(0, 0, 11)]),
            "bore": f.cylinders(r, 14, [(0, 0, 7)]),
            "bolt_circle": f.cylinders(
                3, 8, [(28 * cos(a), 28 * sin(a), 4) for a in angles]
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
