from math import acos, pi, radians, sin, sqrt, tan
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t1_t2 import Faces, verify


def specification(f: Faces, draft=3, height=35):
    slope = tan(radians(draft))
    inset = height * slope
    # Integrate the rectangular sections, then subtract the machined pocket.
    volume = height * (80 * 60 - 140 * inset + 4 * inset**2 / 3) - 64 * 44 * (
        height - 6
    )
    # Only the part of each circular lug outside the taper adds material.
    dz = 8 / 100
    for i in range(100):
        d = 6 + (i + 0.5) * dz * slope
        overlap = 121 * acos(d / 11) - d * sqrt(121 - d * d)
        volume += 2 * dz * (pi * (121 - 3.5**2) - overlap)
    return (
        (-57, -30, 0),
        (57, 30, height),
        volume,
        {
            "draft": sum(
                abs(w.normal_or_axis[2] - sin(radians(draft))) < 0.001
                for w in f.of_type("plane")
                if w.normal_or_axis
            )
            == 4,
            "floor": f.plane((0, 0, 6), 64 * 44),
            "ear_bores": f.cylinders(3.5, 8, [(-46, 0, 4), (46, 0, 4)]),
            "round_ears": len(f.of_type("cylinder", 11)) >= 2,
        },
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    return verify(__file__, model_path, report, kernel_name, specification)
