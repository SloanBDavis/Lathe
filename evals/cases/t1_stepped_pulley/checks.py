from math import asin, pi, sqrt
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t1_t2 import Faces, verify


def specification(f: Faces, hub_height=8, bore_diameter=12):
    r = bore_diameter / 2
    height = 10 + hub_height
    # Two lands, two conical frusta and a straight groove floor.
    rim = pi * (4 * 400 + 4 * (400 + 320 + 256) / 3 + 2 * 256)
    overlap = 2 * sqrt(r * r - 4) + r * r * asin(2 / r)
    void = pi * r * r + 4 * (r + 2) - overlap
    volume = rim + pi * 144 * hub_height - void * height
    return (
        (-20, -20, 0),
        (20, 20, height),
        volume,
        {
            "hub": f.cylinders(12, hub_height, [(0, 0, 10 + hub_height / 2)]),
            "groove": len(f.of_type("cone")) == 2 and f.cylinders(16, 2, [(0, 0, 5)]),
            "bore": len(f.of_type("cylinder", r)) == 1,
            "keyway": f.plane((r + 2, 0, height / 2), 4 * height),
        },
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    return verify(__file__, model_path, report, kernel_name, specification)
