from math import asin, pi, sqrt
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t3_t4 import close, cylinders, faces, grade, matches

BLANK = pi * (15**2 * 80 + 10**2 * 30)


def removed(depth):
    # Integrate sqrt(R²-x²) - floor across the full slot width.
    half = 4
    return 50 * (half * sqrt(225 - half**2) + 225 * asin(half / 15) - 8 * (15 - depth))


def keyway(report, params):
    depth = params.get("depth", 3)
    shaft = report.bodies[0]
    return (
        close(BLANK - shaft.volume, removed(depth))
        and matches(cylinders(shaft, 10)[0], (0, 0, 95))
        and len(cylinders(shaft, 15)) == 1
        and any(
            f.geom_type == "plane"
            and matches(f.bbox.min_pt, (-4, 15 - depth, 15))
            and matches(f.bbox.max_pt, (4, 15 - depth, 65))
            for f in faces(report, "shaft")
        )
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    def removal(gate):
        actual = BLANK - report.bodies[0].volume
        gate("keyway_volume", close(actual, removed(3)), actual, removed(3))

    return grade(
        __file__,
        model_path,
        report,
        kernel_name,
        starter_model_path,
        count=1,
        bbox=(-15, -15, 0, 15, 15, 110),
        volume=BLANK - removed(3),
        features=keyway,
        extra=removal,
    )
