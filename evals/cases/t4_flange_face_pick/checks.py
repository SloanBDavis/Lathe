from math import cos, sin, tau
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t3_t4 import close, cylinders, faces, grade, matches


def pattern(report, params):
    flange = report.bodies[0]
    t = params.get("thickness", 14)
    n = params.get("bolt_count", 6)
    holes = cylinders(flange, 4)
    return (
        len(holes) == n
        and all(
            any(
                matches(pt, (38 * cos(i * tau / n), 38 * sin(i * tau / n), t / 2))
                for pt in holes
            )
            for i in range(n)
        )
        and close(flange.bbox.max_pt[2], t + 12)
        and matches(cylinders(flange, 15)[0], (0, 0, (t + 12) / 2))
        and matches(cylinders(flange, 24)[0], (0, 0, t + 6))
        and any(
            f.radius == 50 and close(f.bbox.max_pt[2], t)
            for f in faces(report, "flange")
        )
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    return grade(
        __file__,
        model_path,
        report,
        kernel_name,
        starter_model_path,
        count=1,
        bbox=(-50, -50, 0, 50, 50, 26),
        volume=109069.81,
        features=pattern,
    )
