from math import cos, radians, sin
from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t3_t4 import bodies, close, cylinders, grade, matches


def articulation(report, overrides, span, gap):
    parts = bodies(report)
    angle = radians(overrides.get("shoulder_angle_deg", 30))
    length = overrides.get("upper_span", span)
    pins = sorted(cylinders(parts["upper"], 4))
    return (
        len(pins) == 2
        and matches(pins[0], (0, 6, 70))
        and matches(pins[1], (length * cos(angle), 6, 70 + length * sin(angle)))
        and close(
            parts["right"].bbox.min_pt[1] - parts["left"].bbox.max_pt[1],
            overrides.get("jaw_opening", gap),
        )
        and close(parts["palm"].bbox.min_pt[0], pins[1][0] + 110)
        and len(cylinders(parts["forearm"], 4)) == 2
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
        count=10,
        bbox=(-45, -45, 0, 295.564065, 45, 160),
        volume=212305.06,
        features=lambda r, p: articulation(r, p, 160, 20),
    )
