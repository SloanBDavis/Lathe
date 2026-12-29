from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t3_t4 import bodies, close, cylinders, grade


def travel(report, params):
    parts = bodies(report)
    gap = params.get("jaw_opening", 45)
    slide = parts["moving"]
    return (
        close(slide.bbox.min_pt[0], gap)
        and close(parts["handle"].center_of_mass[0], gap + 40)
        and close(parts["screw"].bbox.max_pt[0], gap + 50)
        and len(cylinders(slide, 6.2)) == 2
        and len(cylinders(slide, 7.15)) == 1
        and all(cylinders(parts[f"rail_{i}"], 6) for i in range(2))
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
        count=7,
        bbox=(-70, -40, 0, 115, 40, 60),
        volume=311396.27,
        features=travel,
    )
