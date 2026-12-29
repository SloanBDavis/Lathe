from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t3_t4 import grade
from evals.cases.t3_robot_arm.checks import articulation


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
        bbox=(-45, -45, 0, 312.884573, 45, 170),
        volume=217105.06,
        features=lambda r, p: articulation(r, p, 180, 35),
        unchanged=("base", "turntable", "shoulder", "shoulder_pin"),
    )
