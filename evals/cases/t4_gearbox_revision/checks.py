from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from evals.cases._t3_t4 import grade
from evals.cases.t3_spur_gearbox.checks import mesh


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
        count=13,
        bbox=(-28, -68, 0, 148, 68, 38),
        volume=246177.75,
        features=lambda r, p: mesh(r, p, 60),
        unchanged=("input", "input_shaft"),
    )
