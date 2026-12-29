from pathlib import Path
from typing import Any

from cad.runtime.models import BuildReport
from cad.runtime.sandbox import BuildOptions, measure_model
from evals.cases._t3_t4 import bodies, close, cylinders, grade, matches


def journal(report, params):
    parts = bodies(report)
    radius = params.get("shaft_radius", 10)
    seats = [
        ("housing", 18.2),
        ("bushing", 18),
        ("bushing", radius + 0.15),
        ("shaft", radius),
    ]
    return (
        len(cylinders(parts["housing"], 4.5)) == 4
        and len(cylinders(parts["collar"], radius)) == 1
        and all(matches(cylinders(parts[name], r)[0], (0, 0, 38)) for name, r in seats)
    )


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    def clearance(gate):
        for name, gap in (("shaft", 0.15), ("housing", 0.2)):
            distance = measure_model(
                model_path,
                name,
                "bushing",
                BuildOptions(kernel=kernel_name, render_views=False),
            )["min_distance"]["distance"]
            gate(name + "_clearance", close(distance, gap), distance, gap)

    return grade(
        __file__,
        model_path,
        report,
        kernel_name,
        starter_model_path,
        count=4,
        bbox=(-60, -60, 0, 60, 60, 66),
        volume=159703.37,
        features=journal,
        extra=clearance,
    )
