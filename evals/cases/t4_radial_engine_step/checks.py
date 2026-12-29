from contextlib import closing
from pathlib import Path
from typing import Any

from cad.kernel import get_kernel
from cad.runtime.models import BuildReport
from evals.cases._t3_t4 import bounds, bounds_from_boxes, close, grade, matches


def run_checks(
    model_path: Path,
    report: BuildReport,
    kernel_name: str = "occt",
    starter_model_path: Path | None = None,
) -> dict[str, Any]:
    with closing(get_kernel("occt")) as kernel:
        shapes = kernel.import_step(str(Path(model_path).with_name("fixture.step")))
        boxes = {name: kernel.bounding_box(s) for name, s in shapes.items()}
        volumes = {name: kernel.mass_properties(s).volume for name, s in shapes.items()}

    def fidelity(trial, params):
        dz = params.get("axial_offset", 0)
        for body in trial.bodies:
            box = boxes[body.name]
            expected = tuple(
                x + dz if i % 3 == 2 else x
                for i, x in enumerate(box.min_pt + box.max_pt)
            )
            if not matches(bounds([body]), expected) or not close(
                body.volume, volumes[body.name]
            ):
                return False
        return True

    def budget(gate):
        gate("solid_count", len(report.bodies) >= 24, len(report.bodies), ">=24")
        gate(
            "import_latency",
            report.build_time_ms < 15000,
            report.build_time_ms,
            "<15000 ms",
        )

    return grade(
        __file__,
        model_path,
        report,
        kernel_name,
        starter_model_path,
        count=len(boxes),
        bbox=bounds_from_boxes(boxes.values()),
        volume=sum(volumes.values()),
        features=fidelity,
        extra=budget,
        check_interference=False,
    )
