"""Common measurement and exchange gates for the single-part cases."""

from collections.abc import Callable
from math import dist, isclose, pi
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from cad.runtime import BuildOptions, build_model
from cad.runtime.models import BuildReport, EntitySummary, PickMap, Vec3Model
from cad.runtime.sandbox import export_model_step


class Faces:
    def __init__(self, entities: list[EntitySummary]):
        self.entities = entities

    def of_type(self, kind: str, radius: float | None = None):
        return [
            f
            for f in self.entities
            if f.geom_type == kind
            and (
                radius is None
                or (f.radius is not None and abs(f.radius - radius) <= 0.025)
            )
        ]

    def cylinders(
        self, radius: float, length: float, centers: list[Vec3Model], axis: int = 2
    ) -> bool:
        """Match full cylindrical walls by radius, axial extent, direction and position."""
        walls = self.of_type("cylinder", radius)
        return len(walls) == len(centers) and all(
            any(
                f.normal_or_axis
                and abs(f.normal_or_axis[axis]) > 0.99999
                and dist(f.centroid, center) <= 0.05
                and isclose(f.area_or_length, 2 * pi * radius * length, rel_tol=0.005)
                for f in walls
            )
            for center in centers
        )

    def plane(self, center: Vec3Model, area: float) -> bool:
        return any(
            dist(f.centroid, center) <= 0.05
            and isclose(f.area_or_length, area, rel_tol=0.005)
            for f in self.of_type("plane")
        )


Specification = Callable[..., tuple[Vec3Model, Vec3Model, float, dict[str, bool]]]


def gate(name, passed, detail, actual, expected):
    return {
        "name": name,
        "passed": passed,
        "detail": detail,
        "actual": actual,
        "expected": expected,
    }


def geometry(report: BuildReport, spec: Specification, params: dict):
    valid = (
        report.ok
        and len(report.bodies) == 1
        and all(
            b.valid and b.is_closed_manifold and b.solid_count == 1
            for b in report.bodies
        )
    )
    bodies = [
        {"valid": b.valid, "closed": b.is_closed_manifold, "solids": b.solid_count}
        for b in report.bodies
    ]
    gates = [
        gate(
            "valid_manifold",
            valid,
            "One closed, valid solid",
            bodies,
            [{"valid": True, "closed": True, "solids": 1}],
        )
    ]
    entities = []
    if valid and "pick_map" in report.artifacts:
        try:
            picks = PickMap.model_validate_json(
                Path(report.artifacts["pick_map"]).read_bytes()
            )
        except (OSError, ValueError):
            # Missing or corrupt evidence must fail the feature gate.
            picks = None
        if (
            picks
            and picks.content_hash == report.content_hash
            and len(picks.bodies) == 1
        ):
            entities = picks.bodies[0].faces
    lower, upper, target, features = spec(Faces(entities), **params)
    bounds = (*lower, *upper)
    bbox = report.bodies[0].bbox if len(report.bodies) == 1 else None
    actual = (*bbox.min_pt, *bbox.max_pt) if bbox else ()
    volume = sum(b.volume for b in report.bodies)
    gates.extend(
        [
            gate(
                "bbox_tolerance",
                bool(actual)
                and all(abs(a - b) <= 0.05 for a, b in zip(actual, bounds)),
                "Min and max coordinates within 0.05 mm",
                actual,
                bounds,
            ),
            gate(
                "volume_tolerance",
                isclose(volume, target, rel_tol=0.005),
                "Volume within 0.5% (mm³)",
                volume,
                target,
            ),
            gate(
                "topological_features",
                all(features.values()),
                "Measured B-Rep faces",
                features,
                dict.fromkeys(features, True),
            ),
        ]
    )
    return gates


def verify(
    case_file: str,
    model_path: Path,
    report: BuildReport,
    kernel_name: str,
    spec: Specification,
) -> dict[str, Any]:
    gates = geometry(report, spec, {})
    metadata = yaml.safe_load(Path(case_file).with_name("case.yaml").read_text())
    samples = {}
    for sweep in metadata["held_out_sweeps"]:
        params = sweep["params"]
        sample = build_model(
            model_path,
            BuildOptions(
                kernel=kernel_name, params_override=params, render_views=False
            ),
        )
        checks = geometry(sample, spec, params)
        samples[sweep["label"]] = [g for g in checks if not g["passed"]]
    gates.append(
        gate(
            "held_out_sweep",
            bool(samples) and not any(samples.values()),
            "Failed geometry gates by sample",
            samples,
            {k: [] for k in samples},
        )
    )

    metrics = {
        "volume": sum(b.volume for b in report.bodies),
        "body_count": len(report.bodies),
    }
    try:
        with TemporaryDirectory() as tmp:
            result = export_model_step(
                model_path,
                Path(tmp) / "part.step",
                BuildOptions(kernel=kernel_name, render_views=False),
                verify_roundtrip=True,
            )
        drift = result["volume_drift_pct"]
        metrics["volume_drift_pct"] = drift
        passed = (
            result["roundtrip_valid"]
            and result["imported_body_count"] == 1
            and drift < 0.5
        )
        gates.append(
            gate(
                "step_roundtrip",
                passed,
                "Valid STEP reimport, volume drift (%)",
                drift,
                "< 0.5",
            )
        )
    except (RuntimeError, OSError) as exc:
        gates.append(
            gate(
                "step_roundtrip",
                False,
                "STEP exchange failed",
                str(exc),
                "valid reimport",
            )
        )
    return {
        "passed": all(g["passed"] for g in gates),
        "gates": gates,
        "metrics": metrics,
    }
