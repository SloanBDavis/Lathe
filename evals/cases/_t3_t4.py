"""Common measurement and grading code for assembly and revision cases."""

import ast
import difflib
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from cad.runtime import BuildOptions, build_model
from cad.runtime.models import PickMap
from cad.runtime.sandbox import export_model_step


def close(a, b):
    return isclose(a, b, abs_tol=1e-4)


def bounds(bodies):
    return bounds_from_boxes([b.bbox for b in bodies])


def bounds_from_boxes(boxes):
    return tuple(min(v) for v in zip(*(b.min_pt for b in boxes))) + tuple(
        max(v) for v in zip(*(b.max_pt for b in boxes))
    )


def matches(actual, expected):
    return len(actual) == len(expected) and all(
        close(x, y) for x, y in zip(actual, expected)
    )


def bodies(report):
    return {b.name: b for b in report.bodies}


def cylinders(body, radius):
    return [f["centroid"] for f in body.hole_summary if close(f["radius"], radius)]


def faces(report, name):
    pick = PickMap.model_validate_json(Path(report.artifacts["pick_map"]).read_text())
    return next(b.faces for b in pick.bodies if b.name == name)


def valid(report, count):
    return (
        report.ok
        and len(bodies(report)) == len(report.bodies) == count
        and all(
            b.valid and b.is_closed_manifold and b.solid_count == 1
            for b in report.bodies
        )
    )


def clear(report):
    return all(i.overlap_volume <= 1e-3 for i in report.interferences)


def changed_lines(before, after):
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), n=0)
    return sum(line.startswith(("+", "-")) for line in list(diff)[2:])


def grade(
    case_file,
    model_path,
    report,
    kernel_name,
    starter_model_path,
    *,
    count,
    bbox,
    volume,
    features,
    unchanged=(),
    extra=None,
    check_interference=True,
):
    case = Path(case_file).parent
    spec = yaml.safe_load((case / "case.yaml").read_text())
    model_path = Path(model_path)
    gates = []
    metrics = {
        "volume": sum(b.volume for b in report.bodies),
        "body_count": len(report.bodies),
    }

    def gate(name, passed, actual, expected):
        gates.append(
            {
                "name": name,
                "passed": bool(passed),
                "detail": "" if passed else f"Expected {expected}, got {actual}",
                "actual": actual,
                "expected": expected,
            }
        )

    def result():
        return {
            "passed": all(g["passed"] for g in gates),
            "gates": gates,
            "metrics": metrics,
        }

    gate("valid_manifold", valid(report, count), len(report.bodies), count)
    if not report.ok or not report.bodies:
        return result()
    actual = bounds(report.bodies)
    gate("bbox_tolerance", matches(actual, bbox), actual, bbox)
    gate(
        "volume_tolerance",
        isclose(metrics["volume"], volume, rel_tol=0.005),
        metrics["volume"],
        volume,
    )
    if check_interference:
        gate(
            "zero_interference",
            clear(report),
            [i.model_dump() for i in report.interferences],
            [],
        )
    options = BuildOptions(kernel=kernel_name, render_views=False, use_cache=False)
    try:
        if spec["tier"] == 4:
            starter = Path(starter_model_path or case / spec["starter_model"])
            source = model_path.read_text()
            lines = changed_lines(starter.read_text(), source)
            metrics["diff_lines"] = lines
            gate(
                "revision_locality",
                0 < lines < spec["max_diff_lines"],
                lines,
                f"0 < changed lines < {spec['max_diff_lines']}",
            )
            if unchanged:
                original = build_model(starter, options)
                old, new = bodies(original), bodies(report)
                preserved = [
                    name
                    for name in unchanged
                    if original.ok
                    and name in old
                    and name in new
                    and close(old[name].volume, new[name].volume)
                    and matches(bounds([old[name]]), bounds([new[name]]))
                    and old[name].face_count == new[name].face_count
                ]
                gate(
                    "unchanged_parts",
                    len(preserved) == len(unchanged),
                    preserved,
                    list(unchanged),
                )
            if "fixture_module" in spec:
                imported = any(
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and ast.unparse(n.func) == "Part.import_step"
                    for n in ast.walk(ast.parse(source))
                )
                gate("step_import", imported, imported, True)
        if extra:
            extra(gate)
        ok = features(report, {})
        gate("topological_features", ok, ok, True)
        for sample in spec["held_out_sweeps"]:
            params = sample["params"]
            trial = build_model(
                model_path,
                BuildOptions(
                    kernel=kernel_name,
                    params_override=params,
                    render_views=False,
                    use_cache=False,
                ),
            )
            passed = (
                valid(trial, count)
                and (not check_interference or clear(trial))
                and features(trial, params)
            )
            gate(
                "held_out_sweep",
                passed,
                {
                    "sample": sample["label"],
                    "passed": passed,
                    "errors": [e.message for e in trial.errors],
                },
                True,
            )
        with TemporaryDirectory() as tmp:
            step = export_model_step(
                model_path, Path(tmp) / "assembly.step", options, verify_roundtrip=True
            )
        drift = step.get("volume_drift_pct")
        metrics["volume_drift_pct"] = drift
        gate(
            "step_roundtrip",
            step.get("roundtrip_valid")
            and drift < 0.5
            and step["imported_body_count"] == count,
            drift,
            "valid, <0.5% volume drift",
        )
    except (
        KeyError,
        ValueError,
        IndexError,
        StopIteration,
        OSError,
        RuntimeError,
        SyntaxError,
    ) as exc:
        gate("verification", False, str(exc), "all required geometry and artifacts")
    return result()
