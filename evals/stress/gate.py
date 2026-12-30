"""Check strict OCCT recovery from JSON. Run with python -m evals.stress.gate."""

import argparse
import json
from pathlib import Path

from .cases import STRESS_CASES
from .runner import proven_tangent_contact
from .schema import StressScorecard

# Alternative constructions verified with the same local oracles and validator.
# Other self-interference reports remain diagnostic pending independent evidence.
WITNESSED = frozenset(
    {
        "collapsing_offset",
        "eccentric_erosion",
        "competing_roots",
        "paired_lip_chamfers",
        "exhausted_round",
        "thin_concave_return",
        "split_stock",
        "nozzle_seam",
    }
)


def _rows(card):
    rows = [r for r in card.results if r.kernel == "occt"]
    by_id = {r.case_id: r for r in rows}
    if (
        card.corpus_version != 2
        or len(rows) != len(by_id)
        or set(by_id) != {s.case_id for s in STRESS_CASES}
    ):
        raise ValueError("Expected a complete, unique OCCT v2 scorecard")
    for spec in STRESS_CASES:
        row = by_id[spec.case_id]
        if (
            row.kind,
            row.oracle_version,
            row.tolerance_mm,
            row.required_operation,
            row.category,
        ) != (
            spec.kind,
            spec.oracle_version,
            spec.tolerance_mm,
            spec.required_operation,
            spec.category,
        ):
            raise ValueError(f"Definition mismatch for {row.case_id}")
        if (
            row.status not in ("pass", "fail")
            or row.passed != (row.status == "pass")
            or row.details.get("cleanup_errors")
            or row.passed != (row.error_code is None)
            or row.error_code
            in {
                "WORKER_ERROR",
                "WORKER_EXIT",
                "KERNEL_UNAVAILABLE",
                "INVALID_FIXTURE",
                "CLEANUP_FAILED",
            }
        ):
            raise ValueError(f"Incomplete evidence for {row.case_id}: {row.error_code}")
    return by_id


def recovery_gate(baseline, current, disabled=None):
    """Recompute from individual rows. A filtered comparison cannot certify recovery."""
    before, after = _rows(baseline), _rows(current)
    off = _rows(disabled) if disabled else {}
    failures = []
    strict = set()
    positives = {k for k, r in before.items() if r.kind == "positive"}
    controls = set(before) - positives
    old = {k for k in positives if before[k].passed}
    frozen = json.loads(Path(__file__).with_name("v2.json").read_text())
    if (
        old != {k for k, code in frozen.items() if code is None}
        or any(before[k].error_code != frozen[k] for k in positives)
        or any(
            not before[k].passed
            or before[k].details.get("rejection", {}).get("code") != frozen[k]
            for k in controls
        )
    ):
        raise ValueError("Expected the frozen pre-T030 OCCT baseline")
    for key, row in after.items():
        if off and (off[key].fallbacks or off[key].fallback_count):
            failures.append(f"{key} logged recovery while disabled")
        if row.fallback_count != len(row.fallbacks):
            failures.append(f"{key} fallback count mismatch")
        for event in row.fallbacks:
            if not (
                all(event.get(k) for k in ("op", "strategy", "reason"))
                and all(
                    isinstance(event.get(k), dict)
                    for k in ("original_params", "applied_params")
                )
                and isinstance(event.get("geometry_changed"), bool)
            ):
                failures.append(f"{key} incomplete fallback telemetry")
        if (
            key in positives
            and off
            and row.passed != off[key].passed
            and not row.fallbacks
        ):
            failures.append(f"{key} outcome changed without recovery evidence")
        if not row.passed:
            continue
        if any(f.get("geometry_changed") for f in row.fallbacks):
            failures.append(f"{key} counted altered geometry")
            continue
        if key in controls:
            if row.details.get("rejection", {}).get("code") != before[key].details[
                "rejection"
            ]["code"] and not (
                key == "tangent_cylinders"
                and row.details.get("rejection", {}).get("code") == "BOOLEAN_FAILED"
                and proven_tangent_contact(row.details)
            ):
                failures.append(f"{key} wrong diagnostic")
        elif not row.valid_manifold:
            failures.append(f"{key} invalid positive")
            continue
        if (
            key in positives
            and row.fallbacks
            and (
                key not in off
                or off[key].passed
                or off[key].fallbacks
                or not off[key].error_code
            )
        ):
            failures.append(f"{key} lacks a failing recovery-disabled run")
        strict.add(key)
    for key in sorted((old | controls) - strict):
        failures.append(f"{key} regression")
    if len(strict & positives) < 65:
        failures.append("Fewer than 65 strict positives")
    if len(strict & WITNESSED) * 2 < len(WITNESSED):
        failures.append("Fewer than half the witnessed failures recovered")
    groups = {
        "targeted": {
            k
            for k in positives
            if after[k].category
            in {"hard_booleans", "fillets_chamfers", "shells_offsets", "healing_repair"}
        },
        "sweeps_lofts": {k for k in positives if after[k].category == "sweeps_lofts"},
        "controls": controls,
    }
    return {
        "passed": not failures,
        "failures": failures,
        "strict_positives": len(strict & positives),
        "recovered": sorted((strict & positives) - old),
        "witnessed_recoveries": sorted(strict & WITNESSED),
        "altered_geometry_passes": sorted(
            k for k in positives if after[k].details.get("altered_geometry_pass")
        ),
        "breakdown": {
            group: [len(strict & keys), len(keys)] for group, keys in groups.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--disabled", type=Path)
    args = parser.parse_args()
    try:
        result = recovery_gate(
            *(
                StressScorecard.model_validate_json(p.read_bytes()) if p else None
                for p in (args.baseline, args.current, args.disabled)
            )
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
