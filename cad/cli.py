"""Unified CLI entrypoint for the agent-native CAD system."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cad._export_paths import check_output_path as _check_output_path


def _parse_param_value(raw: str) -> Any:
    """Parse a CLI --param value as JSON (numbers, bools, lists) or fallback string."""
    stripped = raw.strip()
    if stripped == "True":
        return True
    if stripped == "False":
        return False
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return raw


def _parse_params(items: Sequence[str]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --param value {item!r}: expected key=val")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid --param value {item!r}: empty key")
        params[key] = _parse_param_value(raw_val)
    return params


def _parse_highlights(items: Sequence[str]) -> list[dict[str, Any]]:
    highlights: list[dict[str, Any]] = []
    for item in items:
        if ":" not in item:
            raise ValueError(
                f"Invalid --highlight value {item!r}: expected body:id"
            )
        body, raw_id = item.rsplit(":", 1)
        body = body.strip()
        if not body:
            raise ValueError(f"Invalid --highlight value {item!r}: empty body name")
        try:
            entity_id = int(raw_id.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid --highlight value {item!r}: entity id must be an integer"
            ) from exc
        highlights.append({"body": body, "id": entity_id})
    return highlights


def _parse_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    return parts or None


def _parse_tiers(raw: str | None) -> list[int] | None:
    parts = _parse_csv(raw)
    if parts is None:
        return None
    tiers: list[int] = []
    for part in parts:
        try:
            tiers.append(int(part))
        except ValueError as exc:
            raise ValueError(f"Invalid tier {part!r}: expected integer") from exc
    return tiers


def _format_build_summary(report: Any) -> str:
    status = "OK" if report.ok else "FAILED"
    lines = [
        (
            f"Status: {status} (stage {report.stage_reached}/3, "
            f"kernel={report.kernel}, time={report.build_time_ms:.1f} ms)"
        ),
        f"Model: {report.model_path}",
    ]

    if report.bodies:
        lines.append(f"Bodies ({len(report.bodies)}):")
        for body in report.bodies:
            bmin = body.bbox.min_pt
            bmax = body.bbox.max_pt
            dx = bmax[0] - bmin[0]
            dy = bmax[1] - bmin[1]
            dz = bmax[2] - bmin[2]
            validity = (
                "valid/manifold"
                if (body.valid and body.is_closed_manifold)
                else "INVALID"
            )
            lines.append(
                f"  - {body.name}: {validity}, solids={body.solid_count}, "
                f"vol={body.volume:.2f} mm^3, "
                f"bbox=[({bmin[0]:.2f}, {bmin[1]:.2f}, {bmin[2]:.2f}) -> "
                f"({bmax[0]:.2f}, {bmax[1]:.2f}, {bmax[2]:.2f})] "
                f"({dx:.2f} x {dy:.2f} x {dz:.2f} mm)"
            )
    else:
        lines.append("Bodies: none")

    if report.interferences:
        lines.append(f"Interferences ({len(report.interferences)}):")
        for inter in report.interferences:
            lines.append(
                f"  - {inter.part_a} <-> {inter.part_b}: "
                f"overlap={inter.overlap_volume:.4f} mm^3, "
                f"min_dist={inter.min_distance:.4f} mm"
            )
    else:
        lines.append("Interferences: none")

    if report.clearances:
        lines.append(f"Clearance violations: {len(report.clearances)}")

    if report.assertions:
        passed_n = sum(1 for a in report.assertions if a.passed)
        lines.append(f"Assertions: {passed_n}/{len(report.assertions)} passed")
        measurements = []
        for assertion in report.assertions:
            if not assertion.passed:
                lines.append(
                    f"  - FAIL {assertion.name}: {assertion.message} "
                    f"(actual={assertion.actual}, expected={assertion.expected})"
                )
            elif assertion.actual is not None and not isinstance(assertion.actual, bool):
                measurements.append(assertion)
        for assertion in measurements[:8]:
            detail = f" ({assertion.message})" if assertion.message else ""
            lines.append(f"  - PASS {assertion.name}: actual={assertion.actual}{detail}")
        if len(measurements) > 8:
            lines.append(f"  ... {len(measurements) - 8} more measurements (see --json)")

    if report.sweep is not None and report.sweep.ran:
        sweep_status = "PASS" if report.sweep.passed else "FAIL"
        passed_samples = sum(1 for s in report.sweep.samples if s.ok)
        lines.append(
            f"Sweep: {sweep_status} ({passed_samples}/{len(report.sweep.samples)} samples)"
        )
        for sample in report.sweep.samples:
            if not sample.ok:
                lines.append(
                    f"  - FAIL {sample.label} ({sample.params}): {sample.error}"
                )

    if "contact_sheet" in report.artifacts:
        lines.append(f"Contact sheet: {report.artifacts['contact_sheet']}")

    fallbacks = getattr(report, "fallbacks", None) or []
    if fallbacks:
        lines.append(f"Fallbacks ({len(fallbacks)}):")
        for fb in fallbacks:
            changed = " [GEOMETRY CHANGED]" if fb.geometry_changed else ""
            lines.append(
                f"  - {fb.op} ({fb.strategy}){changed}: {fb.reason} "
                f"(original={fb.original_params}, applied={fb.applied_params})"
            )

    if report.errors:
        lines.append(f"Errors ({len(report.errors)}):")
        for err in report.errors:
            loc = f" (line {err.line})" if err.line is not None else ""
            op = f" [{err.op}]" if err.op else ""
            lines.append(
                f"  - Stage {err.stage} {err.code}{op}{loc}: {err.message}"
            )

    return "\n".join(lines)


def _cmd_build(args: argparse.Namespace) -> int:
    from cad.runtime.sandbox import BuildOptions, build_model

    params_override = _parse_params(args.param) if args.param else None
    options = BuildOptions(
        kernel=args.kernel,
        params_override=params_override,
        timeout_s=args.timeout if args.timeout is not None else BuildOptions.timeout_s,
        run_sweep=args.sweep,
        render_views=not args.no_render,
        use_cache=not args.no_cache,
    )
    report = build_model(args.model, options)
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(_format_build_summary(report))
    return 0 if report.ok else 1


def _cmd_inspect(args: argparse.Namespace) -> int:
    from cad.agent.tools import CadToolset

    model_path = Path(args.model).resolve()
    toolset = CadToolset(
        workspace=model_path.parent,
        default_model=model_path.name,
        default_kernel=args.kernel,
    )
    entity_filter: dict[str, Any] = {"limit": args.limit}
    if args.geom_type is not None:
        entity_filter["geom_type"] = args.geom_type
    if args.radius is not None:
        entity_filter["radius"] = args.radius
    if args.radius_tol is not None:
        entity_filter["radius_tol"] = args.radius_tol
    if args.normal_axis is not None:
        entity_filter["normal_axis"] = args.normal_axis
    if args.min_area is not None:
        entity_filter["min_area"] = args.min_area
    if args.max_area is not None:
        entity_filter["max_area"] = args.max_area
    if args.provenance_contains is not None:
        entity_filter["provenance_contains"] = args.provenance_contains

    result = toolset.inspect_entities(
        body=args.body,
        kind=args.kind,
        filter=entity_filter,
        path=model_path.name,
        params_override=_parse_params(args.param) or None,
        timeout_s=args.timeout,
    )
    print(json.dumps(result, indent=2))
    return 0


def _cmd_measure(args: argparse.Namespace) -> int:
    from cad.agent.tools import CadToolset

    model_path = Path(args.model).resolve()
    toolset = CadToolset(
        workspace=model_path.parent,
        default_model=model_path.name,
        default_kernel=args.kernel,
    )
    result = toolset.measure(
        body_a=args.body_a,
        body_b=args.body_b,
        path=model_path.name,
        params_override=_parse_params(args.param) or None,
        timeout_s=args.timeout,
        kernel=args.kernel,
    )
    print(json.dumps(result, indent=2))
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    model_raw = Path(args.model)
    output_raw = Path(args.output)
    _check_output_path(model_raw, output_raw)

    from cad.agent.tools import CadToolset

    model_path = model_raw.resolve()
    output_path = output_raw.resolve()
    toolset = CadToolset(
        workspace=model_path.parent,
        default_model=model_path.name,
        default_kernel=args.kernel,
    )
    section_plane = (
        {"origin": [0.0, 0.0, args.section_z], "normal": [0.0, 0.0, 1.0]}
        if args.section_z is not None
        else None
    )
    highlights = _parse_highlights(args.highlight) if args.highlight else None
    result = toolset.render_custom_view(
        camera={"preset": args.preset},
        section_plane=section_plane,
        highlight_entities=highlights,
        bodies=args.bodies,
        path=model_path.name,
        params_override=_parse_params(args.param) or None,
        timeout_s=args.timeout,
        output_path=str(output_path),
    )
    print(result["image_path"])
    return 0 if result.get("ok") else 1


def _cmd_bom(args: argparse.Namespace) -> int:
    from cad.runtime.sandbox import BuildOptions, inspect_model_bom

    model = Path(args.model)
    output = Path(args.output) if args.output else None
    if output:
        _check_output_path(model, output)
    options = BuildOptions(
        kernel=args.kernel,
        params_override=_parse_params(args.param),
        timeout_s=args.timeout if args.timeout is not None else BuildOptions.timeout_s,
    )
    result = inspect_model_bom(
        model, format="csv" if args.format == "csv" else "json", options=options
    )
    bom = result["bom"]
    if args.format == "csv":
        text = result["csv"]
    elif args.format == "json":
        text = (
            json.dumps({**bom, "mass_properties": result["mass_properties"]}, indent=2)
            + "\n"
        )
    else:
        rows = [("Part", "Material", "Qty", "Unit (g)", "Total (g)")]
        for item in bom["items"]:
            rows.append(
                (
                    item["part_name"],
                    item["material"],
                    str(item["quantity"]),
                    f"{item['unit_mass_g']:.6g}",
                    f"{item['total_mass_g']:.6g}",
                )
            )
        widths = [max(map(len, col)) for col in zip(*rows)]
        lines = [bom["assembly_name"]]
        for row in rows:
            lines.append(
                "  ".join(
                    value.ljust(width) if i < 2 else value.rjust(width)
                    for i, (value, width) in enumerate(zip(row, widths))
                )
            )
        count = bom["total_parts"]
        unit = "part" if count == 1 else "parts"
        lines.append(f"{count} {unit}, {bom['total_mass_g']:.6g} g total")
        text = "\n".join(lines) + "\n"
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8", newline="")
    else:
        sys.stdout.write(text)
    return 0


def _cmd_export_step(args: argparse.Namespace) -> int:
    model_raw = Path(args.model)
    output_raw = Path(args.output)
    _check_output_path(model_raw, output_raw)

    from cad.agent.tools import CadToolset

    model_path = model_raw.resolve()
    output_path = output_raw.resolve()
    toolset = CadToolset(
        workspace=model_path.parent,
        default_model=model_path.name,
        default_kernel=args.kernel,
    )
    result = toolset.export_step(
        output_path=str(output_path),
        path=model_path.name,
        params_override=_parse_params(args.param) or None,
        timeout_s=args.timeout,
        kernel=args.kernel,
        verify_roundtrip=not args.no_verify,
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok") else 1


def _cmd_export(args: argparse.Namespace) -> int:
    model_raw = Path(args.model)
    output_raw = Path(args.output)

    from cad.runtime.sandbox import BuildOptions, export_model

    options = BuildOptions(
        kernel=args.kernel,
        params_override=_parse_params(args.param) or None,
        timeout_s=args.timeout if args.timeout is not None else BuildOptions.timeout_s,
    )
    result = export_model(
        model_raw.resolve(),
        output_raw,
        fmt=args.format,
        schema=args.schema,
        ascii_mode=args.ascii,
        linear_deflection=args.linear_deflection,
        angular_deflection=args.angular_deflection,
        relative=args.relative,
        options=options,
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok") else 1


def _cmd_export_drawing(args: argparse.Namespace) -> int:
    model_raw = Path(args.model)
    output_raw = Path(args.output)
    _check_output_path(model_raw, output_raw)

    from cad.runtime.models import SectionPlaneSpec
    from cad.runtime.sandbox import BuildOptions, export_model_drawing

    options = BuildOptions(
        kernel=args.kernel,
        params_override=_parse_params(args.param) or None,
        timeout_s=args.timeout if args.timeout is not None else BuildOptions.timeout_s,
    )
    section_plane = (
        SectionPlaneSpec(origin=(0.0, 0.0, args.section_z), normal=(0.0, 0.0, 1.0))
        if args.section_z is not None
        else None
    )
    result = export_model_drawing(
        model_raw.resolve(),
        output_raw.resolve(),
        view=args.view,
        include_hidden=args.hidden,
        section_plane=section_plane,
        options=options,
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok") else 1


def _cmd_mcp(args: argparse.Namespace) -> int:
    from cad.agent.mcp_server import run_mcp_stdio

    run_mcp_stdio(
        workspace=Path(args.workspace).resolve(),
        default_model=args.model,
        default_kernel=args.kernel,
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from cad.server.app import run_server

    model_path = Path(args.model).resolve()
    if not model_path.is_file():
        print(f"Error: model file not found: {model_path}", file=sys.stderr)
        return 1

    if args.static_dir is not None:
        static_dir: Path | None = Path(args.static_dir)
    else:
        cwd_dist = Path("viewer/dist")
        static_dir = cwd_dist if cwd_dist.is_dir() else None

    run_server(
        model_path=model_path,
        host=args.host,
        port=args.port,
        kernel=args.kernel,
        static_dir=static_dir,
    )
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    from cad.agent.llm import OpenAICompatibleClient
    from cad.agent.loop import AgentLoop, AgentLoopConfig
    from cad.agent.tools import CadToolset

    model_path = Path(args.model).resolve()
    toolset = CadToolset(
        workspace=model_path.parent,
        default_model=model_path.name,
        default_kernel=args.kernel,
    )
    llm = OpenAICompatibleClient()
    config = AgentLoopConfig(
        max_iterations=args.max_iterations,
        run_sweep=not args.no_sweep,
        enable_visual_critic=not args.no_visual_critic,
        git_guard=not args.no_git_guard,
        kernel=args.kernel,
    )
    loop = AgentLoop(toolset=toolset, llm=llm, config=config)
    result = loop.run(
        model_path=model_path,
        brief=args.prompt,
        kernel=args.kernel,
        reference_images=args.image or None,
    )
    if args.json:
        payload = {
            "ok": result.ok,
            "summary": result.summary,
            "rolled_back": result.rolled_back,
            "iterations": len(result.iterations),
            "total_tokens": result.total_tokens,
            "elapsed_ms": result.elapsed_ms,
            "final_report": (
                result.final_report.model_dump(mode="json")
                if result.final_report is not None
                else None
            ),
        }
        print(json.dumps(payload, indent=2))
    else:
        status = "OK" if result.ok else "FAILED"
        print(
            f"Agent Status: {status} | iterations={len(result.iterations)} | "
            f"tokens={result.total_tokens} | time={result.elapsed_ms:.1f} ms | "
            f"rolled_back={result.rolled_back}"
        )
        print(result.summary)
        if result.final_report is not None:
            print()
            print(_format_build_summary(result.final_report))
    return 0 if result.ok else 1


def _format_agent_diff(diff: Any) -> str:
    lines = [
        "## Regression Diff vs Baseline",
        "",
        f"- **Baseline Pass Rate:** {diff.baseline_pass_rate * 100.0:.1f}%",
        f"- **Current Pass Rate:** {diff.current_pass_rate * 100.0:.1f}%",
        f"- **Delta:** {diff.delta_pass_rate * 100.0:+.1f}%",
        f"- **Newly Passed:** {', '.join(diff.newly_passed) if diff.newly_passed else 'none'}",
        f"- **Regressions:** {', '.join(diff.regressions) if diff.regressions else 'none'}",
    ]
    return "\n".join(lines)


def _format_kernel_diff(baseline: Any, current: Any) -> str:
    base_map = {s.kernel: s for s in baseline.summaries}
    curr_map = {s.kernel: s for s in current.summaries}
    lines = [
        "## Kernel Regression Diff vs Baseline",
        "",
        "| Kernel | Baseline Checks | Current Checks | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for kernel in current.kernels:
        curr = curr_map.get(kernel)
        base = base_map.get(kernel)
        if curr is None:
            continue
        if base is None:
            lines.append(
                f"| `{kernel}` | n/a | {curr.checks_pass_count}/{curr.total_cases} | n/a |"
            )
            continue
        delta = curr.checks_pass_count - base.checks_pass_count
        lines.append(
            f"| `{kernel}` | {base.checks_pass_count}/{base.total_cases} | "
            f"{curr.checks_pass_count}/{curr.total_cases} | {delta:+d} |"
        )
    return "\n".join(lines)


def _cmd_eval(args: argparse.Namespace) -> int:
    tiers = _parse_tiers(args.tier)
    case_ids = _parse_csv(args.cases)
    output_path = Path(args.output) if args.output else None
    baseline_path = Path(args.baseline) if args.baseline else None
    if baseline_path is not None and output_path is not None:
        _check_output_path(baseline_path, output_path)

    if args.stress or args.suite == "stress":
        from evals.stress import (
            StressScorecard,
            diff_stress_scorecards,
            format_stress_markdown,
            run_stress_eval,
        )

        for label, raw in (("cases", args.cases), ("category", args.category)):
            if raw is not None and any(not v.strip() for v in raw.split(",")):
                raise ValueError(f"Empty token in --{label}")
        card = run_stress_eval(
            kernels=_parse_csv(args.kernels) or ["occt"],
            categories=_parse_csv(args.category),
            case_ids=case_ids,
            output_json=output_path,
        )
        print(format_stress_markdown(card))
        if baseline_path:
            baseline = StressScorecard.model_validate_json(baseline_path.read_bytes())
            print()
            print(diff_stress_scorecards(baseline, card))
        return 0

    from evals.runner import (
        diff_scorecards,
        discover_cases,
        format_scorecard_markdown,
        run_agent_eval,
        run_kernel_eval,
    )
    from evals.schema import AgentScorecard, KernelComparisonScorecard

    categories = _parse_csv(args.category)
    external = args.cadgenbench_dir is not None or args.cadgenbench_fetch
    if external and args.mode != "agent":
        raise ValueError("CADGenBench requires --mode agent")
    matched = discover_cases(
        tiers=tiers, case_ids=case_ids, categories=categories, suite=args.suite
    )
    if not external and not matched:
        print(
            "Error: no eval cases matched the provided --tier / --cases filters.",
            file=sys.stderr,
        )
        return 1

    if args.mode == "kernel":
        kernels = _parse_csv(args.kernels) or ["occt", "manifold"]
        scorecard = run_kernel_eval(
            kernels=kernels,
            tiers=tiers,
            case_ids=[case.id for case in matched],
            output_json=output_path,
        )
        print(format_scorecard_markdown(scorecard))
        if baseline_path is not None:
            baseline_card = KernelComparisonScorecard.model_validate_json(
                baseline_path.read_text(encoding="utf-8")
            )
            print()
            print(_format_kernel_diff(baseline_card, scorecard))
        return 0

    scorecard = run_agent_eval(
        kernel=args.kernel,
        tiers=tiers,
        case_ids=case_ids,
        use_golden_oracle=args.oracle,
        backend=args.backend,
        categories=categories,
        suite=args.suite,
        timeout_per_case=args.timeout_per_case,
        cadgenbench_dir=args.cadgenbench_dir,
        cadgenbench_fetch=args.cadgenbench_fetch,
        max_iterations=args.max_iterations,
        output_json=output_path,
    )
    print(format_scorecard_markdown(scorecard))
    if baseline_path is not None:
        baseline_card = AgentScorecard.model_validate_json(
            baseline_path.read_text(encoding="utf-8")
        )
        diff = diff_scorecards(baseline_card, scorecard)
        print()
        print(_format_agent_diff(diff))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cad",
        description="Agent-native parametric CAD CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. cad build
    p_build = subparsers.add_parser(
        "build",
        help="Build and verify a parametric Python CAD model.",
    )
    p_build.add_argument("model", help="Path to model.py script.")
    p_build.add_argument(
        "--kernel",
        default="occt",
        help="Kernel backend name (e.g. occt, manifold). Default: occt.",
    )
    p_build.add_argument(
        "--sweep",
        action="store_true",
        help="Verify parameter choices and numeric bounds.",
    )
    p_build.add_argument(
        "--no-render",
        action="store_true",
        help="Skip 6-view contact sheet rendering.",
    )
    p_build.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass the content-hash build cache.",
    )
    p_build.add_argument(
        "--json",
        action="store_true",
        help="Print full BuildReport JSON to stdout.",
    )
    p_build.set_defaults(func=_cmd_build)

    # 2. cad inspect
    p_inspect = subparsers.add_parser(
        "inspect",
        help="Inspect B-Rep faces or edges of a body.",
    )
    p_inspect.add_argument("model", help="Path to model.py script.")
    p_inspect.add_argument("--body", required=True, help="Target body name.")
    p_inspect.add_argument(
        "--kind",
        choices=("face", "edge"),
        default="face",
        help="Entity kind to inspect. Default: face.",
    )
    p_inspect.add_argument(
        "--geom-type",
        default=None,
        help="Filter by geometry type (plane, cylinder, circle, line, etc.).",
    )
    p_inspect.add_argument(
        "--radius",
        type=float,
        default=None,
        help="Filter by radius in mm.",
    )
    p_inspect.add_argument(
        "--radius-tol",
        type=float,
        default=None,
        help="Tolerance for --radius matching in mm.",
    )
    p_inspect.add_argument(
        "--normal-axis",
        choices=("X", "Y", "Z", "-X", "-Y", "-Z"),
        default=None,
        help="Filter by normal or axis direction.",
    )
    p_inspect.add_argument(
        "--min-area",
        type=float,
        default=None,
        help="Minimum entity area or length.",
    )
    p_inspect.add_argument(
        "--max-area",
        type=float,
        default=None,
        help="Maximum entity area or length.",
    )
    p_inspect.add_argument(
        "--provenance-contains",
        default=None,
        help="Filter by provenance substring.",
    )
    p_inspect.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of entities to return. Default: 50.",
    )
    p_inspect.add_argument(
        "--kernel",
        default="occt",
        help="Kernel backend name. Default: occt.",
    )
    p_inspect.set_defaults(func=_cmd_inspect)

    # 3. cad measure
    p_measure = subparsers.add_parser(
        "measure",
        help="Compute mass properties, min distance, and interference.",
    )
    p_measure.add_argument("model", help="Path to model.py script.")
    p_measure.add_argument("--body-a", required=True, help="Primary body name.")
    p_measure.add_argument(
        "--body-b",
        default=None,
        help="Optional second body name for distance and interference checks.",
    )
    p_measure.add_argument(
        "--kernel",
        default="occt",
        help="Kernel backend name. Default: occt.",
    )
    p_measure.set_defaults(func=_cmd_measure)

    # 4. cad render
    p_render = subparsers.add_parser(
        "render",
        help="Render a custom view PNG with optional section plane and highlights.",
    )
    p_render.add_argument("model", help="Path to model.py script.")
    p_render.add_argument(
        "--output", required=True, help="Output PNG image path."
    )
    p_render.add_argument(
        "--preset",
        choices=(
            "iso",
            "iso_back",
            "front",
            "back",
            "top",
            "bottom",
            "left",
            "right",
        ),
        default="iso",
        help="Camera preset. Default: iso.",
    )
    p_render.add_argument(
        "--section-z",
        type=float,
        default=None,
        help="Optional Z-height (mm) for a horizontal section plane.",
    )
    p_render.add_argument(
        "--highlight",
        action="append",
        default=[],
        metavar="BODY:ID",
        help="Entity to highlight in body:id format (repeatable).",
    )
    p_render.add_argument(
        "--body",
        action="append",
        default=None,
        dest="bodies",
        metavar="NAME",
        help="Optional body name filter (repeatable).",
    )
    p_render.add_argument(
        "--kernel",
        default="occt",
        help="Kernel backend name. Default: occt.",
    )
    p_render.set_defaults(func=_cmd_render)

    # 5. cad export-step
    p_export = subparsers.add_parser(
        "export-step",
        help="Export model to AP214/AP242 STEP with optional roundtrip verification.",
    )
    p_export.add_argument("model", help="Path to model.py script.")
    p_export.add_argument(
        "--output", required=True, help="Output STEP file path."
    )
    p_export.add_argument(
        "--kernel",
        default="occt",
        help="Kernel backend name. Default: occt.",
    )
    p_export.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip STEP roundtrip reimport verification.",
    )
    p_export.set_defaults(func=_cmd_export_step)

    # 5a. cad export (unified multi-format)
    p_export_multi = subparsers.add_parser(
        "export",
        help="Export model to STEP, IGES, BREP, STL, OBJ, GLB, or glTF.",
    )
    p_export_multi.add_argument("model", help="Path to model.py script.")
    p_export_multi.add_argument(
        "--output", required=True, help="Output CAD or mesh file path."
    )
    p_export_multi.add_argument(
        "--format",
        choices=("auto", "step", "iges", "brep", "stl", "obj", "glb", "gltf"),
        default="auto",
        help="Output format (auto infers from extension). Default: auto.",
    )
    p_export_multi.add_argument(
        "--schema",
        choices=("AP242DIS", "AP214CD", "AP203"),
        default=None,
        help="STEP schema (OCCT defaults to AP242DIS, Manifold supports AP214CD).",
    )
    p_export_multi.add_argument(
        "--ascii",
        action="store_true",
        help="Write ASCII STL instead of binary STL.",
    )
    p_export_multi.add_argument(
        "--linear-deflection",
        type=float,
        default=None,
        help="Linear tessellation deflection in mm (or relative factor with --relative).",
    )
    p_export_multi.add_argument(
        "--angular-deflection",
        type=float,
        default=None,
        help="Angular tessellation deflection in radians.",
    )
    p_export_multi.add_argument(
        "--relative",
        action="store_true",
        help="Interpret linear deflection relative to edge size.",
    )
    p_export_multi.add_argument(
        "--kernel",
        default="occt",
        help="Kernel backend name. Default: occt.",
    )
    p_export_multi.set_defaults(func=_cmd_export)

    # 5b. cad export-drawing
    p_export_drawing = subparsers.add_parser(
        "export-drawing",
        help="Export 2D HLR vector technical drawing to SVG or DXF.",
    )
    p_export_drawing.add_argument("model", help="Path to model.py script.")
    p_export_drawing.add_argument(
        "--output", required=True, help="Output drawing file path (.svg or .dxf)."
    )
    p_export_drawing.add_argument(
        "--view",
        choices=(
            "front",
            "back",
            "top",
            "bottom",
            "left",
            "right",
            "iso",
            "iso_back",
            "3view",
        ),
        default=None,
        help="Projection view preset (default: 3view for SVG, top for DXF).",
    )
    p_export_drawing.add_argument(
        "--hidden",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include hidden edges (use --no-hidden to omit). Default: included.",
    )
    p_export_drawing.add_argument(
        "--section-z",
        type=float,
        default=None,
        help="Optional Z-height (mm) for a horizontal section plane.",
    )
    p_export_drawing.add_argument(
        "--kernel",
        default="occt",
        help="Kernel backend name. Default: occt.",
    )
    p_export_drawing.set_defaults(func=_cmd_export_drawing)

    p_bom = subparsers.add_parser("bom", help="Generate a bill of materials.")
    p_bom.add_argument("model", help="Path to model.py script.")
    p_bom.add_argument("--format", choices=("table", "json", "csv"), default="table")
    p_bom.add_argument("--output", help="Write to this file instead of stdout.")
    p_bom.add_argument("--kernel", default="occt", help="Kernel backend name.")
    p_bom.set_defaults(func=_cmd_bom)

    for command in (
        p_build,
        p_inspect,
        p_measure,
        p_render,
        p_export,
        p_export_multi,
        p_export_drawing,
        p_bom,
    ):
        command.add_argument(
            "--timeout",
            type=float,
            default=None,
            help="Build/query subprocess timeout in seconds (default: 30).",
        )
        command.add_argument(
            "--param",
            action="append",
            default=[],
            metavar="KEY=VAL",
            help="Parameter override in key=val format (repeatable).",
        )

    # 6. cad mcp
    p_mcp = subparsers.add_parser(
        "mcp",
        help="Start the MCP stdio server exposing 12 CAD agent tools.",
        description="Serve 12 CAD tools over MCP stdio, including drawing export, "
        "BOM and STEP inspection, pose verification, and geometry queries.",
    )
    p_mcp.add_argument(
        "--workspace",
        default=".",
        help="Workspace root directory. Default: current directory.",
    )
    p_mcp.add_argument(
        "--model",
        default="model.py",
        help="Default model script relative to workspace. Default: model.py.",
    )
    p_mcp.add_argument(
        "--kernel",
        default="occt",
        help="Default kernel backend name. Default: occt.",
    )
    p_mcp.set_defaults(func=_cmd_mcp)

    # 7. cad serve
    p_serve = subparsers.add_parser(
        "serve",
        help="Start the local FastAPI + WebSocket viewer server.",
    )
    p_serve.add_argument("model", help="Path to model.py script.")
    p_serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address. Default: 127.0.0.1.",
    )
    p_serve.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Bind port. Default: 8765.",
    )
    p_serve.add_argument(
        "--kernel",
        default="occt",
        help="Kernel backend name. Default: occt.",
    )
    p_serve.add_argument(
        "--static-dir",
        default=None,
        help="Built viewer frontend directory. Default: viewer/dist.",
    )
    p_serve.set_defaults(func=_cmd_serve)

    # 8. cad agent
    p_agent = subparsers.add_parser(
        "agent",
        help="Run the autonomous edit-verify-fix agent loop on a model.",
    )
    p_agent.add_argument("model", help="Path to model.py script.")
    p_agent.add_argument(
        "--prompt",
        required=True,
        help="Engineering brief or edit instruction.",
    )
    p_agent.add_argument(
        "--image",
        action="append",
        metavar="PATH",
        help="Reference drawing or image (PNG, JPG, JPEG, WebP, or SVG path). Repeatable.",
    )
    p_agent.add_argument(
        "--kernel",
        default="occt",
        help="Kernel backend name. Default: occt.",
    )
    p_agent.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Maximum agent iterations. Default: 5.",
    )
    p_agent.add_argument(
        "--no-sweep",
        action="store_true",
        help="Disable parametric sweep verification during agent iterations.",
    )
    p_agent.add_argument(
        "--no-git-guard",
        action="store_true",
        help="Disable automatic rollback of model.py on failure.",
    )
    p_agent.add_argument(
        "--no-visual-critic",
        action="store_true",
        help="Disable Stage 3 visual critic checks.",
    )
    p_agent.add_argument(
        "--json",
        action="store_true",
        help="Output agent run summary as JSON.",
    )
    p_agent.set_defaults(func=_cmd_agent)

    # 9. cad eval
    p_eval = subparsers.add_parser(
        "eval",
        help="Run Agent Eval Mode or Head-to-Head Kernel Comparison Mode.",
    )
    p_eval.add_argument(
        "--stress", action="store_true", help="Shorthand for --suite stress."
    )
    p_eval.add_argument(
        "--suite", choices=("default", "stress", "realworld", "all"), default="default"
    )
    p_eval.add_argument("--category", help="Comma-separated eval categories.")
    p_eval.add_argument(
        "--backend", choices=("lathe", "astra", "neon", "oracle"), default="lathe"
    )
    p_eval.add_argument(
        "--timeout-per-case",
        type=float,
        default=600.0,
        help="Agent time budget per case in seconds.",
    )
    p_eval.add_argument(
        "--cadgenbench-dir", type=Path, help="Evaluate a local CADGenBench checkout."
    )
    p_eval.add_argument(
        "--cadgenbench-fetch",
        action="store_true",
        help="Download CADGenBench into the specified directory or local cache.",
    )
    p_eval.add_argument(
        "--mode",
        choices=("agent", "kernel"),
        default="agent",
        help="Evaluation mode (agent or kernel). Default: agent.",
    )
    p_eval.add_argument(
        "--kernel",
        default="occt",
        help="Kernel backend for agent mode. Default: occt.",
    )
    p_eval.add_argument(
        "--kernels",
        default=None,
        help="Comma-separated kernels. Defaults to occt for stress, occt,manifold for kernel mode.",
    )
    p_eval.add_argument(
        "--tier",
        default=None,
        help="Comma-separated tier filter (e.g. 1,2,3,4).",
    )
    p_eval.add_argument(
        "--cases",
        default=None,
        help="Comma-separated case IDs (e.g. t1_l_bracket,t1_pipe_flange).",
    )
    p_eval.add_argument(
        "--oracle",
        action="store_true",
        help="Use golden_model.py oracle instead of live LLM in agent mode.",
    )
    p_eval.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Maximum iterations per case in agent mode. Default: 5.",
    )
    p_eval.add_argument(
        "--output",
        default=None,
        help="Path to write JSON scorecard output.",
    )
    p_eval.add_argument(
        "--baseline",
        default=None,
        help="Path to previous JSON scorecard for regression diff.",
    )
    p_eval.set_defaults(func=_cmd_eval)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
