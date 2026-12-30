"""Run python -m evals.cases._drawing_fixtures to regenerate the Tier 5 sheets."""

import math
import runpy
import shutil
import textwrap
import xml.etree.ElementTree as ET
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from cad.dsl import build_context
from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import KernelError
from cad.runtime import BuildOptions
from cad.runtime.sandbox import export_model_step
from evals.cases._t3_t4 import _probe_step_fixture, bounds, matches, valid


def _rasterize(svg: Path):
    """Render the line, circular arc, polyline and text subset emitted by export_svg."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle

    root = ET.parse(svg).getroot()
    _, _, w, h = map(float, root.attrib["viewBox"].split())
    fig = Figure(figsize=(w / 18, h / 18), dpi=126)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()

    def draw(node, layer=""):
        layer = node.get("class", layer)
        tag = node.tag.split("}")[-1]
        hidden = "hidden" in layer
        color = "#2563eb" if layer == "dims" else "#8795a5" if hidden else "#111827"
        style = {
            "color": color,
            "lw": 1 if hidden or layer == "dims" else 1.65,
            "ls": "--" if hidden else "-",
        }

        def coords(keys):
            return [float(node.get(k)) for k in keys.split()]

        if tag == "text":
            ax.text(
                *coords("x y"),
                node.text,
                color=color,
                fontsize=24 if layer == "drawing-title" else 17,
                ha="center" if node.get("text-anchor") else "left",
                rotation=90 if node.get("transform") else 0,
                rotation_mode="anchor",
            )
        elif tag == "line":
            x, y, u, v = coords("x1 y1 x2 y2")
            ax.plot([x, u], [y, v], **style)
        elif tag == "circle":
            x, y, r = coords("cx cy r")
            ax.add_patch(Circle((x, y), r, fill=False, **style))
        elif tag == "path":
            parts = node.get("d").split()
            if "A" in parts:
                x, y, r, _, _, large, sweep, u, v = map(
                    float, (s for s in parts if s not in ("M", "A"))
                )
                dx, dy = u - x, v - y
                length = math.hypot(dx, dy)
                if not length:
                    return
                sign = 1 if (bool(large) != bool(sweep)) else -1
                offset = (
                    math.sqrt(max(0, r * r - length * length / 4))
                    * sign
                    / length
                )
                cx, cy = (x + u) / 2 - dy * offset, (y + v) / 2 + dx * offset
                start = math.atan2(y - cy, x - cx)
                end = math.atan2(v - cy, u - cx)
                if sweep:
                    span = (end - start) % math.tau
                    angles = [start + span * i / 128 for i in range(129)]
                else:
                    span = (start - end) % math.tau
                    angles = [start - span * i / 128 for i in range(129)]
                ax.plot(
                    [cx + r * math.cos(t) for t in angles],
                    [cy + r * math.sin(t) for t in angles],
                    **style,
                )
            else:
                ax.plot(
                    list(map(float, parts[1::3])),
                    list(map(float, parts[2::3])),
                    **style,
                )
        for child in node:
            draw(child, layer)

    draw(root)
    FigureCanvasAgg(fig).print_png(svg.with_suffix(".png"))


def generate_drawing(directory: Path):
    model = runpy.run_path(str(directory / "golden_model.py"))
    svg = directory / "drawing.svg"
    with closing(OcctKernel()) as kernel, build_context(kernel):
        part = model["build"](model["PARAMS"]())
        part.export_svg(
            svg,
            view="3view",
            margin_mm=16,
            title=directory.name.removeprefix("t5_draw_").replace("_", " ").upper()
            + "   /   mm",
        )
    # Keep machining dimensions on the sheet so the agent must read the drawing.
    notes = yaml.safe_load((directory / "case.yaml").read_text())["drawing_notes"]
    namespace = "http://www.w3.org/2000/svg"
    ET.register_namespace("", namespace)
    document = ET.parse(svg)
    sheet = document.getroot()
    _, _, w, h = map(float, sheet.attrib["viewBox"].split())
    rows = [
        line
        for note in notes
        for line in textwrap.wrap(note, width=int((w - 32) / 3.4))
    ]
    height = h + len(rows) * 8 + 12
    sheet.set("height", f"{height:g}mm")
    sheet.set("viewBox", f"0 0 {w} {height:g}")
    sheet.find(f"{{{namespace}}}rect").set("height", f"{height:g}")
    for i, row in enumerate(rows):
        label = ET.SubElement(
            sheet,
            f"{{{namespace}}}text",
            {"class": "view-label", "x": "16", "y": f"{h + i * 8:g}"},
        )
        label.text = row
        label.tail = "\n"
    document.write(svg, encoding="utf-8", xml_declaration=True)
    _rasterize(svg)


def verify_part(directory, model_path, report, kernel_name):
    """Compare the complete edited solid against an independently rebuilt reference."""
    gates = []
    metrics = {}

    def gate(name, passed, actual, expected):
        gates.append(
            {
                "name": name,
                "passed": bool(passed),
                "actual": actual,
                "expected": expected,
            }
        )

    gate("valid_manifold", valid(report, 1), len(report.bodies), 1)
    model_path = Path(model_path)
    with TemporaryDirectory() as tmp, closing(OcctKernel()) as kernel:
        root = Path(tmp)
        options = BuildOptions(
            kernel=kernel_name,
            use_cache=False,
            render_views=False,
            cache_root=root / ".cad-cache",
        )
        golden = root / "golden_model.py"
        shutil.copyfile(directory / golden.name, golden)
        candidate = root / "candidate_model.py"
        shutil.copyfile(model_path, candidate)
        if (directory / "fixture.py").exists():
            runpy.run_path(str(directory / "fixture.py"))["ensure_fixture_step"](
                root / "fixture.step"
            )
            imported, detail = _probe_step_fixture(
                candidate, candidate.read_text(encoding="utf-8"), report, options, 1
            )
            gate("step_import", imported, detail, True)
        if all(g["passed"] for g in gates):
            export_model_step(
                golden, root / "expected.step", options, verify_roundtrip=False
            )
            step = export_model_step(
                candidate, root / "result.step", options, verify_roundtrip=True
            )
            drift = step.get("volume_drift_pct")
            metrics["volume_drift_pct"] = drift
            roundtrip_ok = bool(
                step.get("roundtrip_valid")
                and drift is not None
                and drift < 0.1
                and step.get("imported_body_count") == 1
            )
            gate(
                "step_roundtrip",
                roundtrip_ok,
                drift,
                "<0.1%",
            )
            if not (
                step.get("roundtrip_valid") and step.get("imported_body_count") == 1
            ):
                return {
                    "passed": all(g["passed"] for g in gates),
                    "gates": gates,
                    "metrics": metrics,
                }
            imported_actual = list(
                kernel.import_step(str(root / "result.step")).values()
            )
            if len(imported_actual) != 1:
                gate("step_import_body_count", False, len(imported_actual), 1)
                return {
                    "passed": all(g["passed"] for g in gates),
                    "gates": gates,
                    "metrics": metrics,
                }
            actual = imported_actual[0]
            (expected,) = kernel.import_step(str(root / "expected.step")).values()
            box = kernel.bounding_box(expected)
            envelope = (*box.min_pt, *box.max_pt)
            actual_box = kernel.bounding_box(actual)
            actual_envelope = (*actual_box.min_pt, *actual_box.max_pt)
            gate(
                "envelope",
                matches(actual_envelope, envelope)
                and matches(bounds(report.bodies), envelope),
                actual_envelope,
                envelope,
            )

            def face_type_areas(shape):
                areas: dict[str, float] = {}
                for face in kernel.entities(shape, "face"):
                    areas[face.geom_type] = areas.get(face.geom_type, 0.0) + max(
                        0.0, float(face.area_or_length)
                    )
                return areas

            a, b = face_type_areas(actual), face_type_areas(expected)
            a_total, b_total = sum(a.values()), sum(b.values())
            tv_dist = (
                sum(
                    abs(a.get(k, 0.0) / a_total - b.get(k, 0.0) / b_total)
                    for k in a.keys() | b.keys()
                )
                / 2.0
                if a_total > 0 and b_total > 0
                else 1.0
            )
            max_area_delta = max(
                (abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in a.keys() | b.keys()),
                default=0.0,
            )
            face_types_ok = (
                set(a) == set(b)
                and max_area_delta <= max(0.1, 0.001 * b_total)
                and tv_dist <= 0.005
            )
            gate(
                "face_types",
                face_types_ok,
                {k: round(v, 2) for k, v in sorted(a.items())},
                {k: round(v, 2) for k, v in sorted(b.items())},
            )
            # The symmetric difference penalizes missing AND extra material, even
            # for misplaced holes of identical volume or compensating edits.
            def volume(shape):
                return kernel.mass_properties(shape).volume

            try:
                common = kernel.boolean("intersect", actual, [expected])
                common_vol = volume(common)
            except KernelError:
                common_vol = 0.0

            delta = abs(volume(actual) + volume(expected) - 2 * common_vol)
            gate(
                "features_and_preserved_stock",
                delta < 0.1,
                delta,
                "<0.1 mm³ symmetric difference",
            )
            if directory.name.endswith("manifold_ports"):
                points = [(x, 30, 26) for x in range(1, 100)] + [
                    (50, 30, z) for z in range(1, 50)
                ]
                clear = kernel.classify_points(actual, points).count("out")
                gate("gallery_connectivity", clear == len(points), clear, len(points))
    return {
        "passed": all(g["passed"] for g in gates),
        "gates": gates,
        "metrics": metrics,
    }


if __name__ == "__main__":
    for case in sorted(Path(__file__).parent.glob("t5_draw_*")):
        generate_drawing(case)
