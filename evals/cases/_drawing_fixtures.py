"""Run python -m evals.cases._drawing_fixtures to regenerate the Tier 5 sheets."""

import math
import runpy
import shutil
import textwrap
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from cad.dsl import build_context
from cad.kernel.occt import OcctKernel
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
                x, y, r, _, _, large, _, u, v = map(
                    float, (s for s in parts if s not in ("M", "A"))
                )
                dx, dy = u - x, v - y
                length = math.hypot(dx, dy)
                if not length:
                    return
                offset = (
                    math.sqrt(max(0, r * r - length * length / 4))
                    * (1 if large else -1)
                    / length
                )
                cx, cy = (x + u) / 2 - dy * offset, (y + v) / 2 + dx * offset
                start = math.atan2(y - cy, x - cx)
                span = (start - math.atan2(v - cy, u - cx)) % math.tau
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
    options = BuildOptions(kernel=kernel_name, use_cache=False, render_views=False)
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
    with TemporaryDirectory() as tmp, closing(OcctKernel()) as kernel:
        root = Path(tmp)
        golden = root / "golden_model.py"
        shutil.copyfile(directory / golden.name, golden)
        if (directory / "fixture.py").exists():
            runpy.run_path(str(directory / "fixture.py"))["ensure_fixture_step"](
                root / "fixture.step"
            )
            imported, detail = _probe_step_fixture(
                model_path, model_path.read_text(), report, options, 1
            )
            gate("step_import", imported, detail, True)
        if all(g["passed"] for g in gates):
            step = export_model_step(
                model_path, root / "result.step", options, verify_roundtrip=True
            )
            drift = step.get("volume_drift_pct")
            metrics["volume_drift_pct"] = drift
            gate(
                "step_roundtrip",
                step.get("roundtrip_valid")
                and drift < 0.1
                and step["imported_body_count"] == 1,
                drift,
                "<0.1%",
            )
            export_model_step(
                golden, root / "expected.step", options, verify_roundtrip=False
            )
            (actual,) = kernel.import_step(str(root / "result.step")).values()
            (expected,) = kernel.import_step(str(root / "expected.step")).values()
            box = kernel.bounding_box(expected)
            envelope = (*box.min_pt, *box.max_pt)
            gate(
                "envelope",
                matches(bounds(report.bodies), envelope),
                bounds(report.bodies),
                envelope,
            )

            def topology(shape):
                return Counter(f.geom_type for f in kernel.entities(shape, "face"))

            a, b = topology(actual), topology(expected)
            gate("face_types", a == b, a, b)
            # The symmetric difference penalizes missing AND extra material, even
            # for misplaced holes of identical volume or compensating edits.
            common = kernel.boolean("intersect", actual, [expected])

            def volume(shape):
                return kernel.mass_properties(shape).volume

            delta = abs(volume(actual) + volume(expected) - 2 * volume(common))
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
