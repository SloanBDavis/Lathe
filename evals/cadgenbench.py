"""Offline-first adapter for Apache-2.0 CADGenBench file checkouts.

Each item directory holds a reference STEP, a drawing or input STEP, and
optionally prompt.json (prompt/instruction, id, title). The upstream benchmark
code (github.com/huggingface/cadgenbench) is Apache-2.0. Its public input data
(huggingface.co/datasets/HuggingAI4Engineering/cadgenbench-data) is ODC-BY.
To grade these inputs locally, supply an authorized ground_truth.step next to
each description.yaml. Only fetch performs HTTP I/O. Dataset code never runs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal
from urllib.parse import quote

import httpx
import numpy as np
import yaml

from cad.kernel.occt import OcctKernel
from cad.kernel.protocol import KernelError
from cad.runtime import BuildOptions
from cad.runtime.models import BuildReport
from cad.runtime.sandbox import export_model_step
from evals.cases._t3_t4 import bounds_from_boxes
from evals.schema import EvalCaseSpec

CADGENBENCH_REPO = "huggingface/cadgenbench"
CADGENBENCH_LICENSE = "Apache-2.0"
_PUBLIC_INPUTS = "HuggingAI4Engineering/cadgenbench-data"
_STEP = {".step", ".stp"}
_IMAGES = {".png", ".jpeg", ".jpg"}
_REFERENCES = {
    "ground_truth",
    "groundtruth",
    "gt",
    "target",
    "reference",
    "output",
    "solution",
    "expected",
    "result",
    "final",
}
_INPUTS = {
    "input",
    "source",
    "initial",
    "fixture",
    "before",
    "original",
    "base",
    "starter",
}


class CADGenBenchCase(EvalCaseSpec):
    reference_step: Path
    input_step: Path | None = None
    brief: str


def _stem(path):
    return path.stem.lower().replace("-", "_")


def _item(files):
    steps = [f for f in files if f.suffix.lower() in _STEP]
    images = [f for f in files if f.suffix.lower() in _IMAGES]
    source = next((f for f in steps if _stem(f) in _INPUTS), None)
    target = next((f for f in steps if _stem(f) in _REFERENCES), None)
    if target is None and len(steps) == 1 + int(source is not None):
        target = next(f for f in steps if f != source)
    if target and not source and len(steps) == 2:
        source = next(f for f in steps if f != target)
    if target and (source or images):
        return target, source, images
    return None


def discover_cadgenbench_cases(
    root_dir: Path,
    *,
    task_types: Sequence[Literal["drawing_to_3d", "step_edit"]] | None = None,
    limit: int | None = None,
) -> list[EvalCaseSpec]:
    root = root_dir.resolve()
    cases = []
    for directory in sorted(
        {p.parent for p in root.rglob("*") if p.suffix.lower() in _STEP}
    ):
        if limit is not None and len(cases) >= limit:
            break
        item = _item(sorted(f for f in directory.iterdir() if f.is_file()))
        if not item:
            continue
        target, source, images = item
        task = "step_edit" if source else "drawing_to_3d"
        if task_types is not None and task not in task_types:
            continue
        description = directory / "description.yaml"
        meta = (
            (yaml.safe_load(description.read_text()) or {})
            if description.is_file()
            else {}
        )
        for name in ("metadata.json", "case.json", "prompt.json"):
            path = directory / name
            if path.is_file():
                data = json.loads(path.read_text())
                meta.update(data if isinstance(data, dict) else {"prompt": data})
        prompt = (
            meta.get("prompt") or meta.get("instruction") or meta.get("description")
        )
        if not prompt:
            prompt = next(
                (
                    (directory / n).read_text()
                    for n in ("prompt.md", "prompt.txt")
                    if (directory / n).is_file()
                ),
                "Reconstruct the supplied drawing in millimeters.",
            )
        if source:
            edit = directory / "edit_description.txt"
            if edit.is_file():
                instruction = edit.read_text().strip()
                if instruction not in prompt:
                    prompt = f"{prompt}\n{instruction}"
            prompt = f"Import fixture.step with Part.import_step and edit the supplied solid.\n{prompt}"
        cid = meta.get("id") or "cadgenbench_" + "_".join(
            directory.relative_to(root).parts or [directory.name]
        )
        cases.append(
            CADGenBenchCase(
                id=str(cid),
                tier=5,
                category=task,
                path=directory,
                title=meta.get("title") or directory.name,
                tags=["cadgenbench", task],
                reference_images=[f.name for f in images],
                reference_step=target,
                input_step=source,
                brief=prompt,
            )
        )
    return cases


def fetch_cadgenbench_fixtures(
    dest_dir: Path,
    *,
    repo_id: str = CADGENBENCH_REPO,
    limit: int | None = None,
) -> Path:
    """Download complete fixture groups, never just the first N individual files."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    repo = quote(repo_id, safe="/")
    with httpx.Client(
        base_url="https://huggingface.co", timeout=60, follow_redirects=True
    ) as client:
        listing = client.get(f"/api/datasets/{repo}")
        # The benchmark code and public Hub data use different namespaces.
        if repo_id == CADGENBENCH_REPO and listing.status_code in {401, 404}:
            repo = _PUBLIC_INPUTS
            listing = client.get(f"/api/datasets/{repo}")
        listing.raise_for_status()
        info = listing.json()
        revision = info.get("sha", "main")
        groups = {}
        for entry in info.get("siblings", []):
            path = Path(entry["rfilename"])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe CADGenBench file path")
            if path.suffix.lower() in _STEP | _IMAGES | {
                ".json",
                ".md",
                ".txt",
                ".yaml",
                ".yml",
            }:
                groups.setdefault(path.parent, []).append(path)
        count = 0
        for directory, files in sorted(groups.items()):
            if limit is not None and count >= limit:
                break
            if not _item(files) and directory / "description.yaml" not in files:
                continue
            for path in files:
                dest = dest_dir / path
                if not dest.resolve().is_relative_to(dest_dir.resolve()):
                    raise ValueError("Fixture path escapes cache")
                dest.parent.mkdir(parents=True, exist_ok=True)
                response = client.get(
                    f"/datasets/{repo}/resolve/{revision}/{quote(path.as_posix())}"
                )
                response.raise_for_status()
                dest.write_bytes(response.content)
            count += 1
    return dest_dir


def load_cadgenbench_cases(
    root_dir: Path, *, download: bool = False, task_types=None, limit: int | None = None
) -> list[EvalCaseSpec]:
    """Use local files by default. Only an explicit opt-in can contact the Hub."""
    if download:
        try:
            fetch_cadgenbench_fixtures(root_dir, limit=None if task_types else limit)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"CADGenBench fetch failed: {exc}") from exc
    cases = discover_cadgenbench_cases(root_dir, task_types=task_types, limit=limit)
    if (
        not cases
        and any(root_dir.rglob("description.yaml"))
        and not any(root_dir.rglob("ground_truth.step"))
    ):
        raise ValueError(
            "Public CADGenBench inputs omit ground truth. Local grading requires an authorized ground_truth.step alongside each description.yaml."
        )
    return cases


def _measure(kernel, path):
    import pyvista as pv

    shapes = list(kernel.import_step(str(path)).values())
    if not shapes:
        raise ValueError(f"No solids in {path.name}")
    props = [kernel.mass_properties(s) for s in shapes]
    volume = sum(p.volume for p in props)
    centroid = np.average(
        [p.center_of_mass for p in props], axis=0, weights=[p.volume for p in props]
    )
    box = bounds_from_boxes([kernel.bounding_box(s) for s in shapes])
    face_areas: dict[str, float] = {}
    for shape in shapes:
        for face in kernel.entities(shape, "face"):
            face_areas[face.geom_type] = face_areas.get(face.geom_type, 0.0) + max(
                0.0, float(face.area_or_length)
            )
    meshes = []
    for shape in shapes:
        mesh = kernel.tessellate(shape, linear_deflection=0.02)
        meshes.append(pv.PolyData.from_regular_faces(mesh.positions, mesh.indices))
    return (
        volume,
        centroid,
        box,
        face_areas,
        pv.merge(meshes) if len(meshes) > 1 else meshes[0],
    )


def grade_against_reference_step(
    produced_model_path: Path,
    reference_step_path: Path,
    report: BuildReport,
    *,
    volume_tol_pct: float = 2.0,
    bbox_tol_mm: float = 0.5,
) -> dict[str, Any]:
    """Compare B-rep properties and bidirectional sampled point-to-surface distance."""
    from vtkmodules.vtkFiltersModeling import vtkHausdorffDistancePointSetFilter

    gates = []
    metrics = {}

    def delta(name, value, tolerance):
        metrics[name] = float(value)
        gates.append(
            {
                "name": name,
                "actual": float(value),
                "expected": float(tolerance),
                "passed": bool(value <= tolerance),
                "detail": f"delta {value:.6g}, limit {tolerance:g}",
            }
        )

    try:
        if (
            not report.ok
            or not report.bodies
            or not all(b.valid and b.is_closed_manifold for b in report.bodies)
        ):
            raise ValueError("Build did not produce valid closed bodies")
        with TemporaryDirectory() as tmp, closing(OcctKernel()) as kernel:
            produced = Path(tmp) / "produced.step"
            export_model_step(
                produced_model_path,
                produced,
                BuildOptions(
                    kernel=report.kernel,
                    use_cache=False,
                    render_views=False,
                    cache_root=Path(tmp) / ".cad-cache",
                ),
            )
            v, c, b, f, m = _measure(kernel, produced)
            rv, rc, rb, rf, rm = _measure(kernel, reference_step_path)
            delta("volume_delta_pct", 100 * abs(v - rv) / rv, volume_tol_pct)
            delta("bbox_delta_mm", max(abs(x - y) for x, y in zip(b, rb)), bbox_tol_mm)
            delta("centroid_delta_mm", math.dist(c, rc), bbox_tol_mm)
            f_total = sum(f.values())
            rf_total = sum(rf.values())
            if f_total <= 0 or rf_total <= 0:
                raise ValueError("Zero total face surface area")
            delta(
                "face_type_distribution",
                sum(
                    abs(f.get(k, 0.0) / f_total - rf.get(k, 0.0) / rf_total)
                    for k in f.keys() | rf.keys()
                )
                / 2,
                0.05,
            )
            distance = vtkHausdorffDistancePointSetFilter()
            distance.SetInputData(0, m)
            distance.SetInputData(1, rm)
            distance.SetTargetDistanceMethodToPointToCell()
            distance.Update()
            delta("surface_hausdorff_mm", distance.GetHausdorffDistance(), bbox_tol_mm)
    except (OSError, RuntimeError, KernelError, ValueError, ZeroDivisionError) as exc:
        gates.append({"name": "reference_step", "passed": False, "detail": str(exc)})
    return {
        "passed": all(g["passed"] for g in gates),
        "gates": gates,
        "metrics": metrics,
    }
