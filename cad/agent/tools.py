"""Workspace-backed CAD operations for agents and the local viewer."""

from dataclasses import replace
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal, Protocol

from PIL import Image
from pydantic import AliasChoices, BaseModel, Field

from cad.runtime.models import (
    CameraSpec,
    EntitySummary,
    PickMap,
    SectionPlaneSpec,
    SelectionContext,
)
from cad.runtime.sandbox import (
    BuildOptions,
    build_model,
    export_model_step,
    measure_model,
    render_model_custom_view,
)


class SelectionStore:
    def __init__(self, workspace: Path):
        self.path = workspace / ".cad-cache" / "selection.json"

    def set_selection(self, ctx: SelectionContext | None) -> None:
        if ctx is None:
            self.path.unlink(missing_ok=True)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, delete_on_close=False) as temp:
            temp.write(ctx.model_dump_json().encode())
            temp.close()
            Path(temp.name).replace(self.path)

    def get_selection(self) -> SelectionContext | None:
        try:
            return SelectionContext.model_validate_json(self.path.read_bytes())
        except FileNotFoundError:
            return None


class PromptRunner(Protocol):
    def run_edit(
        self,
        model_path: Path,
        prompt: str,
        selection: SelectionContext | None = None,
        kernel: str = "occt",
    ) -> dict[str, Any]: ...


class _EntityFilter(BaseModel, extra="forbid", allow_inf_nan=False):
    geom_type: str | None = None
    min_area: float | None = None
    max_area: float | None = None
    radius: float | None = None
    radius_tol: float = Field(default=1e-6, ge=0)
    provenance_contains: str | None = None
    normal_axis: Literal["X", "Y", "Z", "-X", "-Y", "-Z"] | None = None
    limit: int = Field(default=50, ge=0)

    def matches(self, entity: EntitySummary) -> bool:
        if self.geom_type is not None and entity.geom_type != self.geom_type:
            return False
        if self.min_area is not None and entity.area_or_length < self.min_area:
            return False
        if self.max_area is not None and entity.area_or_length > self.max_area:
            return False
        if self.radius is not None and (
            entity.radius is None or abs(entity.radius - self.radius) > self.radius_tol
        ):
            return False
        if self.provenance_contains and self.provenance_contains not in (
            entity.provenance or ""
        ):
            return False
        if self.normal_axis:
            if entity.normal_or_axis is None:
                return False
            component = entity.normal_or_axis["XYZ".index(self.normal_axis[-1])]
            sign = -1 if self.normal_axis.startswith("-") else 1
            return sign * component >= 1 - 1e-6
        return True


class _Highlight(BaseModel):
    body: str
    id: int = Field(validation_alias=AliasChoices("id", "entity_id"))


class CadToolset:
    def __init__(
        self,
        workspace: Path,
        default_model: str = "model.py",
        default_kernel: str = "occt",
    ):
        self.workspace = workspace.resolve()
        self.selection_store = SelectionStore(self.workspace)
        self.default_kernel = default_kernel
        self._latest = (
            self.workspace / default_model,
            BuildOptions(kernel=default_kernel),
        )

    def _target(
        self,
        path: str | None,
        kernel: str | None = None,
        params_override: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> tuple[Path, BuildOptions]:
        model, options = self._latest
        if path is not None and (self.workspace / path).resolve() != model.resolve():
            model = self.workspace / path
            options = BuildOptions(kernel=self.default_kernel)
        if kernel is not None:
            options = replace(options, kernel=kernel)
        if params_override is not None:
            options = replace(options, params_override=params_override)
        if timeout_s is not None:
            options = replace(options, timeout_s=timeout_s)
        return model, options

    def build_and_verify(
        self,
        path: str | None = None,
        params_override: dict[str, Any] | None = None,
        run_sweep: bool = False,
        kernel: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Build the Python model and return verification results and artifact paths."""
        model, options = self._target(path, kernel, params_override, timeout_s)
        options = replace(options, run_sweep=run_sweep)
        report = build_model(model, options)
        self._latest = (model, replace(options, timeout_s=BuildOptions.timeout_s))
        return report.model_dump()

    def inspect_entities(
        self,
        body: str,
        kind: Literal["face", "edge"] = "face",
        filter: dict[str, Any] | None = None,
        path: str | None = None,
        params_override: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Filter by geom_type, min_area, max_area, radius, radius_tol, provenance_contains,
        normal_axis (X, Y, Z, -X, -Y, -Z) and limit (default 50).
        """
        criteria = _EntityFilter.model_validate(filter if filter is not None else {})
        model, options = self._target(
            path, params_override=params_override, timeout_s=timeout_s
        )
        # Let the runtime check the content hash and rebuild missing or stale maps.
        report = build_model(
            model, replace(options, run_sweep=False, render_views=False)
        )
        if "pick_map" not in report.artifacts:
            raise RuntimeError(
                report.errors[0].message if report.errors else "Missing pick map"
            )
        self._latest = (model, replace(options, timeout_s=BuildOptions.timeout_s))
        picks = PickMap.model_validate_json(
            Path(report.artifacts["pick_map"]).read_bytes()
        )
        part = next((item for item in picks.bodies if item.name == body), None)
        if part is None:
            raise ValueError(f"Unknown body: {body}")
        source = part.faces if kind == "face" else part.edges
        matches = (
            item.model_dump(mode="json") for item in source if criteria.matches(item)
        )
        entities = list(islice(matches, criteria.limit))
        return {
            "body": body,
            "kind": kind,
            "count": len(entities),
            "entities": entities,
        }

    def measure(
        self,
        body_a: str,
        body_b: str | None = None,
        path: str | None = None,
        kernel: str | None = None,
        params_override: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Measure mass properties and optionally distance and interference with another body."""
        model, options = self._target(path, kernel, params_override, timeout_s)
        return measure_model(model, body_a, body_b, options)

    def render_custom_view(
        self,
        camera: dict[str, Any],
        section_plane: dict[str, Any] | None = None,
        highlight_entities: list[dict[str, Any]] | None = None,
        bodies: list[str] | None = None,
        path: str | None = None,
        output_path: str | None = None,
        params_override: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Render a PNG with camera preset or position/target/up, optional section
        (origin and normal) and highlights (body and id).
        """
        model, options = self._target(
            path, params_override=params_override, timeout_s=timeout_s
        )
        view = CameraSpec.model_validate(camera, extra="forbid")
        plane = (
            SectionPlaneSpec.model_validate(section_plane, extra="forbid")
            if section_plane is not None
            else None
        )
        highlights = [
            _Highlight.model_validate(item) for item in highlight_entities or []
        ]
        output = self.workspace / (output_path or ".cad-cache/custom_view.png")
        image = render_model_custom_view(
            model,
            output,
            view,
            plane,
            [(h.body, h.id) for h in highlights],
            bodies,
            options,
        )
        with Image.open(image) as png:
            return {
                "ok": True,
                "image_path": str(image),
                "width": png.width,
                "height": png.height,
            }

    def export_step(
        self,
        output_path: str,
        path: str | None = None,
        kernel: str | None = None,
        verify_roundtrip: bool = True,
        params_override: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Export STEP and optionally verify reimported solids and volume drift."""
        model, options = self._target(path, kernel, params_override, timeout_s)
        result = export_model_step(
            model, self.workspace / output_path, options, verify_roundtrip
        )
        return {
            "ok": result["ok"],
            "output_path": result["output_path"],
            "roundtrip_valid": bool(result["roundtrip_valid"]),
            "volume_drift_pct": result["volume_drift_pct"] or 0.0,
            "body_count": result["body_count"],
        }

    def get_human_selection(self) -> dict[str, Any]:
        """Read the latest face or edge picked in the workspace viewer."""
        ctx = self.selection_store.get_selection()
        return {
            "has_selection": ctx is not None,
            "selection": ctx.model_dump() if ctx else None,
        }
