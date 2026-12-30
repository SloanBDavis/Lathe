"""JSON contracts shared by the build runtime, agent and viewer."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_serializer

Vec3Model = tuple[float, float, float]


class BBoxModel(BaseModel):
    min_pt: Vec3Model
    max_pt: Vec3Model


class EntitySummary(BaseModel):
    id: int
    kind: str
    geom_type: str
    bbox: BBoxModel
    centroid: Vec3Model
    area_or_length: float
    normal_or_axis: Vec3Model | None = None
    radius: float | None = None
    signature: str = ""
    provenance: str | None = None
    features: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class BodyReport(BaseModel):
    name: str
    valid: bool
    is_closed_manifold: bool
    solid_count: int
    issues: list[str]
    bbox: BBoxModel
    volume: float
    surface_area: float
    center_of_mass: Vec3Model
    inertia_tensor: list[list[float]]
    face_count: int
    edge_count: int
    hole_summary: list[dict[str, Any]] = Field(default_factory=list)


class InterferenceReport(BaseModel):
    part_a: str
    part_b: str
    overlap_volume: float
    min_distance: float


class AssertionResult(BaseModel):
    name: str
    passed: bool
    message: str
    actual: Any = None
    expected: Any = None
    clearances: list[InterferenceReport] = Field(default_factory=list, exclude=True)


class SweepSampleReport(BaseModel):
    label: str
    params: dict[str, Any]
    ok: bool
    error: str | None = None
    total_volume: float | None = None
    valid: bool = False


class SweepReport(BaseModel):
    ran: bool
    passed: bool
    samples: list[SweepSampleReport] = Field(default_factory=list)


class BuildStageError(BaseModel):
    stage: int
    code: str
    message: str
    line: int | None = None
    op: str | None = None
    traceback: str | None = None


class FallbackReport(BaseModel):
    op: str
    strategy: str
    reason: str
    original_params: dict[str, Any] = Field(default_factory=dict)
    applied_params: dict[str, Any] = Field(default_factory=dict)
    geometry_changed: bool = False


class BuildReport(BaseModel):
    ok: bool
    stage_reached: Literal[0, 1, 2, 3]
    kernel: str
    model_path: str
    content_hash: str
    build_time_ms: float
    params_values: dict[str, Any]
    params_schema: dict[str, Any]
    bodies: list[BodyReport]
    interferences: list[InterferenceReport]
    clearances: list[InterferenceReport] = Field(default_factory=list)
    assertions: list[AssertionResult]
    sweep: SweepReport | None = None
    artifacts: dict[str, str]
    errors: list[BuildStageError] = Field(default_factory=list)
    fallbacks: list[FallbackReport] = Field(default_factory=list)

    @field_serializer("clearances")
    def _serialize_clearances(
        self, value: list[InterferenceReport]
    ) -> list[InterferenceReport]:
        # The worker appends assertions after report creation. Promote their
        # violations once at the IPC boundary, preserving loaded reports.
        return value + [
            pair for assertion in self.assertions for pair in assertion.clearances
        ]


class PickMapBody(BaseModel):
    name: str
    mesh_index: int
    face_tri_ranges: list[list[int]]
    edge_seg_ranges: list[list[int]]
    edge_positions: list[float]
    faces: list[EntitySummary]
    edges: list[EntitySummary]


class PickMap(BaseModel):
    version: str = "1.0"
    content_hash: str
    bodies: list[PickMapBody]


class SelectionContext(BaseModel):
    body: str
    kind: Literal["face", "edge"]
    entity_id: int
    face_signature: str
    geom_type: str
    radius: float | None = None
    area_or_length: float = 0.0
    centroid: Vec3Model = (0.0, 0.0, 0.0)
    normal_or_axis: Vec3Model | None = None
    hit_point: Vec3Model = (0.0, 0.0, 0.0)
    provenance: str | None = None
    features: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    timestamp: str = ""


class CameraSpec(BaseModel):
    position: Vec3Model | None = None
    target: Vec3Model | None = None
    up: Vec3Model = (0.0, 0.0, 1.0)
    preset: (
        Literal["iso", "iso_back", "front", "back", "top", "bottom", "left", "right"]
        | None
    ) = None
    zoom: float = 1.0


class SectionPlaneSpec(BaseModel):
    origin: Vec3Model
    normal: Vec3Model
