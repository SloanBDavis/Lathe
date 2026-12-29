# T016: Articulated Assembly Kinematics, Joints/Mates, Named Poses, Motion Sweeps & Grouped Exploded Views

**Dependencies:** T015 (Audit Wave 3 — parallel with T019)

## Scope

Deliver first-class articulated assembly modeling in Lathe (`LATHE_GAPS.md` #3, #6, #8) while staying strictly kernel-agnostic and lean:
1. **Kinematic Tree & Joints/Mates (`cad/dsl/kinematics.py`)**: `fixed`, `revolute`, `prismatic`, `cylindrical`, and `ball` (spherical) joints with axis/origin, min/max limits, default values, cycle detection, and a deterministic Forward Kinematics (FK) solver computing world `Mat4` transforms for every link and attached child hardware.
2. **Subassemblies, Parent-Child Attachment & Named Poses (`cad/dsl/assembly.py`)**:
   - `Assembly.add(..., parent=..., group=...)` so hardware (axles, drums, pads, fasteners) rides automatically with its parent link.
   - `Assembly.add_subassembly(name, sub, transform=..., parent=...)` for hierarchical grouping (e.g., per-digit subassemblies in a humanoid hand).
   - Named poses (`define_pose`, `solve_pose`) and multi-pose / motion-sweep verification (`verify_poses`, `expect_poses_valid`) returning structured per-pose interference & clearance reports.
3. **Subassembly-Grouped Exploded Views (`cad/runtime/renderer.py` + `cad/runtime/_worker.py`)**:
   - Explode bodies by top-level subassembly / `group` tag so coherent mechanisms (fingers, gear stages, gripper jaws) separate cleanly together instead of scattering individual pins and drums.

## Files to Create / Modify

- `cad/dsl/kinematics.py` (create)
- `cad/dsl/assembly.py` (modify)
- `cad/dsl/__init__.py` (modify)
- `cad/runtime/renderer.py` (modify)
- `cad/runtime/_worker.py` (modify)
- `tests/test_kinematics.py` (create)
- `tests/test_renderer.py` (modify)

## Concrete Interfaces & APIs

### 1. `cad/dsl/kinematics.py`
- Types & Data Models:
  ```python
  JointKind = Literal["fixed", "revolute", "prismatic", "cylindrical", "ball"]
  JointValue = float | tuple[float, float] | tuple[float, float, float]

  @dataclass(frozen=True)
  class Joint:
      name: str
      parent: str
      child: str
      kind: JointKind
      origin: Vec3 = (0.0, 0.0, 0.0)       # joint pivot/origin in parent local frame (mm)
      axis: Vec3 = (0.0, 0.0, 1.0)         # joint axis in parent local frame
      limits: tuple[float, float] | tuple[tuple[float, float], ...] | None = None
      default: JointValue = 0.0
      child_offset: Mat4 | None = None     # optional local offset applied after joint motion
  ```
  - **Joint motion conventions (DSL units: degrees & mm)**:
    - `fixed`: `motion = mat4_identity()` (ignores value; `limits` must be `None`).
    - `revolute`: scalar `angle_deg: float`; validates `lo <= angle_deg <= hi` when `limits=(lo, hi)`; `motion = mat4_rotate_axis(axis, radians(angle_deg))`.
    - `prismatic`: scalar `travel_mm: float`; validates `lo <= travel_mm <= hi` when `limits=(lo, hi)`; `motion = mat4_translate(*(u * travel_mm))` where `u = unit(axis)`.
    - `cylindrical`: 2-tuple `(angle_deg, travel_mm)`; optional `limits=((min_deg, max_deg), (min_mm, max_mm))`; `motion = mat4_multiply(mat4_translate(*(u * travel_mm)), mat4_rotate_axis(axis, radians(angle_deg)))`.
    - `ball`: 3-tuple `(rx_deg, ry_deg, rz_deg)` intrinsic XYZ Euler rotation at `origin`; optional `limits=((rx_lo, rx_hi), (ry_lo, ry_hi), (rz_lo, rz_hi))`; `motion = R_x(rx) @ R_y(ry) @ R_z(rz)`.
  - **World transform composition for a child node**:
    `T_world[child] = T_world[parent] @ T_translate(origin) @ T_motion(value) @ (child_offset or I)`.
  - **FK Solver**:
    ```python
    def solve_forward_kinematics(
        joints: Mapping[str, Joint],
        root_transforms: Mapping[str, Mat4],
        attachments: Mapping[str, tuple[str, Mat4]] = (),
        joint_values: Mapping[str, JointValue] | None = None,
    ) -> dict[str, Mat4]:
    ```
    - Validates no unknown joint names in `joint_values`.
    - Validates no duplicate `child` targets across joints, no missing `parent` references, and no kinematic cycles (Kahn topological sort; raises `ValueError("Kinematic cycle detected...")`).
    - Validates every joint value against `joint.limits` (raises `ValueError` naming the joint, actual value, and allowed range).
    - Computes world `Mat4` for all root nodes, all joint-driven links in topological order, and all attached child hardware nodes (`T_world[hw] = T_world[parent_link] @ local_transform`), recursively supporting attachments on attachments!
- Pose Verification Results:
  ```python
  @dataclass(frozen=True)
  class PoseCheckResult:
      pose_name: str
      joint_values: dict[str, Any]
      passed: bool
      interferences: tuple[Interference, ...]
      clearance_violations: tuple[Interference, ...]
      min_observed_clearance: float | None = None
      error: str | None = None

  @dataclass(frozen=True)
  class PoseSweepReport:
      passed: bool
      results: tuple[PoseCheckResult, ...]
  ```

### 2. `cad/dsl/assembly.py` & `cad/dsl/__init__.py`
- Extend `AssemblyNode`:
  ```python
  @dataclass(frozen=True)
  class AssemblyNode:
      name: str
      part: Part
      transform: Mat4          # local transform (relative to parent if parent is set, else world)
      color: Color | None
      placed: Part             # world-placed Part
      parent: str | None = None
      group: str | None = None
  ```
- Extend `Assembly`:
  - Stores `self.joints: dict[str, Joint] = {}` and `self.poses: dict[str, dict[str, JointValue]] = {}`.
  - `Assembly.add(name, part, transform=None, color=None, *, parent=None, group=None, allow_multi_solid=False) -> Assembly`:
    - When `parent` is provided, verifies `parent in self.nodes`, inherits `group` from parent if `group is None`, and places `part` at `mat4_multiply(parent_world_transform, local_matrix)`.
  - `Assembly.add_instance(name, source_part, translate=(0,0,0), rotate=None, color=None, *, parent=None, group=None, allow_multi_solid=False) -> Assembly`.
  - `Assembly.add_subassembly(name: str, sub: Assembly, transform: Mat4 | None = None, *, parent: str | None = None) -> Assembly`:
    - Merges all nodes, joints, and poses from `sub` with prefix `f"{name}/"` (for node names and joint names/parent/child refs), setting `group = node.group or name` so top-level subassemblies remain grouped in exploded views!
    - Root nodes of `sub` get `transform` composed (and attach to `parent` if given).
  - Joint registration methods:
    - `add_joint(joint: Joint) -> Assembly` (verifies `joint.name` unique, `joint.parent` & `joint.child` exist in `self.nodes`, and `joint.child` is not already driven by another joint; immediately updates `child` and its descendants to `joint.default`!).
    - Convenience builders: `add_fixed_joint`, `add_revolute_joint`, `add_prismatic_joint`, `add_cylindrical_joint`, `add_ball_joint` returning `self`.
  - Pose methods:
    - `define_pose(name: str, values: Mapping[str, JointValue]) -> Assembly`: validates joint names & limits immediately and stores the named pose.
    - `solve_pose(pose: str | Mapping[str, JointValue] | None = None, *, overrides: Mapping[str, JointValue] | None = None) -> Assembly`:
      - Resolves named pose (if `str`) merged with `overrides` (or uses defaults if `None`).
      - Runs `solve_forward_kinematics(...)` and returns a **new `Assembly`** (keeping the original assembly immutable/reusable across poses!) with every node's `placed` geometry freshly transformed to its FK world `Mat4` (preserving `name`, `part`, `color`, `parent`, `group`, `joints`, `poses`).
  - `adjacent_pairs(self) -> set[tuple[str, str]]`:
    - Returns all unordered `(a, b)` pairs directly connected by a `Joint` (`(j.parent, j.child)`) OR where one node is attached to the other (`(node.parent, node.name)`) OR sibling hardware attached to the exact same parent (optional flag `include_parent_siblings: bool = False`, default `False` so sibling collisions on the same link are still caught!).
  - `verify_poses(...) -> PoseSweepReport`:
    ```python
    def verify_poses(
        self,
        poses: Sequence[str] | Mapping[str, Mapping[str, JointValue]] | None = None,
        *,
        sweep: Mapping[str, tuple[float, float, int]] | None = None,
        min_clearance: float = 0.0,
        exclude_adjacent: bool = True,
        exclude_pairs: Sequence[tuple[str, str]] = (),
        overlap_tol: float = 1e-3,
    ) -> PoseSweepReport:
    ```
    - If `poses is None` and `sweep is None`: checks all defined `self.poses` (or `{"default": {}}` if none defined).
    - If `sweep` is provided (e.g. `{"elbow": (0.0, 90.0, 5)}`), generates linearly spaced steps for each swept joint (`np.linspace(lo, hi, steps)`).
    - For each pose: solves FK (`self.solve_pose(...)`), runs interference & optional `min_clearance` check (excluding `adjacent_pairs()` when `exclude_adjacent=True` plus `exclude_pairs`), and records `PoseCheckResult`.
  - Add `expect_poses_valid(assembly: Assembly, ..., name: str = "") -> PoseSweepReport` in `cad/dsl/assembly.py` (or `kinematics.py`) recording an `ExpectationRecord` via `expect_custom(...)` so pose-sweep failures fail Stage 2 cleanly!
  - Export `Joint`, `PoseCheckResult`, `PoseSweepReport`, `expect_poses_valid` from `cad/dsl/__init__.py`.

### 3. `cad/runtime/renderer.py` & `cad/runtime/_worker.py`
- Update `render_contact_sheet(..., body_groups: Mapping[str, str] | None = None)` and `_view` / `_geometry`:
  - When `explode=True` and `body_groups` is provided:
    - Group bodies by `body_groups.get(name, name)`.
    - Compute each group's centroid `group_center` (mean of all vertex positions across bodies in the group).
    - Apply the **same** explosion offset `(group_center - assembly_center) * 0.35` to every body in that group!
    - When `body_groups` is `None`, retain exact existing per-body explosion behavior.
- In `cad/runtime/_worker.py`:
  - Extract `body_groups = {name: node.group for name, node in result.nodes.items() if node.group}` when `result` is an `Assembly` and pass `body_groups=body_groups or None` to `render_contact_sheet()`.

### 4. Tests
- `tests/test_kinematics.py`:
  - Test all 5 joint kinds (`fixed`, `revolute`, `prismatic`, `cylindrical`, `ball`) against analytical world coordinates of child links AND attached hardware (e.g., pin + drum attached to link).
  - Test multi-link 3-DoF articulated finger chain (`base -> carrier (Y splay) -> proximal (X flexion) -> distal (X flexion)` + attached `drum` and `pad`) comparing FK world coordinates against explicit matrix chaining.
  - Test subassembly nesting (`add_subassembly("index", finger)` + `add_subassembly("middle", finger, mat4_translate(20, 0, 0))`) preserving prefixes, joints, poses, and `group` tags.
  - Test error handling: joint limit violation, kinematic cycle, duplicate child joint, unknown pose/joint name.
  - Test `verify_poses()` + `expect_poses_valid()`: passes on collision-free poses, catches a colliding pose in a motion sweep, and respects `exclude_adjacent=True` + `min_clearance`.
- `tests/test_renderer.py`:
  - Test `render_contact_sheet(..., body_groups=...)` keeps grouped parts rigidly offset together in the exploded tile (verify via `_geometry(..., explode=True, body_groups=...)` that relative distance between bodies in the same group is unchanged after explosion, while distance between different groups increases!).

## Acceptance Criteria

All commands MUST exit with code 0:

```bash
uv run pytest tests/test_kinematics.py tests/test_renderer.py tests/test_dsl.py -v
uv run ruff check cad/dsl/kinematics.py cad/dsl/assembly.py cad/dsl/__init__.py cad/runtime/renderer.py cad/runtime/_worker.py tests/test_kinematics.py tests/test_renderer.py
```

## Out of Scope

- Do NOT modify `cad/kernel/*` (`T019`).
- Do NOT modify `cad/dsl/materials.py` or `cad/cli.py` (`T017`).
- Do NOT implement a numerical inverse-kinematics solver (explicitly deferred per `AUDIT_REPORT.md`).
